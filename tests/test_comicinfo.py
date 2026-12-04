"""ComicInfo v2.1 (comicinfo; SPEC "Metadata", "Publishing").

What Suwayomi writes vs what the metadata stage writes, every violation kind the validator reports, the value types,
`field_ok`, `valid_fields`, `read_all` and `build`. Ported from the bulk converter's tests/test_comicinfo.py.
"""

import xml.etree.ElementTree as ET

import pytest

from manga_pipeline import adoption, comicinfo

from tests import pages as fx
from tests.builders import present
from tests.timing import budget

TY = "{http://www.w3.org/2001/XMLSchema}"  # the namespace Suwayomi puts its Tachiyomi status tag in


def doc(body):
    """Return a ComicInfo document around the given child elements."""
    return f'<?xml version="1.0" encoding="utf-8"?><ComicInfo>{body}</ComicInfo>'.encode()


@pytest.fixture
def part_one():
    """Return a built ComicInfo of A Fairytale for the Demon Lord, part 1.

    With Kavita's LocalizedSeries extension, BlackAndWhite, ScanInformation and full Page entries.
    """
    fields = {
        "Series": "A Fairytale for the Demon Lord",
        "LocalizedSeries": "Mawangeul Wihan Donghwa",
        "Number": "1",
        "BlackAndWhite": "No",
        "ScanInformation": "Easy Going Scans",
        "PageCount": 2,
    }
    pages = [
        {"Image": 0, "Type": "FrontCover", "ImageSize": 52011, "ImageWidth": 800, "ImageHeight": 1200},
        {"Image": 1, "DoublePage": "true", "ImageSize": 98304, "ImageWidth": 1600, "ImageHeight": 1200},
    ]
    return comicinfo.build(fields, pages)


# validate


@budget(load="fs")
def test_suwayomi_layout_is_invalid_for_known_reasons():
    assert comicinfo.validate(fx.suwayomi_comicinfo()) == [
        f"unknown element {TY}PublishingStatusTachiyomi",
        "element Day out of schema order",
        "element Month out of schema order",
        "element Year out of schema order",
    ], "Suwayomi's Tachiyomi status tag and its Day/Month/Year after Web are the only 4 violations"


@budget(load="pure")
def test_pipeline_layout_is_valid():
    assert comicinfo.validate(fx.pipeline_comicinfo(volume="2", cover=True)) == [], (
        "the schema-ordered layout with a front-cover Page entry has no violation"
    )


@budget(load="pure")
def test_side_story_volume_must_be_integer():
    assert comicinfo.validate(fx.pipeline_comicinfo(volume="1.5")) == ["Volume='1.5' is not a valid xs:int"], (
        "Kavita accepts 1.5 volumes, the v2.1 schema does not"
    )


@budget(load="pure")
@pytest.mark.parametrize(
    ("xml", "want"),
    [
        (b"", "parse-error: "),
        (b"<?xml version='1.0' encoding='bogus'?><ComicInfo/>", "parse-error: "),
        (b"<Comic><Title>t</Title></Comic>", "root element is 'Comic', expected 'ComicInfo'"),
    ],
    ids=["zero-byte", "bogus-encoding", "wrong-root"],
)
def test_unreadable_documents_report_one_error(xml, want):
    errors = comicinfo.validate(xml)
    assert (len(errors), errors[0][: len(want)]) == (1, want), (
        "a document that does not parse, or whose root is not ComicInfo, gives exactly 1 error saying so"
    )


@budget(load="pure")
@pytest.mark.parametrize(
    ("body", "want"),
    [
        ("<Title>a</Title><Title>b</Title>", ["duplicate element Title"]),
        ("<Pages><Pg Image='0'/></Pages>", ["unknown element Pages/Pg"]),
        ("<Pages><Page Type='Story'/></Pages>", ["Page missing required Image attribute"]),
        ("<Pages><Page Image='0' Colour='red'/></Pages>", ["unknown Page attribute Colour"]),
        ("<Pages><Page Image='x'/></Pages>", ["Page/@Image='x' is not a valid xs:int"]),
        ("<Pages><Page Image='0' DoublePage='yes'/></Pages>", ["Page/@DoublePage='yes' is not a valid xs:boolean"]),
        ("<Pages><Page Image='0' Type='Cover'/></Pages>", ["Page/@Type='Cover' is not a valid ComicPageType"]),
        ("<AgeRating>PG-13</AgeRating>", ["AgeRating='PG-13' is not a valid AgeRating"]),
    ],
    ids=[
        "duplicate",
        "pages-child",
        "page-no-image",
        "page-attribute",
        "page-int",
        "page-boolean",
        "page-type",
        "enum",
    ],
)
def test_violation_kinds(body, want):
    assert comicinfo.validate(doc(body)) == want, "each schema rule reports its own violation"


@budget(load="pure")
@pytest.mark.parametrize(
    "body",
    [
        "<Pages><Page Image='0' DoublePage='1'/><Page Image='1' DoublePage='false'/></Pages>",
        "<Pages><Page Image='0' Type='FrontCover InnerCover'/></Pages>",
        "<Volume>-1</Volume>",
        "<Count> 12 </Count>",
        "<Summary></Summary>",
        "<CommunityRating>0</CommunityRating>",
        "<CommunityRating>5.0</CommunityRating>",
    ],
    ids=["booleans", "page-type-list", "negative-int", "padded-int", "empty-value", "rating-floor", "rating-ceiling"],
)
def test_valid_values(body):
    assert comicinfo.validate(doc(body)) == [], (
        "xs:boolean 1/false, a ComicPageType list, signed and padded integers, an empty element, a Rating 0..5 pass"
    )


@budget(load="pure")
@pytest.mark.parametrize("value", ["5.1", "-0.5", "five"], ids=["over-5", "negative", "not-a-number"])
def test_rating_outside_0_to_5_is_invalid(value):
    assert comicinfo.validate(doc(f"<CommunityRating>{value}</CommunityRating>")) == [
        f"CommunityRating='{value}' is not a valid Rating"
    ], "CommunityRating is a decimal in 0..5"


# field_ok


@budget(load="pure")
@pytest.mark.parametrize(
    ("name", "value", "want"),
    [
        ("Series", "Anything at all", True),
        ("Volume", "2", True),
        ("Volume", "1.5", False),
        ("Manga", "YesAndRightToLeft", True),
        ("Manga", "Maybe", False),
        ("CommunityRating", "4.5", True),
        ("CommunityRating", "6", False),
        ("BlackAndWhite", "No", True),
        ("Pages", "", False),
        ("PublishingStatusTachiyomi", "Completed", False),
    ],
    ids=[
        "string",
        "int",
        "int-decimal",
        "enum",
        "enum-unknown",
        "rating",
        "rating-over-5",
        "yes-no",
        "pages",
        "unknown-element",
    ],
)
def test_field_ok(name, value, want):
    assert comicinfo.field_ok(name, value) is want, (
        "a ComicInfo element other than Pages, with a value valid for its schema type"
    )


# build


@budget(load="pure")
def test_built_part_one_is_valid(part_one):
    assert comicinfo.validate(part_one) == [], "every element given builds into a valid document"


@budget(load="pure")
def test_localized_series_sits_right_after_series(part_one):
    assert part_one.index(b"<Series>") < part_one.index(b"<LocalizedSeries>") < part_one.index(b"<Number>"), (
        "Kavita's LocalizedSeries extension is placed between Series and Number"
    )


@budget(load="pure")
def test_page_entries_keep_their_attributes(part_one):
    assert b'<Page Image="1" DoublePage="true" ImageSize="98304" ImageWidth="1600" ImageHeight="1200" />' in part_one, (
        "a Page entry is written with every attribute given, in the given order"
    )


@budget(load="pure")
def test_series_after_pages_is_out_of_order(part_one):
    bad = part_one.replace(b"<Series>A Fairytale for the Demon Lord</Series>", b"").replace(
        b"</ComicInfo>", b"<Series>A Fairytale for the Demon Lord</Series></ComicInfo>"
    )
    assert "element Series out of schema order" in comicinfo.validate(bad), "the validator enforces the schema order"


@budget(load="pure")
def test_black_and_white_must_be_yes_no(part_one):
    assert comicinfo.validate(part_one.replace(b">No<", b">Maybe<")) == [
        "BlackAndWhite='Maybe' is not a valid YesNo"
    ], "BlackAndWhite is the YesNo enumeration"


@budget(load="pure")
def test_build_skips_empty_fields():
    xml = comicinfo.build({"Series": "S", "Title": "", "Volume": None, "Number": 3})
    assert comicinfo.read_all(xml) == {"Series": "S", "Number": "3"}, "the given values are written"
    assert (b"<Title" in xml, b"<Volume" in xml, b"<Pages" in xml) == (False, False, False), (
        "empty fields and absent pages leave no element"
    )


@budget(load="pure")
def test_build_refuses_unknown_elements():
    with pytest.raises(ValueError, match=r"not ComicInfo elements: \['PublishingStatusTachiyomi'\]"):
        comicinfo.build({"Series": "S", "PublishingStatusTachiyomi": "Completed"})


@budget(load="pure")
def test_build_refuses_an_invalid_value():
    with pytest.raises(ValueError, match=r"built ComicInfo is invalid: \[\"Volume='1\.5' is not a valid xs:int\"\]"):
        comicinfo.build({"Series": "S", "Volume": "1.5"})


# valid_fields, read_all


@budget(load="pure")
def test_valid_fields_of_a_suwayomi_file():
    got = comicinfo.valid_fields(fx.suwayomi_comicinfo(title="Chapter 4 : Where Is She?", number="4"))
    assert (got["Series"], got["Title"], got["Number"]) == ("Some Series", "Chapter 4 : Where Is She?", "4")
    assert "Volume" not in got, "an absent element is left out"


@budget(load="pure")
def test_read_all_of_a_suwayomi_file():
    assert comicinfo.read_all(fx.suwayomi_comicinfo()) == {
        "Title": "Chapter 1",
        "Series": "Some Series",
        "Number": "1",
        "Summary": "A summary.",
        "Writer": "Writer",
        "Penciller": "Artist",
        "Genre": "Action, Fantasy",
        "Web": "https://example.org/series/chapter/1",
        f"{TY}PublishingStatusTachiyomi": "Completed",
        "Day": "23",
        "Month": "9",
        "Year": "2024",
    }, "every non-empty top-level element as written, unknown elements included"


@budget(load="pure")
def test_read_all_skips_pages_and_empty_elements():
    assert comicinfo.read_all(fx.pipeline_comicinfo(title="", cover=True)) == {
        "Series": "Some Series",
        "Number": "1",
        "Year": "2024",
        "Month": "9",
        "Day": "23",
        "Translator": "Group",
        "Manga": "Yes",
    }, "Pages and empty elements are left out"


@budget(load="pure")
def test_read_all_refuses_xml_that_does_not_parse():
    with pytest.raises(ET.ParseError):
        comicinfo.read_all(b"<ComicInfo>")


# ---------------------------------------------------------------- a download's ComicInfo.xml


@budget(load="fs")
def test_every_download_reader_takes_the_last_valid_copy_of_a_repeated_element(tmp_path):
    """1 rule for a download's ComicInfo fields (valid_fields): of a repeated element, its last valid copy."""
    page = {"001.jpg": fx.jpeg(fx.manga_page(seed=1))}
    xml = b"<ComicInfo><Number>3</Number><Number>4</Number><Volume>2</Volume><Volume>x</Volume></ComicInfo>"
    path = fx.cbz(tmp_path / "Teaser.cbz", page, comicinfo=xml)
    want = {"Number": "4", "Volume": "2"}
    assert comicinfo.parse_download_xml(xml) == (want, None), "discover's and validation's read"
    assert comicinfo.read_download(path)[0] == want, "the comicinfo stage's read: Volume x is invalid, Volume 2 kept"
    assert comicinfo.download_number(path) == "4", "the Number conversions and notices read is the same copy"
    found = adoption.plan("library/S/Teaser.cbz", ["001.jpg"], xml)
    assert isinstance(found, adoption.File), found
    assert (found.number, found.volume) == ("4", "2"), "an adopted file's fields are read as a download's"
    seven = b"<ComicInfo><Number/><Number>7</Number></ComicInfo>"
    empty_first = fx.cbz(tmp_path / "Teaser 2.cbz", page, comicinfo=seven)
    assert comicinfo.download_number(empty_first) == "7", "an empty first Number is no Number: the next one is read"


@budget(load="fs")
def test_download_xml_gives_the_xml_or_why_it_is_not_used(tmp_path):
    page = {"001.jpg": fx.jpeg(fx.manga_page(seed=1))}
    good = b"<ComicInfo><Number>5</Number></ComicInfo>"
    assert comicinfo.download_xml(fx.cbz(tmp_path / "g.cbz", page, comicinfo=good)) == (good, None)
    assert comicinfo.download_xml(fx.cbz(tmp_path / "n.cbz", page)) == (None, None), "none: nothing to say"
    xml, why = comicinfo.download_xml(fx.cbz(tmp_path / "b.cbz", page, comicinfo=b"<ComicInfo>"))
    assert xml is None
    assert present(why).startswith("ComicInfo.xml does not parse: ParseError")
    xml, why = comicinfo.download_xml(fx.crc_bad_comicinfo(tmp_path / "c.cbz", page))
    assert xml is None
    assert present(why).startswith("ComicInfo.xml cannot be read: BadZipFile")


@budget(load="fs")
def test_a_comicinfo_that_does_not_parse_gives_no_number_and_no_fields(tmp_path):
    path = fx.cbz(tmp_path / "Chapter 7.cbz", {"001.jpg": fx.jpeg(fx.manga_page(seed=1))}, comicinfo=b"<Comic")
    assert comicinfo.download_number(path) == "", "read as no ComicInfo.xml, not raised"
    fields, item = comicinfo.read_download(path)
    assert (fields, item.number) == ({}, "7"), "no fields; the name still numbers it"
    bogus = fx.cbz(
        tmp_path / "Chapter 8.cbz",
        {"001.jpg": fx.jpeg(fx.manga_page(seed=1))},
        comicinfo=b'<?xml version="1.0" encoding="bogus"?><ComicInfo/>',
    )
    assert comicinfo.read_download(bogus)[0] == {}, (
        "a bogus encoding (LookupError) is read as missing too: naming reads every sibling through this"
    )


@budget(load="pure")
def test_build_strips_xml_control_chars_and_enforces_int32_int64_and_rating_bounds():
    """M14: build strips XML 1.0 illegal control chars; field_ok enforces ASCII int32/int64 and 1-decimal rating."""
    xml = comicinfo.build({"Series": "Alpha\x0bBeta\x01", "Title": "\x0b", "Summary": "Line1\x0cLine2", "Number": "1"})
    assert comicinfo.read_all(xml) == {"Series": "AlphaBeta", "Summary": "Line1Line2", "Number": "1"}
    assert b"<Title" not in xml, "control-char-only field is omitted after stripping"
    page_xml = comicinfo.build({"Series": "S"}, pages=[{"Image": 0, "Key": "pg\x0b1"}])
    assert b'Key="pg1"' in page_xml, "Page attribute values have XML control chars stripped"
    assert not comicinfo.field_ok("Year", "1700000000000"), "Year is 32-bit xs:int"
    assert not comicinfo.field_ok("Year", "\uff11"), "fullwidth digits rejected"
    assert comicinfo.field_ok("Year", "2026")
    assert not comicinfo.field_ok("CommunityRating", "5e-1"), "scientific notation rejected"
    assert not comicinfo.field_ok("CommunityRating", "4.25"), "more than 1 fraction digit rejected"
    assert not comicinfo.field_ok("CommunityRating", "5.1"), "above 5 rejected"
    assert comicinfo.field_ok("CommunityRating", "4.5")
    assert comicinfo.field_ok("CommunityRating", "5")
    # Page/@ImageSize is xs:long (64-bit) while Page/@ImageWidth is xs:int (32-bit)


@budget(load="pure")
def test_build_writes_xml_declaration_namespaces_exact_int_and_bool_bounds_and_read_pages():
    """Checks XML declaration, namespaces, exact int32/int64/boolean bounds, and read_pages."""
    xml = comicinfo.build(
        {"Series": "Solo", "Title": "", "Volume": None, "Number": "1", "Year": 2**31 - 1, "Count": -(2**31)},
        pages=[{"Image": 0, "Type": "FrontCover", "DoublePage": "0", "ImageSize": 2**63 - 1}],
    )
    assert xml.startswith(b"<?xml ")
    assert b'xmlns:xsd="http://www.w3.org/2001/XMLSchema"' in xml
    assert b'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"' in xml
    assert b"<Title" not in xml
    assert b"<Number>1</Number>" in xml
    assert comicinfo.read_pages(xml) == [
        {"Image": "0", "Type": "FrontCover", "DoublePage": "0", "ImageSize": str(2**63 - 1)}
    ]
    xml_min64 = comicinfo.build({"Series": "S"}, pages=[{"Image": 0, "ImageSize": -(2**63)}])
    assert comicinfo.read_pages(xml_min64) == [{"Image": "0", "ImageSize": str(-(2**63))}]
    assert comicinfo.read_pages(comicinfo.build({"Series": "Solo"})) == []
    with pytest.raises(ValueError, match="ImageSize"):
        comicinfo.build({"Series": "S"}, pages=[{"Image": 0, "ImageSize": "not-int"}])


@budget(load="fs")
def test_parse_download_xml_download_number_read_download_and_read_stored(tmp_path):
    """Checks parse_download_xml, download_number, read_download, and read_stored with and without stored dict."""
    assert comicinfo.parse_download_xml(b"<ComicInfo><Number>5</Number></ComicInfo>", "err") == ({}, "err")
    xml_bytes = b"<ComicInfo><Number>5</Number><Title/><Year>bad</Year><Pages><Page Image='0'/></Pages></ComicInfo>"
    assert comicinfo.parse_download_xml(xml_bytes, None) == ({"Number": "5"}, None)

    page = {"001.jpg": fx.jpeg(fx.manga_page(seed=1))}
    cbz_num = fx.cbz(tmp_path / "Unnumbered.cbz", page, comicinfo=xml_bytes)
    assert comicinfo.download_number(cbz_num) == "5"
    fields, item = comicinfo.read_download(cbz_num)
    assert fields == {"Number": "5"}
    assert item.number == "5"

    cbz_none = fx.cbz(tmp_path / "Chapter 9.cbz", page)
    assert comicinfo.download_number(cbz_none) == ""
    assert comicinfo.read_download(cbz_none)[1].number == "9"

    # read_stored: None falls back to read_download; dict uses stored Number or falls back to stem
    assert comicinfo.read_stored(None, cbz_num)[0] == {"Number": "5"}
    stored_fields, stored_item = comicinfo.read_stored({"Number": "12"}, cbz_num)
    assert stored_fields == {"Number": "12"}
    assert stored_item.number == "12"
    empty_fields, empty_item = comicinfo.read_stored({}, cbz_none)
    assert empty_fields == {}
    assert empty_item.number == "9"
    big = str(2**40)
    assert comicinfo.validate(comicinfo.build({"Series": "S"}, pages=[{"Image": 0, "ImageSize": big}])) == []
    with pytest.raises(ValueError, match="not a valid xs:int"):
        comicinfo.build({"Series": "S"}, pages=[{"Image": 0, "ImageWidth": big}])
