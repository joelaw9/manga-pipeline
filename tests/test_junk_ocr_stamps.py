"""Unit tests for deterministic OCR-anchored stamp inpainting (`manga_pipeline/junk/ocr_stamps.py`)."""

import re
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from manga_pipeline import images
from manga_pipeline.junk import canvas, junk_domains, ocr, ocr_stamps, segment

from tests.timing import budget

_WORDS: ocr.WordLists = {
    "keywords": ["read at", ".com", ".org", ".net", ".gg", ".io", ".me", "*scans", "discord", "support us"],
    "weak": [".com", ".org", ".net", ".gg", ".io", ".me", "*scans"],
    "paired": ["read at", "support us"],
    "suppress": [],
}


def _make_seg(tmp_path: Path, pages: list[tuple[str, tuple[int, int]]], *, layout: canvas.Layout = "strip"):
    paths: list[str] = []
    names: list[str] = []
    sizes: list[tuple[int, int]] = []
    for i, (name, (w, h)) in enumerate(pages):
        rng = np.random.default_rng(100 + i)
        arr = rng.integers(40, 200, size=(h, w, 3), dtype=np.uint8)
        p = tmp_path / name
        Image.fromarray(arr, "RGB").save(p, "PNG")
        paths.append(str(p))
        names.append(name)
        sizes.append((w, h))
    return segment.segment_chapter(paths, names, sizes, layout=layout)


def _make_seg_arr(tmp_path: Path, arr: np.ndarray, name: str = "001.png", *, layout: canvas.Layout = "strip"):
    p = tmp_path / name
    Image.fromarray(arr, "RGB").save(p, "PNG")
    h, w = arr.shape[:2]
    return segment.segment_chapter([str(p)], [name], [(w, h)], layout=layout)


def _draw_stripes(arr: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> None:
    """Paint high-contrast vertical stripes into `[x0:x1, y0:y1]` to simulate icon strokes."""
    for x in range(max(0, x0), min(arr.shape[1], x1), 4):
        arr[max(0, y0) : min(arr.shape[0], y1), x : x + 2] = 20


def _ctx(
    *,
    taken_ranges: tuple[tuple[int, int], ...] = (),
    existing_overlays: dict[int, list[images.Box]] | None = None,
) -> ocr_stamps.StampContext:
    return ocr_stamps.StampContext(
        words=_WORDS,
        domains=junk_domains.PURE_JUNK_DOMAINS,
        taken_ranges=taken_ranges,
        existing_overlays=existing_overlays,
    )


@budget(load="fs")
@pytest.mark.parametrize(
    ("profile", "boxes", "mask_is_full"),
    [
        ("asura", [((4, 100, 180, 134), "ASURACOMIC.NET")], False),
        ("asura", [((400, 100, 580, 134), "asurascans.com")], False),
        ("asura", [((300, 100, 460, 132), "ASURA.GG")], False),
        ("lua", [((400, 110, 580, 140), "LUACOMIC.NET"), ((420, 82, 510, 104), "READ AT")], False),
        ("luascans", [((400, 110, 580, 140), "LUASCANS.COM"), ((420, 82, 510, 104), "READ AT")], False),
        (
            "violet",
            [((380, 120, 580, 152), "VIOLETSCANS.org"), ((370, 96, 590, 122), "READ THIS SERIES ONLY AT:")],
            False,
        ),
        (
            "violet",
            [((380, 120, 580, 152), "VIOLETSCANS.COM"), ((370, 96, 590, 122), "READ THIS SERIES ONLY AT:")],
            False,
        ),
        ("madara", [((380, 120, 580, 152), "madarascans.com")], False),
        ("madara", [((380, 120, 580, 152), "madarascans.com"), ((395, 96, 550, 114), "READ ONLY AT")], False),
        (
            "drake",
            [
                ((260, 100, 520, 132), "DRAKESCANS.COM"),
                ((300, 68, 410, 94), "READ AT"),
                ((290, 138, 480, 162), "TO SUPPORT US!"),
            ],
            False,
        ),
        ("likemanga", [((300, 100, 520, 132), "likemanga.io")], True),
        ("likemanga", [((300, 100, 520, 132), "ljkemanga.jo")], True),
        ("likemanga", [((300, 100, 520, 132), "likemanga ink")], True),
        ("violet", [((380, 120, 580, 152), "wwww.violetscans.org")], False),
        ("drake", [((260, 100, 520, 132), "website drakescans.com")], False),
        ("drake", [((260, 100, 520, 132), "at drakescans,com")], False),
        ("lua", [((400, 110, 580, 140), "LUACOMIC.ORG")], False),
        ("mangastic", [((300, 100, 520, 132), "mangastic9.com"), ((320, 72, 410, 94), "READ AT")], False),
        ("mangastic", [((300, 100, 520, 132), "Read at MANGASTIC9COM")], True),
        ("mangastic", [((300, 100, 520, 132), "mangastic9,com")], True),
        ("mangastic", [((300, 100, 520, 132), "MangaStic.me")], True),
        ("mangastic", [((300, 100, 520, 132), "MangaStic.cc")], True),
        ("mangayy", [((300, 100, 520, 132), "mangayy.org")], True),
        ("mangayy", [((300, 100, 520, 132), "mangayy.com")], True),
        ("1stkissmanga", [((300, 100, 540, 132), "1stkissmanga.io")], True),
        ("1stkissmanga", [((300, 100, 540, 132), "1stkissmanga.me")], True),
        (
            "manhuaplus",
            [((300, 100, 520, 132), "manhuaplus.com"), ((320, 72, 440, 94), "READ FIRST AT:")],
            False,
        ),
        ("manhuaga", [((300, 100, 520, 132), "manhuaga.com"), ((320, 72, 410, 94), "READ AT")], False),
        ("mgread", [((300, 100, 520, 132), "mgread.io")], True),
        ("mgread", [((300, 100, 520, 132), "mgread.com")], True),
        ("acloudmerge", [((300, 100, 520, 132), "acloudmerge.com")], True),
        ("artlapsa", [((300, 100, 480, 126), "artlapsa.com")], False),
        ("rinkocomics", [((300, 100, 480, 126), "rinkocomics.com")], False),
        ("asmotoon", [((300, 100, 500, 128), "asmotoon.com"), ((320, 72, 410, 94), "READ AT:")], True),
        ("nightscans", [((300, 100, 500, 128), "from: night-scans.org"), ((320, 72, 410, 94), "READ AT")], False),
        ("bibimanga", [((380, 260, 484, 276), "bibimanga.com"), ((380, 222, 484, 238), "BiBiManga")], True),
        ("valir", [((300, 100, 440, 126), "VALIRSCANS.COM")], True),
        ("valir", [((300, 100, 440, 126), "https://valirscans,com")], True),
        ("vortex", [((300, 100, 450, 130), "VORTEXSCANS.COM")], True),
        ("sirenscans", [((300, 100, 496, 152), "SIRENSCANS.COM")], False),
        ("sirenscans", [((300, 100, 496, 152), "SIRENSCANS.ORG")], False),
        ("sirenscans", [((300, 100, 496, 152), "SIRENSCANS COM")], False),
        ("utoon", [((300, 100, 480, 138), "UTOON.NET")], True),
        ("utoon", [((300, 100, 480, 138), "JTOONNET")], True),
        ("reset_scan", [((300, 100, 500, 136), "RESET-SCAN.CO")], True),
        ("reset_scan", [((300, 100, 500, 136), "RESET-SCAN.ORG")], True),
        ("reset_scan", [((300, 100, 500, 136), "RESET SCAN.CO")], True),
        ("hivetoon", [((300, 100, 468, 138), "HIVETOON.COM")], False),
        (
            "manhuaplus",
            [
                ((300, 100, 520, 132), "MANHUAPLUS.COM"),
                ((180, 56, 640, 90), "FASTER RELEASE PLEASE READ ON"),
                ((130, 12, 690, 46), "IF YOU ENJOYED THIS SERIES AND WANT A"),
            ],
            False,
        ),
        (
            "shojoscans",
            [
                ((300, 120, 520, 150), "SHOJOSCANS.COM"),
                ((300, 92, 520, 114), "YOU CAN READ THE CHAPTER ON:"),
            ],
            False,
        ),
        (
            "thunder_opaque",
            [
                ((300, 120, 560, 146), "EN-THUNDERSCANS.COM"),
                ((300, 92, 560, 114), "YOU CAN READ THE CHAPTER ON:"),
            ],
            False,
        ),
        ("magustoon", [((219, 400, 454, 453), "magustoon.com")], False),
        ("magustoon", [((219, 400, 454, 453), "MAGUSTOON.ORG")], False),
        ("scythescans", [((78, 384, 294, 416), "scythescans.com")], False),
        (
            "manhuafast",
            [((14, 490, 306, 539), "MANHUAFAST.NET"), ((50, 450, 270, 494), "READ FIRST AT")],
            False,
        ),
        (
            "manhuafast",
            [((6, 653, 265, 698), "MANHUAFASTNET"), ((41, 621, 227, 656), "READ FIRST AT")],
            False,
        ),
        (
            "ezmanga",
            [((66, 439, 209, 467), "EZMANGA.ORG"), ((66, 423, 190, 443), "VISIT OUR WEBSITE:")],
            False,
        ),
        (
            "ezmanga",
            [((112, 517, 348, 562), "EZMANGA.ORG"), ((112, 490, 314, 521), "VISIT OUR WEBSITE :")],
            False,
        ),
        (
            "ezmanga",
            [((110, 592, 344, 638), "EZMANGA.ORG"), ((111, 566, 300, 595), "VISITOUR WEBSITE")],
            False,
        ),
        ("zinmanga", [((600, 200, 706, 222), "zinmanga.net")], True),
        ("zinmanga", [((600, 200, 706, 222), "zinmanga.com")], True),
        ("nightscans", [((56, 426, 194, 454), "nightsup.net")], False),
        ("nightscans", [((56, 426, 194, 454), "nightsup net")], False),
        ("nightscans", [((200, 100, 380, 128), "NIGHT-SCANS.COM")], False),
        ("magusmanga", [((300, 100, 524, 142), "MAGUSMANGA.COM")], False),
        ("qi", [((200, 100, 365, 142), "QIMANGA.COM")], False),
        ("qi", [((200, 100, 365, 142), "QISCANS.ORG")], False),
        (
            "qi",
            [
                ((200, 110, 365, 152), "QISCANS.ORG"),
                ((200, 82, 365, 106), "Discover more chapters on:"),
            ],
            False,
        ),
        (
            "kaiscans_arrow",
            [
                ((200, 110, 500, 162), "KAISCANS.COM"),
                ((215, 62, 340, 92), "READ AT:"),
            ],
            False,
        ),
        ("kaiscans", [((200, 100, 500, 146), "KAISCANS.COM")], False),
        ("akaicomic", [((300, 100, 468, 142), "READ ON AKAICOMIC.ORG")], False),
        ("drakecomic", [((200, 100, 424, 150), "DRAKECOMIC.ORG")], False),
    ],
    ids=[
        "asura-flush-left",
        "asura-right",
        "asura-gg",
        "lua-companion",
        "luascans-companion",
        "violet-2px-overlap",
        "violet-com",
        "madara",
        "madara-companion",
        "drake-pill",
        "likemanga-lines",
        "likemanga-ocr-typo-jo",
        "likemanga-space-ink",
        "violet-wwww",
        "drake-website",
        "drake-at-comma",
        "lua-org",
        "mangastic-lines",
        "mangastic-lost-dot",
        "mangastic-misread-dot",
        "mangastic-me",
        "mangastic-cc",
        "mangayy-org",
        "mangayy-com",
        "1stkissmanga-io",
        "1stkissmanga-me",
        "manhuaplus-lines",
        "manhuaga-lines",
        "mgread-io",
        "mgread-com",
        "acloudmerge-com",
        "artlapsa-pill",
        "rinkocomics-pill",
        "asmotoon-pill",
        "nightscans-pill",
        "bibimanga-pill",
        "valir-pill",
        "valir-url-comma",
        "vortex-pill",
        "sirenscans-com",
        "sirenscans-org",
        "sirenscans-space-com",
        "utoon-pill",
        "utoon-jtoonnet",
        "reset-scan-co",
        "reset-scan-org",
        "reset-scan-space-co",
        "hivetoon-com",
        "manhuaplus-banner",
        "shojoscans-pill",
        "thunder-opaque-pill",
        "magustoon-com",
        "magustoon-org",
        "scythescans-com",
        "manhuafast-net",
        "manhuafast-lost-dot",
        "ezmanga-org",
        "ezmanga-space-colon",
        "ezmanga-visitour",
        "zinmanga-net",
        "zinmanga-com",
        "nightscans-nightsup",
        "nightscans-nightsup-space",
        "nightscans-hyphen-com",
        "magusmanga-com",
        "qi-qimanga-com",
        "qi-scans-org",
        "qi-scans-companion",
        "kaiscans-arrow",
        "kaiscans-bare",
        "akaicomic-read-on",
        "drakecomic-org",
    ],
)
def test_every_profile_matches_and_builds_expected_mask(
    tmp_path: Path, profile: str, boxes: list[ocr.TextBox], *, mask_is_full: bool
):
    """Every stamp profile matches anchored lines, joins companions, and builds a full, shaped or sparse mask."""
    seg = _make_seg(tmp_path, [("001.png", (800, 1200))])
    res = ocr_stamps.find_stamps(seg.cv, seg.units[0], boxes, _ctx())
    assert res.refused is None
    assert len(res.matches) == 1
    m = res.matches[0]
    assert m.profile == profile
    assert m.page == 0
    mask = images.mask_of(m.mask, m.box)
    assert bool(mask.any())
    assert bool(mask.all()) is mask_is_full


@budget(load="pure")
@pytest.mark.parametrize(
    ("text", "expect"),
    [
        ("What was that?\n  LIKEMANGA.IO \nRun!", True),
        ("visit likemanga.io to read the latest updated manga", False),
        ("sevenseasentertainment.com", False),
        ("", False),
        ("KAISCANS.COM", True),
        ("READ AT:\nKAISCANS.COM", True),
        ("NIGHTSUP.NET", True),
        ("MAGUSTOON.COM", True),
        ("QIMANGA.COM", True),
        ("READ ON AKAICOMIC.ORG", True),
        ("DRAKECOMIC.ORG", True),
        ("WWW.MAGUSTOON.COM", False),
        ("WWW.MAGUSMANGA.COM", False),
        ("AKAICOMIC.ORG", False),
        ("READ ON WWW.AKAICOMIC.ORG", False),
        ("WEBSITE DRAKECOMIC.ORG", False),
    ],
    ids=[
        "own-line",
        "inside-a-sentence",
        "official-address",
        "no-text",
        "kaiscans-bare-fallback",
        "kaiscans-arrow-companion",
        "nightsup-net",
        "magustoon-com",
        "qimanga-com",
        "akaicomic-read-on",
        "drakecomic-org",
        "magustoon-www-excluded",
        "magusmanga-www-excluded",
        "akaicomic-bare-excluded",
        "akaicomic-www-excluded",
        "drakecomic-website-excluded",
    ],
)
def test_might_contain_stamp_needs_a_whole_stamp_line(text: str, *, expect: bool):
    """Only a text with a line that is a profile's whole anchor might hold a stamp."""
    assert ocr_stamps.might_contain_stamp(text) is expect


@budget(load="fs")
@pytest.mark.parametrize(
    ("anchor_box", "stripe_side", "expect"),
    [
        ((4, 100, 180, 134), "none", "flush"),
        ((80, 100, 260, 134), "right", "right"),
        ((400, 100, 580, 134), "left", "left"),
        ((400, 100, 580, 134), "both", "both"),
        ((400, 100, 580, 134), "none", "both"),
    ],
    ids=[
        "flush-left",
        "margined-icon-right",
        "icon-left",
        "ambiguous-busy-both-sides",
        "zero-gradient-both-sides",
    ],
)
def test_asura_shape_is_drawn_to_the_logos_side_or_to_both(
    tmp_path: Path, anchor_box: images.Box, stripe_side: str, expect: str
):
    """The side with the more drawn strokes is the logo's; the shape is drawn both ways when neither is clearly so."""
    arr = np.full((600, 800, 3), 255, dtype=np.uint8)
    # Draw a textured panel well below the anchor band so segment_chapter emits a unit on pages layout.
    rng = np.random.default_rng(7)
    arr[350:550, 50:750] = rng.integers(40, 200, size=(200, 700, 3), dtype=np.uint8)
    ax0, ay0, ax1, ay1 = anchor_box
    if stripe_side in ("left", "both"):
        _draw_stripes(arr, ax0 - 55, ay0 - 5, ax0 - 25, ay1 + 5)
    if stripe_side in ("right", "both"):
        _draw_stripes(arr, ax1 + 25, ay0 - 5, ax1 + 55, ay1 + 5)
    seg = _make_seg_arr(tmp_path, arr, layout="pages")
    cache: dict[str, Image.Image] = {}
    ctx = ocr_stamps.StampContext(words=_WORDS, domains=junk_domains.PURE_JUNK_DOMAINS, native_cache=cache)
    res = ocr_stamps.find_stamps(seg.cv, seg.units[0], [(anchor_box, "ASURASCANS.COM")], ctx)
    assert res.refused is None
    assert len(res.matches) == 1
    m = res.matches[0]
    pad_l = ax0 - m.box[0]
    pad_r = m.box[2] - ax1
    if expect == "flush":
        assert m.box == (0, 78, 251, 157), "the left logo is cut at the page's edge, the right one is whole"
    elif expect == "right":
        assert pad_r > pad_l
    elif expect == "left":
        assert pad_l > pad_r
    else:
        assert abs(pad_l - pad_r) <= 1
    assert seg.cv.pages[0]["path"] in cache


_ASURA_LINE: images.Box = (300, 300, 482, 332)  # 13 px a character


@budget(load="fs")
@pytest.mark.parametrize(
    ("logo", "colour", "strokes", "op_box"),
    [
        ("left", (110, 40, 170), False, (248, 286, 503, 347)),
        ("right", (110, 40, 170), False, (280, 286, 535, 347)),
        ("right", (110, 40, 170), True, (280, 286, 535, 347)),
        ("", (110, 40, 170), False, (248, 286, 535, 347)),
        ("left", (70, 70, 75), False, (228, 277, 512, 356)),
    ],
    ids=["bar-left", "bar-right", "bar-right-beside-drawn-strokes", "bar-with-no-clear-logo", "grey-arrow"],
)
def test_asura_plate_colour_picks_the_shape_and_a_bars_side(
    tmp_path: Path, logo: str, colour: tuple[int, int, int], op_box: images.Box, *, strokes: bool
):
    """A plate purple above and below the letters has the bar's shape and its purple logo's side, strokes or not."""
    arr = np.full((700, 800, 3), 255, dtype=np.uint8)
    arr[450:650, 50:750] = np.random.default_rng(7).integers(40, 200, size=(200, 700, 3), dtype=np.uint8)
    x0, y0, x1, y1 = _ASURA_LINE
    arr[y0 - 4 : y1 + 4, x0 - 6 : x1 + 6] = colour
    _draw_stripes(arr, x0, y0 + 4, x1, y1 - 4)
    for side, lx0, lx1 in (("left", x0 - 44, x0 - 4), ("right", x1 + 4, x1 + 44)):
        if logo == side:
            arr[y0 - 4 : y1 + 4, lx0:lx1] = colour
            _draw_stripes(arr, lx0, y0, lx1, y1)
    if strokes:
        _draw_stripes(arr, x0 - 74, y0 - 6, x0 - 30, y1 + 6)
    seg = _make_seg_arr(tmp_path, arr, layout="pages")
    (m,) = ocr_stamps.find_stamps(seg.cv, seg.units[0], [(_ASURA_LINE, "ASURASCANS.COM")], _ctx()).matches
    assert m.box == op_box


@budget(load="fs")
def test_asura_bar_at_the_pages_right_edge_keeps_its_left_logo_in_the_mask(tmp_path: Path):
    """The plate's own end, all that is left of the page past the address, is not taken for a logo at the right."""
    arr = np.full((700, 800, 3), 255, dtype=np.uint8)
    arr[450:650, 50:750] = np.random.default_rng(7).integers(40, 200, size=(200, 700, 3), dtype=np.uint8)
    arr[140:180, 548:800] = (110, 40, 170)
    _draw_stripes(arr, 548, 143, 590, 177)
    _draw_stripes(arr, 594, 147, 786, 173)
    seg = _make_seg_arr(tmp_path, arr, layout="pages")
    (m,) = ocr_stamps.find_stamps(seg.cv, seg.units[0], [((594, 143, 786, 177), "ASURASCANS.COM")], _ctx()).matches
    mask = images.mask_of(m.mask, m.box)
    assert m.box[0] <= 544, "the logo's left end, 4 px clear"
    assert m.box[2] == 800, "the plate's end"
    assert mask[160 - m.box[1], 548 - m.box[0] : 800 - m.box[0]].all(), "the whole bar, logo included"


@budget(load="fs")
@pytest.mark.parametrize(
    ("text", "box", "op_box"),
    [
        ("www.asurascans.com", (248, 300, 482, 332), (240, 286, 535, 347)),
        ("asura.gg", (300, 300, 404, 332), (280, 286, 457, 347)),
    ],
    ids=["prefixed", "short"],
)
def test_asura_shape_follows_the_address_to_a_logo_at_its_right(
    tmp_path: Path, text: str, box: images.Box, op_box: images.Box
):
    """A logo at the right stands past the address's end, whatever precedes the site's name and however long it is."""
    arr = np.full((700, 800, 3), 255, dtype=np.uint8)
    arr[450:650, 50:750] = np.random.default_rng(7).integers(40, 200, size=(200, 700, 3), dtype=np.uint8)
    x0, y0, x1, y1 = box
    arr[y0 - 4 : y1 + 4, x0 - 6 : x1 + 44] = (110, 40, 170)
    _draw_stripes(arr, x0, y0 + 4, x1 + 44, y1 - 4)
    seg = _make_seg_arr(tmp_path, arr, layout="pages")
    (m,) = ocr_stamps.find_stamps(seg.cv, seg.units[0], [(box, text)], _ctx()).matches
    assert m.box == op_box


@budget(load="fs")
def test_asura_unreadable_page_raises_without_silent_fallback(tmp_path: Path):
    """Unreadable native page raises in Asura side detection instead of silently falling back."""
    seg = _make_seg(tmp_path, [("001.png", (800, 600))])
    Path(seg.cv.pages[0]["path"]).unlink()
    with pytest.raises(FileNotFoundError):
        ocr_stamps.find_stamps(seg.cv, seg.units[0], [((400, 100, 580, 134), "ASURASCANS.COM")], _ctx())


@budget(load="fs")
def test_cw_invariance_and_thin_bh_madara_companion(tmp_path: Path):
    """Pill padding stays invariant when OCR bh doubles for equal aw; thin-bh madara still joins READ ONLY AT."""
    seg = _make_seg(tmp_path, [("001.png", (800, 1200))])
    thin = ocr_stamps.find_stamps(seg.cv, seg.units[0], [((300, 200, 500, 220), "VALIRSCANS.COM")], _ctx())
    tall = ocr_stamps.find_stamps(seg.cv, seg.units[0], [((300, 200, 500, 240), "VALIRSCANS.COM")], _ctx())
    assert len(thin.matches) == 1
    assert len(tall.matches) == 1
    assert thin.matches[0].box[0] == tall.matches[0].box[0]
    assert thin.matches[0].box[2] == tall.matches[0].box[2]
    assert (200 - thin.matches[0].box[1]) == (200 - tall.matches[0].box[1])
    assert (thin.matches[0].box[3] - 220) == (tall.matches[0].box[3] - 240)

    # Thin madara anchor (aw=210, bh=15, cw=14 -> scale=max(15, 28)=28 -> 1.2*28=33.6 >= v_gap 24).
    madara = ocr_stamps.find_stamps(
        seg.cv,
        seg.units[0],
        [((320, 240, 530, 255), "MADARASCANS.COM"), ((340, 202, 490, 216), "READ ONLY AT")],
        _ctx(),
    )
    assert madara.refused is None
    assert len(madara.matches) == 1
    assert madara.matches[0].box[1] <= 194


@budget(load="fs")
def test_line_dilate_8px_and_area_cap_10pct(tmp_path: Path):
    """Line profiles dilate by LINE_DILATE_PX = 8 and MAX_STAMP_AREA_FRAC = 0.10."""
    assert ocr_stamps.LINE_DILATE_PX == 8
    assert ocr_stamps.MAX_STAMP_AREA_FRAC == 0.10
    seg = _make_seg(tmp_path, [("001.png", (800, 1200))])
    res = ocr_stamps.find_stamps(seg.cv, seg.units[0], [((300, 200, 500, 230), "likemanga.io")], _ctx())
    assert res.refused is None
    assert len(res.matches) == 1
    assert res.matches[0].box == (292, 192, 508, 238)


@budget(load="fs")
def test_companion_vertical_gap_above_anchor_symmetric(tmp_path: Path):
    """Companion line 0.8*bh above anchor joins the stamp; 1.5*bh above does not join."""
    seg = _make_seg(tmp_path, [("001.png", (800, 1200))])
    anchor: ocr.TextBox = ((300, 200, 500, 230), "LUACOMIC.NET")  # bh = 30
    # Gap = 200 - 176 = 24 = 0.8 * bh -> joins.
    joined = ocr_stamps.find_stamps(seg.cv, seg.units[0], [anchor, ((320, 156, 430, 176), "READ AT")], _ctx())
    assert joined.refused is None
    assert len(joined.matches) == 1
    assert joined.matches[0].box[1] <= 150

    # Gap = 200 - 155 = 45 > 1.2 * max(30, 33.3) -> stays separate (not joined into stamp box).
    apart = ocr_stamps.find_stamps(seg.cv, seg.units[0], [anchor, ((320, 135, 430, 155), "READ AT")], _ctx())
    assert apart.refused is None
    assert len(apart.matches) == 1
    assert apart.matches[0].box[1] > 155

    # Same-baseline side-by-side split companion (v_gap = -bh) must still join into 1 stamp.
    beside = ocr_stamps.find_stamps(seg.cv, seg.units[0], [anchor, ((190, 200, 290, 230), "READ AT")], _ctx())
    assert beside.refused is None
    assert len(beside.matches) == 1
    assert beside.matches[0].box[0] <= 190


@budget(load="fs")
def test_cover_prefixed_chapter_and_unsplit_interior_page_edges(tmp_path: Path):
    """Cover-prefixed archive index stays exact, and unsplit interior pages allow flush-bottom stamps."""
    pages = [
        ("000_cover.jpg", (800, 1200)),
        ("001.png", (800, 1200)),
        ("002.png", (800, 1200)),
        ("003.png", (800, 1200)),
    ]
    seg = _make_seg(tmp_path, pages, layout="pages")
    assert seg.cv.pages[0]["page"] == 1
    u_mid = next(u for u in seg.units if u["page_index"] == 2)
    # Flush-bottom stamp on interior unsplit page 2: padding goes past 1200, must NOT be treated as cross-page.
    res = ocr_stamps.find_stamps(seg.cv, u_mid, [((400, 1165, 580, 1197), "asurascans.com")], _ctx())
    assert res.refused is None
    assert len(res.matches) == 1
    assert res.matches[0].page == 2


@budget(load="fs")
@pytest.mark.parametrize("weak", ["flamescans.org", "manhwaclan.com"])
def test_refuses_residual_weak_keyword_on_tall_panel(tmp_path: Path, weak: str):
    """Residual weak domain keywords are caught on tall 2400 px panels (height=0 passed to ocr.text_hits)."""
    seg = _make_seg(tmp_path, [("001.png", (800, 2400))])
    anchor: ocr.TextBox = ((400, 200, 580, 232), "asurascans.com")
    res = ocr_stamps.find_stamps(seg.cv, seg.units[0], [anchor, ((40, 2000, 220, 2030), weak)], _ctx())
    assert res.matches == ()
    assert res.refused is not None
    assert "residual" in res.refused


@budget(load="fs")
def test_refuses_story_overlap_and_full_promo_sentence(tmp_path: Path):
    """Refuses 4px story-OCR overlap and does not match multi-word promo sentences as anchors or companions."""
    seg = _make_seg(tmp_path, [("001.png", (800, 2400))])
    anchor: ocr.TextBox = ((400, 200, 580, 232), "asurascans.com")
    touch = ocr_stamps.find_stamps(seg.cv, seg.units[0], [anchor, ((598, 200, 720, 230), "hey there!")], _ctx())
    assert touch.matches == ()
    assert touch.refused is not None
    assert "overlaps" in touch.refused

    promo = ocr_stamps.find_stamps(
        seg.cv, seg.units[0], [((100, 200, 700, 240), "READ AT LUACOMIC.NET TO SUPPORT US!")], _ctx()
    )
    assert promo.matches == ()


def _stroke_page(
    tmp_path: Path, strokes: list[tuple[images.Box, int]], *, textured: bool = False
) -> segment.SegmentResult:
    """Build 1 page of 800x1200, white over an art panel or all art, with a gray stroke for each (box, level)."""
    arr = np.full((1200, 800, 3), 255, dtype=np.uint8)
    art_top = 0 if textured else 900
    arr[art_top:] = np.random.default_rng(9).integers(40, 200, size=(1200 - art_top, 800, 3), dtype=np.uint8)
    for (x0, y0, x1, y1), level in strokes:
        arr[y0:y1, x0:x1] = level
    seg = _make_seg_arr(tmp_path, arr)
    seg.units[0]["rows"] = (0, 1200)
    return seg


def _thick_stroke(top: int) -> list[tuple[images.Box, int]]:
    return [((400, top, 440, top + 70), 20)]


# Each stamp's line, and a stroke start 10 rows above its mask's lower edge at the stroke's columns.
_LIKEMANGA_STROKE = pytest.param("likemanga", ((300, 100, 520, 132), "likemanga.io"), 130, id="likemanga")
_VIOLET_STROKE = pytest.param("violet", ((380, 120, 580, 152), "violetscans.com"), 163, id="violet")


@budget(load="fs")
@pytest.mark.parametrize(("profile", "line", "stroke_top"), [_LIKEMANGA_STROKE, _VIOLET_STROKE])
def test_refuses_ink_crossing_the_mask_edge_on_plain_ground(
    tmp_path: Path, profile: str, line: ocr.TextBox, stroke_top: int
):
    """A dark stroke that crosses the mask's edge on a white page refuses the unit, though OCR reads no text there."""
    seg = _stroke_page(tmp_path, _thick_stroke(stroke_top))
    res = ocr_stamps.find_stamps(seg.cv, seg.units[0], [line], _ctx())
    assert (res.matches, res.refused) == ((), f"{profile} stamp edge crosses ink on plain ground")


@budget(load="fs")
@pytest.mark.parametrize(("profile", "line", "stroke_top"), [_LIKEMANGA_STROKE, _VIOLET_STROKE])
def test_ink_20px_clear_of_the_mask_does_not_refuse(tmp_path: Path, profile: str, line: ocr.TextBox, stroke_top: int):
    """The same stroke starting 20 px below the mask leaves the stamp painted."""
    seg = _stroke_page(tmp_path, _thick_stroke(stroke_top + 30))
    res = ocr_stamps.find_stamps(seg.cv, seg.units[0], [line], _ctx())
    assert res.refused is None
    assert [m.profile for m in res.matches] == [profile]


@budget(load="fs")
@pytest.mark.parametrize(("profile", "line", "stroke_top"), [_LIKEMANGA_STROKE, _VIOLET_STROKE])
def test_ink_crossing_the_mask_edge_on_art_does_not_refuse(
    tmp_path: Path, profile: str, line: ocr.TextBox, stroke_top: int
):
    """The same stroke crossing the mask's edge on textured art, where lines cross it anyway, leaves it painted."""
    seg = _stroke_page(tmp_path, _thick_stroke(stroke_top), textured=True)
    res = ocr_stamps.find_stamps(seg.cv, seg.units[0], [line], _ctx())
    assert res.refused is None
    assert [m.profile for m in res.matches] == [profile]


# Its mask is (300, 100, 400, 140), so the 6 px ring around it is 1,824 px.
_SMALL_LINE: ocr.TextBox = ((308, 108, 392, 132), "likemanga.io")


@budget(load="fs")
@pytest.mark.parametrize(
    ("strokes", "refused"),
    [
        ([((300, 94, 340, 99), 0)], True),
        ([((300, 94, 340, 99), 0), ((340, 94, 341, 95), 0)], False),
        ([((300, 94, 323, 96), 0)], True),
        ([((300, 94, 309, 99), 0)], False),
        ([((300, 94, 320, 99), 194)], True),
        ([((300, 94, 320, 99), 195)], False),
        ([((294, 94, 406, 95), 0)], True),
        ([((294, 90, 406, 94), 0)], False),
    ],
    ids=[
        "200px-off-is-89.04%-plain",
        "201px-off-is-88.98%-plain",
        "46px-is-2.52%-ink",
        "45px-is-2.47%-ink",
        "61-levels-off-is-ink",
        "60-levels-off-is-no-ink",
        "stroke-6px-outside-the-mask",
        "stroke-7px-outside-the-mask",
    ],
)
def test_ink_at_the_mask_edge_refuses_from_each_limit_on(
    tmp_path: Path, strokes: list[tuple[images.Box, int]], *, refused: bool
):
    """Of the 6 px outside the mask, 89 % plain with 2.5 % more than 60 levels off it refuses the stamp."""
    seg = _stroke_page(tmp_path, strokes)
    res = ocr_stamps.find_stamps(seg.cv, seg.units[0], [_SMALL_LINE], _ctx())
    assert res.refused == ("likemanga stamp edge crosses ink on plain ground" if refused else None)


@budget(load="fs")
def test_ink_in_the_gap_of_an_l_shaped_mask_refuses(tmp_path: Path):
    """The ring follows the mask, not its box: ink beside a short companion line refuses, under a full mask not."""
    seg = _stroke_page(tmp_path, [((360, 114, 380, 119), 0)])
    l_shape: list[ocr.TextBox] = [((308, 128, 392, 132), "MangaStic.me"), ((308, 108, 342, 112), "READ AT")]
    res = ocr_stamps.find_stamps(seg.cv, seg.units[0], l_shape, _ctx())
    assert (res.matches, res.refused) == ((), "mangastic stamp edge crosses ink on plain ground")
    full = ocr_stamps.find_stamps(seg.cv, seg.units[0], [_SMALL_LINE], _ctx())
    assert [m.box for m in full.matches] == [(300, 100, 400, 140)]


@budget(load="fs")
def test_refuses_cross_page_split_sliver_padded_seam_and_oversized_stamp(tmp_path: Path):
    """Refuses 85%/15% split anchors (min_share=0.0), padded pill crossing a seam, and oversized stamp area."""
    seg = _make_seg(tmp_path, [("001.png", (800, 500)), ("002.png", (800, 500))])
    unit = seg.units[0]
    unit["rows"] = (0, 1000)

    split = ocr_stamps.find_stamps(seg.cv, unit, [((300, 466, 520, 506), "asurascans.com")], _ctx())
    assert split.matches == ()
    assert split.refused is not None
    assert "multiple pages" in split.refused

    seam = ocr_stamps.find_stamps(seg.cv, unit, [((300, 465, 520, 495), "madarascans.com")], _ctx())
    assert seam.matches == ()
    assert seam.refused is not None
    assert "page boundary" in seam.refused

    huge = ocr_stamps.find_stamps(seg.cv, unit, [((50, 100, 750, 200), "valirscans.com")], _ctx())
    assert huge.matches == ()
    assert huge.refused is not None
    assert "cap" in huge.refused


@budget(load="fs")
@pytest.mark.parametrize("gap", [3, 10])
def test_likemanga_line_below_a_seam_is_painted_from_row_4(tmp_path: Path, gap: int):
    """A `likemanga.io` line below a page seam is 1 match whose mask keeps the first 4 rows of its page."""
    seg = _make_seg(tmp_path, [("001.png", (800, 500)), ("002.png", (800, 500))])
    unit = seg.units[0]
    unit["rows"] = (0, 1000)
    res = ocr_stamps.find_stamps(seg.cv, unit, [((300, 500 + gap, 520, 530 + gap), "LIKEMANGA.IO")], _ctx())
    assert res.refused is None
    assert [(m.page, m.box) for m in res.matches] == [(1, (292, 4, 528, 38 + gap))]


@budget(load="fs")
@pytest.mark.parametrize(
    ("top", "curr_off_px", "prev_off_px", "first_row"),
    [
        (0, 11, None, 0),
        (0, 12, None, 4),
        (0, 25, 0, 0),
        (0, 27, 0, 4),
        (0, 20, 11, 0),
        (0, 20, 12, 4),
        (0, None, 0, 4),
        (1, 0, None, 0),
        (1, 27, 0, 4),
        (6, 0, None, 0),
        (10, 0, None, 2),
        (10, None, 0, 4),
    ],
    ids=[
        "top0-95pct-plain-art-prev",
        "top0-94pct-plain-art-prev",
        "top0-89pct-plain-plain-prev",
        "top0-88pct-plain-plain-prev",
        "top0-91pct-curr-95pct-prev",
        "top0-91pct-curr-94pct-prev",
        "top0-art-plain-prev",
        "top1-plain",
        "top1-88pct-plain-held",
        "top6-plain",
        "top10-plain",
        "top10-art",
    ],
)
def test_likemanga_line_below_a_seam_uses_plain_ground_clearance(
    tmp_path: Path, top: int, curr_off_px: int | None, prev_off_px: int | None, first_row: int
):
    """Rows 0..3 start above row 4 (at max(0, ly0 - 8)) only when plain (95 %, or 89 % with 95 % plain prev)."""
    seg = _make_seg(tmp_path, [("001.png", (800, 500)), ("002.png", (800, 500))])
    if prev_off_px is not None:
        prev = Image.new("RGB", (800, 500), (255, 255, 255))
        if prev_off_px > 0:
            prev.paste((215, 215, 215), (310, 496, 310 + prev_off_px, 500))  # 40 levels off white
        prev.save(seg.cv.pages[0]["path"])
    if curr_off_px is not None:
        page = Image.new("RGB", (800, 500), (255, 255, 255))
        if curr_off_px > 0:
            page.paste((215, 215, 215), (310, 0, 310 + curr_off_px, 4))  # 40 levels off white; not edge ink
        page.save(seg.cv.pages[1]["path"])
    unit = seg.units[0]
    unit["rows"] = (0, 1000)
    res = ocr_stamps.find_stamps(seg.cv, unit, [((300, 500 + top, 520, 545), "LIKEMANGA.IO")], _ctx())
    assert res.refused is None
    assert [(m.page, m.box) for m in res.matches] == [(1, (292, first_row, 528, 53))]


@budget(load="fs")
def test_likemanga_line_at_row_12_below_seam_skips_seam_check(tmp_path: Path):
    """At top=12 (ry0=4), `_first_painted_row` is skipped so the previous page is never opened."""
    seg = _make_seg(tmp_path, [("001.png", (800, 500)), ("002.png", (800, 500))])
    curr = Image.new("RGB", (800, 500), (255, 255, 255))
    curr.paste((215, 215, 215), (310, 0, 330, 4))  # 91.5 % plain, would open page 0 if seam check ran
    curr.save(seg.cv.pages[1]["path"])
    Path(seg.cv.pages[0]["path"]).unlink()
    unit = seg.units[0]
    unit["rows"] = (0, 1000)
    res = ocr_stamps.find_stamps(seg.cv, unit, [((300, 512, 520, 545), "LIKEMANGA.IO")], _ctx())
    assert res.refused is None
    assert [(m.page, m.box) for m in res.matches] == [(1, (292, 4, 528, 53))]


@budget(load="fs")
@pytest.mark.parametrize(
    ("inside_plain", "first_row"),
    [(True, 0), (False, 4)],
    ids=["plain-only-in-scaled-span", "art-in-scaled-span"],
)
def test_likemanga_seam_prev_page_width_scaling(tmp_path: Path, *, inside_plain: bool, first_row: int):
    """A 91.5 % plain seam checks the previous page's bottom 4 rows scaled to that page's width."""
    # Two 800-wide pages set canvas modal width to 800, so page 0 (400x500) scales to top=0..1000.
    seg = _make_seg(tmp_path, [("001.png", (400, 500)), ("002.png", (800, 500)), ("003.png", (800, 500))])
    rng = np.random.default_rng(17)
    if inside_plain:
        prev_arr = rng.integers(40, 200, size=(500, 400, 3), dtype=np.uint8)
        prev_arr[496:500, 146:264] = 255  # scaled [292, 528] * 400 / 800
    else:
        prev_arr = np.full((500, 400, 3), 255, dtype=np.uint8)
        prev_arr[496:500, 146:264] = rng.integers(40, 200, size=(4, 118, 3), dtype=np.uint8)
    Image.fromarray(prev_arr, "RGB").save(seg.cv.pages[0]["path"])
    curr = Image.new("RGB", (800, 500), (255, 255, 255))
    curr.paste((215, 215, 215), (310, 0, 330, 4))  # 80 / 944 off -> 91.5 % plain, in [0.89, 0.95)
    curr.save(seg.cv.pages[1]["path"])
    unit = seg.units[0]
    unit["rows"] = (1000, 1500)
    res = ocr_stamps.find_stamps(seg.cv, unit, [((300, 1, 520, 45), "LIKEMANGA.IO")], _ctx())
    assert res.refused is None
    assert [(m.page, m.box) for m in res.matches] == [(1, (292, first_row, 528, 53))]


@budget(load="fs")
@pytest.mark.parametrize(
    ("page_w", "box", "text", "mark"),
    [
        (800, (112, 7567, 328, 7596), "violetscans.org", (0, 7522, 386, 7620)),
        (800, (94, 3826, 294, 3861), "nightscans.org", (14, 3808, 332, 3880)),
        (800, (669, 329, 736, 349), "bibimanga.com", (608, 262, 738, 375)),
        (720, (569, 11346, 704, 11371), "rinkocomics.com", (506, 11326, 719, 11387)),
        (1000, (692, 4421, 995, 4470), "drakescans.com", (608, 4398, 1000, 4480)),
        (720, (539, 3024, 665, 3048), "valirscans.com", (484, 3013, 681, 3059)),
        (800, (86, 1178, 265, 1222), "vortexscans.com", (0, 1162, 307, 1236)),
        (800, (78, 343, 269, 390), "utoon.net", (7, 324, 300, 399)),
        (1200, (802, 9089, 1054, 9134), "reset-scan.org", (762, 9082, 1061, 9140)),
        (720, (600, 211, 706, 233), "zinmanga.net", (596, 211, 710, 233)),
    ],
    ids=[
        "violet",
        "nightscans",
        "bibimanga",
        "rinkocomics",
        "drake",
        "valir",
        "vortex",
        "utoon",
        "reset_scan",
        "zinmanga",
    ],
)
def test_pill_mask_clears_the_whole_mark(tmp_path: Path, page_w: int, box: images.Box, text: str, mark: images.Box):
    """The mask of an address read on a real page holds its site's whole mark, logo and arrow tip, with clearance."""
    top = box[1] - 200
    seg = _make_seg(tmp_path, [("001.png", (page_w, 1200))])
    line = (box[0], 200, box[2], 200 + box[3] - box[1])
    res = ocr_stamps.find_stamps(seg.cv, seg.units[0], [(line, text)], _ctx())
    (m,) = res.matches
    x0, y0, x1, y1 = mark
    assert m.box[0] <= max(0, x0 - 4), "left"
    assert m.box[1] <= y0 - top - 4, "top"
    assert m.box[2] >= min(page_w, x1 + 4), "right"
    assert m.box[3] >= y1 - top + 4, "bottom"


def _shape_paint(
    tmp_path: Path, size: tuple[int, int], boxes: list[ocr.TextBox]
) -> tuple[ocr_stamps.StampMatch, np.ndarray]:
    """Return the 1 stamp found on an art page of `size`, and its mask over the whole page."""
    seg = _make_seg(tmp_path, [("001.png", size)])
    (m,) = ocr_stamps.find_stamps(seg.cv, seg.units[0], boxes, _ctx()).matches
    x0, y0, x1, y1 = m.box
    painted = np.zeros((size[1], size[0]), dtype=bool)
    painted[y0:y1, x0:x1] = images.mask_of(m.mask, m.box)
    return m, painted


_VIOLET_LINE = "READ THIS SERIES ONLY AT:"


@budget(load="fs")
@pytest.mark.parametrize(
    ("size", "boxes", "mark", "op_box"),
    [
        (
            (800, 900),
            [((145, 430, 322, 472), "luacomic.net")],
            [(73, 451), (111, 417), (140, 451), (111, 484), (361, 451)],
            (62, 406, 374, 497),
        ),
        (
            (720, 894),
            [((110, 426, 303, 465), "luascans.com")],
            [(63, 446), (86, 421), (106, 446), (86, 472), (331, 447)],
            (47, 409, 341, 483),
        ),
        (
            (800, 939),
            [((113, 464, 328, 494), "violetscans.org"), ((120, 451, 326, 468), _VIOLET_LINE)],
            [(1, 470), (50, 422), (100, 470), (50, 519), (386, 471)],
            (0, 410, 401, 530),
        ),
        (
            (800, 730),
            [((74, 437, 229, 470), "rinkocomics.com")],
            [(6, 452), (63, 412), (68, 430), (37, 485), (243, 454)],
            (0, 400, 253, 495),
        ),
        (
            (900, 1279),
            [((495, 553, 639, 584), "violetscans.org"), ((500, 544, 638, 569), _VIOLET_LINE)],
            [(426, 570), (458, 539), (490, 570), (458, 601), (672, 557)],
            (413, 509, 691, 617),
        ),
        (
            (800, 685),
            [((102, 462, 306, 499), "violetscans.com"), ((110, 447, 299, 479), _VIOLET_LINE)],
            [(2, 459), (47, 417), (92, 459), (47, 506), (351, 484)],
            (0, 406, 376, 538),
        ),
        (
            (300, 925),
            [((28, 387, 108, 412), "luacomic.net")],
            [],
            (0, 371, 136, 429),
        ),
        (
            (800, 900),
            [((622, 357, 787, 397), "rinkocomics.com")],
            [],
            (537, 317, 800, 425),
        ),
        (
            (800, 910),
            [((63, 452, 179, 466), "MADARASCANS.COM"), ((79, 443, 162, 457), "READ ONLY AT")],
            [(5, 454), (36, 423), (36, 484), (195, 450), (185, 473)],
            (0, 412, 205, 499),
        ),
        (
            (800, 920),
            [((148, 447, 391, 485), "DRAKESCANS.COM")],
            [(90, 452), (90, 495), (303, 427), (402, 427), (386, 495)],
            (76, 418, 412, 505),
        ),
        (
            (800, 920),
            [((196, 449, 358, 477), "NIGHTSCANS.ORG")],
            [(131, 469), (157, 432), (168, 495), (387, 463), (362, 484)],
            (120, 424, 410, 503),
        ),
        (
            (1133, 965),
            [((104, 468, 358, 510), "ARTLAPSA.COM")],
            [(14, 499), (59, 445), (59, 537), (355, 472), (355, 505)],
            (9, 439, 366, 545),
        ),
        (
            (760, 1080),
            [((83, 837, 280, 889), "sirenscans.com")],
            [(0, 863), (44, 823), (44, 909), (300, 863)],
            (0, 810, 310, 917),
        ),
        (
            (800, 900),
            [((589, 346, 758, 384), "hivetoon.com")],
            [(506, 365), (544, 329), (544, 400), (795, 365)],
            (495, 316, 800, 415),
        ),
        (
            (800, 900),
            [((300, 440, 510, 468), "SHOJOSCANS.COM"), ((300, 412, 510, 434), "YOU CAN READ THE CHAPTER ON:")],
            [(207, 440), (250, 397), (250, 484), (540, 444)],
            (198, 388, 553, 495),
        ),
        (
            (800, 900),
            [((300, 440, 509, 460), "EN-THUNDERSCANS.COM"), ((300, 414, 509, 434), "YOU CAN READ THE CHAPTER ON:")],
            [(208, 437), (249, 395), (249, 479), (542, 441)],
            (198, 386, 554, 489),
        ),
        (
            (720, 900),
            [((219, 400, 454, 453), "magustoon.com")],
            [(128, 425), (170, 384), (170, 466), (273, 383), (318, 474), (484, 425)],
            (112, 362, 499, 488),
        ),
        (
            (800, 900),
            [((78, 384, 294, 416), "scythescans.com")],
            [(4, 432), (24, 358), (305, 400)],
            (0, 346, 319, 446),
        ),
        (
            (800, 900),
            [((66, 439, 209, 467), "EZMANGA.ORG"), ((66, 423, 190, 443), "VISIT OUR WEBSITE:")],
            [(6, 444), (32, 415), (32, 472), (210, 453)],
            (0, 403, 221, 485),
        ),
        (
            (800, 900),
            [((56, 426, 194, 454), "nightsup.net")],
            [(4, 439), (27, 416), (27, 462), (224, 439)],
            (0, 401, 246, 480),
        ),
        (
            (800, 900),
            [((300, 440, 524, 482), "MAGUSMANGA.COM")],
            [(202, 461), (223, 420), (274, 420), (274, 502), (546, 461)],
            (188, 407, 562, 516),
        ),
        (
            (800, 900),
            [((200, 440, 424, 490), "DRAKECOMIC.ORG")],
            [(115, 463), (150, 429), (150, 498), (438, 463)],
            (101, 415, 454, 513),
        ),
    ],
    ids=[
        "lua",
        "luascans",
        "violet",
        "rinkocomics",
        "violet-org-tilted",
        "violet-com-tilted",
        "lua-small",
        "rinkocomics-tall",
        "madara",
        "drake",
        "nightscans",
        "artlapsa",
        "sirenscans",
        "hivetoon",
        "shojoscans",
        "thunder_opaque",
        "magustoon",
        "scythescans",
        "ezmanga",
        "nightsup",
        "magusmanga",
        "drakecomic",
    ],
)
def test_shape_mask_holds_the_mark_and_spares_the_corner_beside_its_logo(
    tmp_path: Path, size: tuple[int, int], boxes: list[ocr.TextBox], mark: list[tuple[int, int]], op_box: images.Box
):
    """The mask of a real stamp holds its logo's left, top, right and bottom and its arrow tip, 4 px clear.

    Its box follows from the site's level line height and clearance, 8 px at least.
    """
    m, painted = _shape_paint(tmp_path, size, boxes)
    assert m.box == op_box, "the outline, its clearance and its growth for a tall address"
    for x, y in mark:
        around = [(x, y), (max(0, x - 4), y), (x + 4, y), (x, y - 4), (x, y + 4)]
        assert all(painted[py, px] for px, py in around), f"the mark's point {(x, y)} is not 4 px inside the mask"
    ax0, _, ax1, _ = boxes[0][0]
    assert not painted[m.box[1], (ax0 + ax1) // 2], "art above the bar, beside the logo, is painted"


@budget(load="fs")
def test_shape_cut_by_the_page_side_has_its_box_cut_to_the_mask(tmp_path: Path):
    """A logo whose middle lies off the page leaves no unpainted rows in the op's box."""
    m, painted = _shape_paint(tmp_path, (800, 900), [((10, 430, 187, 472), "luacomic.net")])
    assert m.box == (0, 415, 239, 487)
    assert painted[m.box[1]].any(), "the box's first row"
    assert painted[m.box[3] - 1].any(), "the box's last row"


@budget(load="fs")
def test_shape_is_placed_by_the_site_name_and_holds_the_whole_address(tmp_path: Path):
    """After `https://www.` the logo's place is left of the site's name, and the letters before it are painted too."""
    m, painted = _shape_paint(tmp_path, (800, 1200), [((300, 200, 540, 226), "https://www.luascans.com")])
    assert painted[200:226, 300:540].all(), "the whole address"
    assert painted[192:234, 292:300].all(), "8 px beside the address"
    assert not painted[:, 291].any(), "no more than 8 px beside the address"
    logo_top = np.flatnonzero(painted[m.box[1]])
    assert abs(logo_top.mean() - 404) <= 1, "the logo's middle, 1.6 character widths left of the site's name at 420"


@budget(load="fs")
@pytest.mark.parametrize(
    ("profile", "text", "companion"),
    [
        ("lua", "luacomic.net", None),
        ("luascans", "luascans.com", None),
        ("violet", "violetscans.org", None),
        ("rinkocomics", "rinkocomics.com", None),
        ("asura", "asurascans.com", None),
        ("madara", "madarascans.com", None),
        ("drake", "drakescans.com", None),
        ("nightscans", "nightscans.org", None),
        ("artlapsa", "artlapsa.com", None),
        ("sirenscans", "sirenscans.com", None),
        ("hivetoon", "hivetoon.com", None),
        ("shojoscans", "shojoscans.com", "YOU CAN READ THE CHAPTER ON:"),
        ("thunder_opaque", "en-thunderscans.com", "YOU CAN READ THE CHAPTER ON:"),
        ("magustoon", "magustoon.com", None),
        ("scythescans", "scythescans.com", None),
        ("ezmanga", "ezmanga.org", "VISIT OUR WEBSITE:"),
        ("nightscans", "nightsup.net", None),
        ("magusmanga", "magusmanga.com", None),
        ("qi", "qiscans.org", None),
        ("kaiscans_arrow", "kaiscans.com", "READ AT:"),
        ("kaiscans", "kaiscans.com", None),
        ("akaicomic", "read on akaicomic.org", None),
        ("drakecomic", "drakecomic.org", None),
    ],
)
def test_shape_that_crosses_onto_a_neighbour_page_is_refused(
    tmp_path: Path, profile: str, text: str, companion: str | None
):
    """A logo reaching over a page seam refuses the unit, though its address does not; a free page edge cuts it."""
    seg = _make_seg(tmp_path, [("001.png", (800, 500)), ("002.png", (800, 500))])
    unit = seg.units[0]
    unit["rows"] = (0, 1000)
    refused = f"{profile} shape crosses page boundary"

    def boxes(y0: int, y1: int, *, comp_below: bool = False) -> list[ocr.TextBox]:
        out: list[ocr.TextBox] = [((300, y0, 500, y1), text)]
        if companion is not None:
            if comp_below:
                out.append(((300, y1 + 2, 500, y1 + 22), companion))
            else:
                cy1 = y0 - 2
                out.append(((300, cy1 - 20, 500, cy1), companion))
        return out

    below = ocr_stamps.find_stamps(seg.cv, unit, boxes(510, 540, comp_below=True), _ctx())
    assert (below.matches, below.refused) == ((), refused)
    above = ocr_stamps.find_stamps(seg.cv, unit, boxes(460, 490), _ctx())
    assert (above.matches, above.refused) == ((), refused)
    (free,) = ocr_stamps.find_stamps(seg.cv, unit, boxes(15, 45, comp_below=True), _ctx()).matches
    assert (free.page, free.box[1]) == (0, 0)


@budget(load="fs")
def test_likemanga_line_at_the_top_of_the_first_page_is_painted_from_row_0(tmp_path: Path):
    """Row 4 is the first painted row only below a page seam: with no page above, the mask starts at row 0."""
    seg = _make_seg(tmp_path, [("001.png", (800, 500)), ("002.png", (800, 500))])
    unit = seg.units[0]
    unit["rows"] = (0, 1000)
    res = ocr_stamps.find_stamps(seg.cv, unit, [((300, 3, 520, 33), "LIKEMANGA.IO")], _ctx())
    assert res.refused is None
    assert [(m.page, m.box) for m in res.matches] == [(0, (292, 0, 528, 41))]


@budget(load="fs")
@pytest.mark.parametrize(
    ("last_page_h", "box", "text", "reason"),
    [
        (500, (300, 485, 520, 515), "likemanga.io", "multiple pages"),
        (500, (300, 465, 520, 495), "likemanga.io", "page boundary"),
        (4, (300, 500, 520, 504), "likemanga.io", "page boundary"),
        (500, (300, 503, 520, 533), "mangayy.org", "page boundary"),
    ],
    ids=["across-the-seam", "clearance-over-the-bottom-edge", "page-of-4-rows", "another-site-below-the-seam"],
)
def test_line_at_a_seam_is_refused(tmp_path: Path, last_page_h: int, box: images.Box, text: str, reason: str):
    """A line stamp at a seam is refused unless it is a `likemanga` line with rows to paint below row 4."""
    seg = _make_seg(tmp_path, [("001.png", (800, 500)), ("002.png", (800, last_page_h))])
    unit = seg.units[0]
    unit["rows"] = (0, 500 + last_page_h)
    res = ocr_stamps.find_stamps(seg.cv, unit, [(box, text)], _ctx())
    assert res.matches == ()
    assert res.refused is not None
    assert reason in res.refused


@budget(load="fs")
def test_companion_at_a_seam_is_refused_for_a_profile_with_seam_rows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """`seam_rows` applies to the anchor only: a companion whose clearance crosses the seam refuses the unit."""
    profile = ocr_stamps.StampProfile(
        name="sample",
        anchor=re.compile(r"^sample\.io$", re.IGNORECASE),
        companions=(re.compile(r"^read\s+at$", re.IGNORECASE),),
        mode="lines",
        seam_rows=4,
    )
    monkeypatch.setattr(ocr_stamps, "PROFILES", (profile,))
    seg = _make_seg(tmp_path, [("001.png", (800, 500)), ("002.png", (800, 500))])
    unit = seg.units[0]
    unit["rows"] = (0, 1000)
    anchor: ocr.TextBox = ((300, 530, 520, 560), "sample.io")
    alone = ocr_stamps.find_stamps(seg.cv, unit, [anchor], _ctx())
    assert [m.box for m in alone.matches] == [(292, 22, 528, 68)]
    res = ocr_stamps.find_stamps(seg.cv, unit, [anchor, ((320, 503, 420, 523), "READ AT")], _ctx())
    assert res.matches == ()
    assert res.refused is not None
    assert "page boundary" in res.refused


@budget(load="fs")
def test_dedups_tile_overlap_and_skips_taken_or_existing_overlays(tmp_path: Path):
    """Tile-overlap duplicates collapse cleanly; boxes inside taken_ranges or existing overlays are ignored."""
    seg = _make_seg(tmp_path, [("001.png", (800, 1200))])
    dups: list[ocr.TextBox] = [
        ((400, 200, 580, 232), "asurascans.com"),
        ((402, 201, 582, 233), "ASURASCANS.COM"),
    ]
    res = ocr_stamps.find_stamps(seg.cv, seg.units[0], dups, _ctx())
    assert res.refused is None
    assert len(res.matches) == 1

    taken = ocr_stamps.find_stamps(seg.cv, seg.units[0], dups[:1], _ctx(taken_ranges=((190, 240),)))
    assert taken.matches == ()
    assert taken.refused is None

    covered = ocr_stamps.find_stamps(
        seg.cv, seg.units[0], dups[:1], _ctx(existing_overlays={0: [(390, 190, 590, 240)]})
    )
    assert covered.matches == ()
    assert covered.refused is None


@budget(load="fs")
def test_companion_v_gap_override_for_bibimanga(tmp_path: Path):
    """`bibimanga` accepts a companion at ~1.4*scale (below its 1.8 override) and skips one beyond 1.8*scale."""
    seg = _make_seg(tmp_path, [("001.png", (800, 1200))])
    anchor: ocr.TextBox = ((380, 260, 484, 276), "bibimanga.com")  # aw=104, cw=8.0, scale=16.0
    # v_gap = 260 - 238 = 22 = 1.375 * scale -> joins with bibimanga's 1.8 override.
    joined = ocr_stamps.find_stamps(seg.cv, seg.units[0], [anchor, ((380, 222, 484, 238), "BiBiManga")], _ctx())
    assert joined.refused is None
    assert len(joined.matches) == 1
    assert joined.matches[0].box[1] <= 156

    # v_gap = 260 - 126 = 134 >> 1.8 * scale (= 28.8) -> does not join into the stamp box.
    far = ocr_stamps.find_stamps(seg.cv, seg.units[0], [anchor, ((380, 110, 484, 126), "BiBiManga")], _ctx())
    assert far.refused is None
    assert len(far.matches) == 1
    assert far.matches[0].box[1] > 126


@budget(load="fs")
def test_rotated_pill_anchor_is_refused_before_opening_native_page(tmp_path: Path):
    """A vertically rotated pill anchor (`bw < bh`) is refused before opening the native page."""
    seg = _make_seg(tmp_path, [("001.png", (800, 1200))])
    Path(seg.cv.pages[0]["path"]).unlink()
    res = ocr_stamps.find_stamps(seg.cv, seg.units[0], [((100, 200, 132, 420), "asurascans.com")], _ctx())
    assert res.matches == ()
    assert res.refused == "asura anchor is rotated vertically"


@budget(load="fs")
def test_unprofiled_harimanga_is_ignored_and_refuses_co_stamped_units(tmp_path: Path):
    """`harimanga.com` matches no profile alone and blocks co-stamped `likemanga.io` units as residual junk."""
    seg = _make_seg(tmp_path, [("001.png", (800, 1200))])
    alone = ocr_stamps.find_stamps(seg.cv, seg.units[0], [((300, 100, 520, 132), "harimanga.com")], _ctx())
    assert alone.matches == ()
    assert alone.refused is None

    co = ocr_stamps.find_stamps(
        seg.cv,
        seg.units[0],
        [((300, 100, 520, 132), "harimanga.com"), ((300, 400, 520, 432), "likemanga.io")],
        _ctx(),
    )
    assert co.matches == ()
    assert co.refused is not None
    assert "residual" in co.refused


@budget(load="fs")
def test_residual_clean_checks_non_overlaid_boxes(tmp_path: Path):
    """`residual_clean` rejects junk keywords/domains and ignores overlaid or taken boxes."""
    seg = _make_seg(tmp_path, [("001.png", (800, 1200))])
    u = seg.units[0]
    assert ocr_stamps.residual_clean(seg.cv, u, [((100, 100, 260, 130), "Hello there!")], _ctx())
    assert not ocr_stamps.residual_clean(seg.cv, u, [((100, 100, 260, 130), "join our discord")], _ctx())
    assert not ocr_stamps.residual_clean(seg.cv, u, [((100, 100, 260, 130), "flamescans.org")], _ctx())
    assert ocr_stamps.residual_clean(
        seg.cv,
        u,
        [((100, 100, 260, 130), "join our discord")],
        _ctx(existing_overlays={0: [(90, 90, 270, 140)]}),
    )
    assert ocr_stamps.residual_clean(
        seg.cv,
        u,
        [((100, 100, 260, 130), "flamescans.org")],
        _ctx(taken_ranges=((90, 140),)),
    )


@budget(load="fs")
def test_promo_phrase_blocks_find_stamps_and_residual_clean_unless_suppressed(tmp_path: Path):
    """Unsuppressed promo phrases refuse `find_stamps` and `residual_clean`; suppressed ones pass."""
    seg = _make_seg(tmp_path, [("001.png", (800, 1200))])
    u = seg.units[0]
    for phrase in ("THANKS FOR READING THIS CHAPTER", "ON OUR WEBSITE"):
        assert not ocr_stamps.residual_clean(seg.cv, u, [((100, 100, 400, 130), phrase)], _ctx()), phrase
        res = ocr_stamps.find_stamps(
            seg.cv,
            u,
            [((300, 400, 520, 432), "likemanga.io"), ((100, 100, 400, 130), phrase)],
            _ctx(),
        )
        assert res.matches == ()
        assert res.refused == "residual junk promo phrase"

    sup_ctx = ocr_stamps.StampContext(
        words={**_WORDS, "suppress": ["official release"]},
        domains=junk_domains.PURE_JUNK_DOMAINS,
    )
    boxes: list[ocr.TextBox] = [
        ((300, 400, 520, 432), "likemanga.io"),
        ((100, 100, 400, 130), "official release THANKS FOR READING THIS CHAPTER"),
    ]
    assert ocr_stamps.residual_clean(seg.cv, u, boxes[1:], sup_ctx)
    assert ocr_stamps.find_stamps(seg.cv, u, boxes, sup_ctx).refused is None


@budget(load="fs")
def test_multibox_and_split_tld_promo_preserve_reading_order_over_area_sort(tmp_path: Path):
    """Area-descending dedup must preserve reading order so split-TLD and multi-box promos still refuse."""
    seg = _make_seg(tmp_path, [("001.png", (800, 1200))])
    u = seg.units[0]
    stamp: ocr.TextBox = ((300, 400, 520, 432), "likemanga.io")

    # Split-TLD promo where box 3 ("TO READ", area 5400) is larger than box 2 (".NET", area 2400).
    split_tld_boxes: list[ocr.TextBox] = [
        ((100, 100, 350, 136), "VISIT FOOMANGA"),
        ((100, 140, 180, 170), ".NET"),
        ((100, 174, 280, 204), "TO READ"),
    ]
    assert not ocr_stamps.residual_clean(seg.cv, u, split_tld_boxes, _ctx())
    res_split = ocr_stamps.find_stamps(seg.cv, u, [*split_tld_boxes, stamp], _ctx())
    assert res_split.matches == ()
    assert res_split.refused == "residual junk promo phrase"

    # Two-box promo where box 2 ("WEBSITE", area 8400) is larger than box 1 ("ON OUR", area 2250).
    two_box_promo: list[ocr.TextBox] = [
        ((100, 100, 190, 125), "ON OUR"),
        ((100, 130, 340, 165), "WEBSITE"),
    ]
    assert not ocr_stamps.residual_clean(seg.cv, u, two_box_promo, _ctx())
    res_two = ocr_stamps.find_stamps(seg.cv, u, [*two_box_promo, stamp], _ctx())
    assert res_two.matches == ()
    assert res_two.refused == "residual junk promo phrase"


@budget(load="fs")
@pytest.mark.parametrize(
    ("text", "lines", "box"),
    [
        ("violetscans.org", [((330, 372, 470, 384), "READ THIS SERIES ONLY ATI")], None),
        ("acloudmerge.com", [((300, 360, 560, 390), "COLAMANGA.com")], (292, 352, 568, 438)),
        (
            "acloudmerge.com",
            [((300, 360, 450, 390), "COLAMANGA"), ((470, 360, 560, 390), ".com")],
            (292, 352, 568, 438),
        ),
    ],
    ids=["violet-colon-read-as-letter", "acloudmerge-1-line", "acloudmerge-2-boxes"],
)
def test_own_second_line_is_painted_with_the_address(
    tmp_path: Path, text: str, lines: list[ocr.TextBox], box: images.Box | None
):
    """The line a site letters beside its address is part of the stamp, also as OCR misreads it."""
    seg = _make_seg(tmp_path, [("001.png", (800, 1200))])
    res = ocr_stamps.find_stamps(seg.cv, seg.units[0], [((300, 400, 480, 430), text), *lines], _ctx())
    assert res.refused is None
    assert len(res.matches) == 1
    assert box is None or res.matches[0].box == box


@budget(load="fs")
@pytest.mark.parametrize(
    ("text", "line"),
    [
        ("violetscans.org", ((330, 380, 470, 392), "READ ATTACK")),
        ("violetscans.org", ((330, 330, 470, 342), "READ AT!")),
        ("acloudmerge.com", ((300, 374, 360, 396), "COME")),
        ("acloudmerge.com", ((300, 338, 360, 360), "COM")),
    ],
    ids=["longer-line", "own-line-out-of-reach", "longer-word", "own-word-out-of-reach"],
)
def test_line_beside_an_address_is_never_painted_as_its_own(tmp_path: Path, text: str, line: ocr.TextBox):
    """A line that is not the stamp's own, or lies beyond its reach, is refused or stays outside the paint."""
    seg = _make_seg(tmp_path, [("001.png", (800, 1200))])
    res = ocr_stamps.find_stamps(seg.cv, seg.units[0], [((300, 400, 480, 430), text), line], _ctx())
    assert all(m.box[1] >= line[0][3] for m in res.matches)


@budget(load="fs")
def test_painted_stamp_read_over_a_seam_does_not_refuse_the_other_page(tmp_path: Path):
    """An address whose line touches a painted box is painted already, though OCR reads it 2 rows over the seam."""
    seg = _make_seg(tmp_path, [("001.png", (800, 500)), ("002.png", (800, 500))])
    unit = seg.units[0]
    unit["rows"] = (0, 1000)
    boxes: list[ocr.TextBox] = [((300, 498, 520, 533), "likemanga.io"), ((300, 200, 520, 230), "likemanga.io")]
    refused = ocr_stamps.find_stamps(seg.cv, unit, boxes, _ctx())
    assert refused.matches == ()
    res = ocr_stamps.find_stamps(seg.cv, unit, boxes, _ctx()._replace(existing_overlays={1: [(292, 0, 528, 41)]}))
    assert res.refused is None
    assert [(m.page, m.box) for m in res.matches] == [(0, (292, 192, 528, 238))]


_BANNER_1: ocr.TextBox = ((60, 200, 740, 250), "IF YOU ENJOYED THIS SERIES AND WANT A")
_BANNER_2: ocr.TextBox = ((130, 262, 670, 312), "FASTER RELEASE PLEASE READ ON")
_BANNER_URL: ocr.TextBox = ((250, 324, 550, 374), "MANHUAPLUS.COM")


@budget(load="fs")
def test_whole_banner_is_painted_past_the_usual_width_and_area(tmp_path: Path):
    """A banner read whole may be up to 90 % of the page's width and 18 % in area; a lone address may not."""
    seg = _make_seg(tmp_path, [("001.png", (800, 1200))])
    res = ocr_stamps.find_stamps(seg.cv, seg.units[0], [_BANNER_1, _BANNER_2, _BANNER_URL], _ctx())
    assert res.refused is None
    (m,) = res.matches
    assert m.box == (52, 192, 748, 382)
    area = images.mask_of(m.mask, m.box).sum() / 800**2
    assert ocr_stamps.MAX_STAMP_AREA_FRAC < area < ocr_stamps.BANNER_MAX_AREA_FRAC

    for text in ("MANHUAPLUS.COM", "likemanga.io"):
        lone = ocr_stamps.find_stamps(seg.cv, seg.units[0], [((160, 324, 640, 364), text)], _ctx())
        assert lone.matches == ()
        assert lone.refused is not None
        assert "width" in lone.refused


@budget(load="fs")
@pytest.mark.parametrize(
    ("lines", "reason"),
    [
        ([((60, 190, 740, 250), _BANNER_1[1]), ((60, 262, 740, 318), _BANNER_2[1])], "area"),
        ([((20, 200, 780, 250), _BANNER_1[1]), _BANNER_2], "width"),
    ],
    ids=["area", "width"],
)
def test_whole_banner_over_its_own_caps_is_refused(tmp_path: Path, lines: list[ocr.TextBox], reason: str):
    """The banner's wider caps still hold."""
    seg = _make_seg(tmp_path, [("001.png", (800, 1200))])
    res = ocr_stamps.find_stamps(seg.cv, seg.units[0], [*lines, _BANNER_URL], _ctx())
    assert res.matches == ()
    assert res.refused is not None
    assert reason in res.refused


@budget(load="fs")
@pytest.mark.parametrize(
    "lines",
    [
        [((60, 200, 90, 250), "IF"), ((100, 200, 740, 250), "YOU ENJOYED THIS SERIES AND WANT A"), _BANNER_2],
        [((60, 200, 710, 250), "IF YOU ENJOYED THIS SERIES AND WANT"), _BANNER_2],
        [_BANNER_1],
        [_BANNER_2, ((130, 264, 670, 314), "FASTER RELEASE, PLEASE READ ON")],
    ],
    ids=["line-1-split", "line-1-short", "line-2-missing", "line-2-read-twice"],
)
def test_banner_read_in_part_is_refused(tmp_path: Path, lines: list[ocr.TextBox]):
    """A banner line left unread would stay on the page with its unit counted as clean."""
    seg = _make_seg(tmp_path, [("001.png", (800, 1200))])
    res = ocr_stamps.find_stamps(seg.cv, seg.units[0], [*lines, _BANNER_URL], _ctx())
    assert res.matches == ()
    assert res.refused == "manhuaplus banner is read in part"


@budget(load="fs")
def test_banner_over_a_page_seam_is_refused(tmp_path: Path):
    """Line 1 on the page above is not painted with the address, so nothing is."""
    seg = _make_seg(tmp_path, [("001.png", (800, 256)), ("002.png", (800, 900))])
    unit = seg.units[0]
    unit["rows"] = (0, 1156)
    res = ocr_stamps.find_stamps(seg.cv, unit, [_BANNER_1, ((130, 272, 670, 312), _BANNER_2[1]), _BANNER_URL], _ctx())
    assert res.matches == ()
    assert res.refused == "manhuaplus banner is read in part"


@budget(load="fs")
def test_banner_lines_below_the_address_are_not_its_banner(tmp_path: Path):
    """The banner stands above its address; lines below it are left, and the junk word in line 2 refuses the unit."""
    words: ocr.WordLists = {**_WORDS, "keywords": [*_WORDS["keywords"], "read on"]}
    seg = _make_seg(tmp_path, [("001.png", (800, 1200))])
    below: list[ocr.TextBox] = [((60, 386, 740, 430), _BANNER_1[1]), ((130, 440, 670, 484), _BANNER_2[1])]
    res = ocr_stamps.find_stamps(seg.cv, seg.units[0], [_BANNER_URL, *below], _ctx()._replace(words=words))
    assert res.matches == ()
    assert res.refused == "residual junk keyword: read on"


@budget(load="fs")
def test_banner_line_beside_the_address_is_not_its_banner(tmp_path: Path):
    """A line whose middle is not above the address's box gets no wider caps."""
    seg = _make_seg(tmp_path, [("001.png", (800, 1200))])
    beside: list[ocr.TextBox] = [((10, 318, 120, 340), _BANNER_1[1]), ((125, 318, 235, 340), _BANNER_2[1])]
    url: ocr.TextBox = ((250, 324, 780, 374), "MANHUAPLUS.COM")
    res = ocr_stamps.find_stamps(seg.cv, seg.units[0], [url, *beside], _ctx())
    assert res.matches == ()
    assert res.refused is not None
    assert "width" in res.refused


_LUA_URL: ocr.TextBox = ((60, 200, 740, 250), "READ AT LUACOMIC.NET")
_LUA_SUPPORT: ocr.TextBox = ((160, 262, 640, 312), "TO SUPPORT US!")
_LUA_FASTEST: ocr.TextBox = ((100, 262, 700, 312), "FOR THE FASTEST RELEASES!")


@budget(load="fs")
@pytest.mark.parametrize(
    "url",
    [
        "READ AT LUACOMIC.NET",
        "READ ATLUACOMIC.ORG",
        "Read at: luacomic,com",
        "READ AT LUASCANS.COM",
        "Read at: luascans.net",
    ],
)
@pytest.mark.parametrize("companion", [_LUA_SUPPORT, _LUA_FASTEST], ids=["support", "fastest"])
def test_lua_text_is_painted_with_its_companion_past_the_usual_width(tmp_path: Path, url: str, companion: ocr.TextBox):
    """The address line and the line below it are painted together, each by its own box, up to 90 % of the width."""
    seg = _make_seg(tmp_path, [("001.png", (800, 1200))])
    res = ocr_stamps.find_stamps(seg.cv, seg.units[0], [(_LUA_URL[0], url), companion], _ctx())
    assert res.refused is None
    (m,) = res.matches
    assert (m.profile, m.box) == ("lua_text", (52, 192, 748, 320))
    mask = images.mask_of(m.mask, m.box)
    assert mask[:66].all()
    assert not mask[70:, : companion[0][0] - 52 - 8].any()
    assert ocr_stamps.MAX_STAMP_AREA_FRAC < mask.sum() / 800**2 < ocr_stamps.BANNER_MAX_AREA_FRAC


@budget(load="fs")
@pytest.mark.parametrize(
    ("lines", "reason"),
    [
        ([_LUA_URL], "lua_text companion line not read"),
        ([_LUA_URL, ((160, 262, 640, 312), "TO SUPPORT")], "lua_text companion line not read"),
        ([_LUA_URL, ((160, 500, 640, 550), "TO SUPPORT US!")], "lua_text companion line not read"),
        ([((20, 200, 780, 250), _LUA_URL[1]), _LUA_SUPPORT], "width"),
        ([((60, 190, 740, 260), _LUA_URL[1]), ((60, 270, 740, 340), _LUA_SUPPORT[1])], "area"),
    ],
    ids=["no-companion", "companion-short", "companion-far", "width", "area"],
)
def test_lua_text_is_refused_without_its_companion_and_over_its_caps(
    tmp_path: Path, lines: list[ocr.TextBox], reason: str
):
    """An unread second line would stay on the page, and the wider caps still hold."""
    seg = _make_seg(tmp_path, [("001.png", (800, 1200))])
    res = ocr_stamps.find_stamps(seg.cv, seg.units[0], lines, _ctx())
    assert res.matches == ()
    assert res.refused is not None
    assert reason in res.refused


@budget(load="fs")
def test_lua_text_companion_on_the_next_page_is_refused(tmp_path: Path):
    """The companion is painted only on the address's own page, so nothing is painted."""
    seg = _make_seg(tmp_path, [("001.png", (800, 262)), ("002.png", (800, 900))])
    unit = seg.units[0]
    unit["rows"] = (0, 1162)
    res = ocr_stamps.find_stamps(seg.cv, unit, [_LUA_URL, ((160, 272, 640, 312), _LUA_SUPPORT[1])], _ctx())
    assert res.matches == ()
    assert res.refused == "lua_text companion line not read"


@budget(load="fs")
def test_lua_text_mask_holds_the_letters_and_spares_the_art_between_them(tmp_path: Path):
    """Each dark letter is painted with its light rim; the rest of the line box keeps the page's art."""
    arr = np.full((1200, 800, 3), 220, dtype=np.uint8)
    for (x0, y0, x1, y1), _ in (_LUA_URL, _LUA_SUPPORT):
        for x in range(x0, x1, 80):
            arr[y0:y1, x : x + 20] = 20
    seg = _make_seg_arr(tmp_path, arr)
    unit = seg.units[0]
    unit["rows"] = (0, seg.cv.height)
    res = ocr_stamps.find_stamps(seg.cv, unit, [_LUA_URL, _LUA_SUPPORT], _ctx())
    assert res.refused is None
    (m,) = res.matches
    page_mask = np.zeros(arr.shape[:2], dtype=bool)
    page_mask[m.box[1] : m.box[3], m.box[0] : m.box[2]] = images.mask_of(m.mask, m.box)
    assert page_mask[arr[..., 0] == 20].all(), "every dark pixel of the lines is painted"
    assert page_mask[225, 60 + 80 + 20 + 9], "the rim beside a letter is painted, 0.3 character widths (10 px) wide"
    assert not page_mask[225, 60 + 80 + 50], "the art between 2 letters is kept"


@budget(load="fs")
@pytest.mark.parametrize("light", [_LUA_URL, _LUA_SUPPORT], ids=["address", "companion"])
def test_lua_text_with_a_line_of_light_letters_is_refused(tmp_path: Path, light: ocr.TextBox):
    """A line whose letters are not dark would be left on the page, so nothing is painted."""
    arr = np.full((1200, 800, 3), 220, dtype=np.uint8)
    for line in (_LUA_URL, _LUA_SUPPORT):
        x0, y0, x1, y1 = line[0]
        arr[y0:y1, x0:x1:4] = 180 if line is light else 20
    seg = _make_seg_arr(tmp_path, arr)
    unit = seg.units[0]
    unit["rows"] = (0, seg.cv.height)
    res = ocr_stamps.find_stamps(seg.cv, unit, [_LUA_URL, _LUA_SUPPORT], _ctx())
    assert res.matches == ()
    assert res.refused == "lua_text letters are not dark"


@budget(load="fs")
@pytest.mark.parametrize("dark", [(60, 260), (540, 740)], ids=["dark-start", "dark-end"])
def test_lua_text_with_light_letters_beside_a_dark_part_is_refused(tmp_path: Path, dark: tuple[int, int]):
    """Dark art or dark words under 1 end of a line do not pass the light letters of the rest."""
    arr = np.full((1200, 800, 3), 220, dtype=np.uint8)
    for (x0, y0, x1, y1), _ in (_LUA_URL, _LUA_SUPPORT):
        arr[y0:y1, x0:x1:4] = 180
    arr[200:250, dark[0] : dark[1]] = 20
    arr[262:312, 160:640:4] = 20
    seg = _make_seg_arr(tmp_path, arr)
    unit = seg.units[0]
    unit["rows"] = (0, seg.cv.height)
    res = ocr_stamps.find_stamps(seg.cv, unit, [_LUA_URL, _LUA_SUPPORT], _ctx())
    assert res.matches == ()
    assert res.refused == "lua_text letters are not dark"


def _boxes_overlap(a: images.Box, b: images.Box) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


@budget(load="fs")
def test_reset_scan_and_jtoonnet_costamp_paint_together(tmp_path: Path):
    """On a `RESET-SCAN.CO` page where OCR reads `UTOON.NET` as `JTOONNET`, both stamps paint together."""
    seg = _make_seg(tmp_path, [("001.png", (800, 1200))])
    boxes: list[ocr.TextBox] = [
        ((42, 400, 202, 430), "RESET-SCAN.CO"),
        ((657, 399, 780, 430), "JTOONNET"),
    ]
    res = ocr_stamps.find_stamps(seg.cv, seg.units[0], boxes, _ctx())
    assert res.refused is None
    assert [(m.profile, m.page) for m in res.matches] == [("reset_scan", 0), ("utoon", 0)]
    assert not _boxes_overlap(res.matches[0].box, res.matches[1].box)


@budget(load="fs")
def test_utoon_reset_scan_and_hivetoon_costamp_paint_together(tmp_path: Path):
    """Co-stamped `UTOON.NET`, whitespace `RESET SCAN.CO`, and `HIVETOON.COM` all paint together."""
    seg = _make_seg(tmp_path, [("001.png", (1000, 1200))])
    boxes: list[ocr.TextBox] = [
        ((120, 200, 300, 240), "UTOON.NET"),
        ((120, 500, 320, 536), "RESET SCAN.CO"),
        ((680, 500, 848, 538), "HIVETOON.COM"),
    ]
    res = ocr_stamps.find_stamps(seg.cv, seg.units[0], boxes, _ctx())
    assert res.refused is None
    assert [(m.profile, m.page) for m in res.matches] == [("utoon", 0), ("reset_scan", 0), ("hivetoon", 0)]
    m_boxes = [m.box for m in res.matches]
    for i in range(len(m_boxes)):
        for j in range(i + 1, len(m_boxes)):
            assert not _boxes_overlap(m_boxes[i], m_boxes[j])


@budget(load="fs")
@pytest.mark.parametrize(
    ("garbled", "matched", "expected"),
    [
        ("RESET-SCAN.COO", "UTOON.NET", "residual stamp site: reset-scan"),
        ("UTOONETA", "RESET-SCAN.CO", "residual stamp site: utoon"),
        ("RESET-SCANS.ORG", "UTOON.NET", "residual junk keyword: .org"),
        ("EZMANGA", "UTOON.NET", "residual stamp site: ezmanga"),
        ("MagusToon", "UTOON.NET", "residual stamp site: magustoon"),
        ("MAGUSMANGA", "UTOON.NET", "residual stamp site: magusmanga"),
        ("MANHUAFAST", "UTOON.NET", "residual stamp site: manhuafast"),
        ("ZINMANGA", "UTOON.NET", "residual stamp site: zinmanga"),
        ("NIGHTSUP", "UTOON.NET", "residual stamp site: nightsup"),
        ("SCYTHESCANSCOO", "UTOON.NET", "residual stamp site: scythescans"),
        ("BY SCYTHE TEAM", "SCYTHESCANS.COM", "residual stamp site: scythe team"),
        ("QIMANGACO", "UTOON.NET", "residual stamp site: qimanga"),
        ("QISCANSOR", "UTOON.NET", "residual stamp site: qiscans"),
        ("KAISCANSCO", "UTOON.NET", "residual stamp site: kaiscans"),
        ("AKAICOMICOR", "UTOON.NET", "residual stamp site: akaicomic"),
        ("DRAKECOMICOR", "UTOON.NET", "residual stamp site: drakecomic"),
        ("NIGHTSUPNE", "UTOON.NET", "residual stamp site: nightsup"),
    ],
    ids=[
        "reset-scan-coo",
        "utooneta",
        "reset-scans-plural",
        "ezmanga",
        "magustoon",
        "magusmanga",
        "manhuafast",
        "zinmanga",
        "nightsup",
        "scythescans-garbled-tld",
        "scythe-team",
        "qimanga",
        "qiscans",
        "kaiscans",
        "akaicomic",
        "drakecomic",
        "nightsup-garbled-tld",
    ],
)
def test_residual_stamp_site_refuses_garbled_costamp(tmp_path: Path, garbled: str, matched: str, expected: str):
    """A garbled co-stamp or plural `RESET-SCANS.ORG` banner left in residual text refuses the whole unit."""
    seg = _make_seg(tmp_path, [("001.png", (800, 1200))])
    boxes: list[ocr.TextBox] = [
        ((42, 400, 220, 430), garbled),
        ((600, 400, 760, 430), matched),
    ]
    res = ocr_stamps.find_stamps(seg.cv, seg.units[0], boxes, _ctx())
    assert res.matches == ()
    assert res.refused == expected


@budget(load="pure")
def test_reset_scans_plural_is_not_matched_as_pill_anchor():
    """Plural `RESET-SCANS.ORG` header banners do not match the compact `reset_scan` pill anchor."""
    assert not ocr_stamps.might_contain_stamp("RESET-SCANS.ORG")


_YCR = "YOU CAN READ THE CHAPTER ON:"


@budget(load="pure")
@pytest.mark.parametrize(
    ("text", "expect"),
    [
        ("READ THIS SERIES ON:\nEN-THUNDERSCANS.COM", False),
        ("EN-THUNDERSCANS.COM", False),
        ("YOU CAN READ THE CHAPTER ON:\nEN-THUNDERSCANS.COM", True),
        ("EN-THUNDERSCANS.COM\nYOU CAN READ THECHAPTER ONI", True),
        ("SHOJOSCANS.COM", True),
    ],
    ids=["translucent", "bare-thunder", "opaque-thunder", "thunder-ocr-variant", "shojo-address"],
)
def test_might_contain_stamp_requires_companion_for_thunder_opaque(text: str, *, expect: bool):
    """`thunder_opaque` matches only when a companion line is present; `shojoscans` matches on its address alone."""
    assert ocr_stamps.might_contain_stamp(text) is expect


@budget(load="fs")
def test_shojoscans_without_companion_is_refused(tmp_path: Path):
    """A bare `shojoscans.com` line is refused so differently shaped cards are never painted as the pill."""
    seg = _make_seg(tmp_path, [("001.png", (800, 1200))])
    res = ocr_stamps.find_stamps(seg.cv, seg.units[0], [((300, 200, 520, 230), "SHOJOSCANS.COM")], _ctx())
    assert (res.matches, res.refused) == ((), "shojoscans companion line not read")


@budget(load="fs")
@pytest.mark.parametrize(
    "boxes",
    [
        [((300, 200, 560, 226), "EN-THUNDERSCANS.COM")],
        [((300, 174, 560, 196), "READ THIS SERIES ON:"), ((300, 200, 560, 226), "EN-THUNDERSCANS.COM")],
    ],
    ids=["bare", "translucent-phrase"],
)
def test_thunder_opaque_ignores_unpaired_and_translucent_addresses(tmp_path: Path, boxes: list[ocr.TextBox]):
    """Unpaired or translucent `en-thunderscans.com` lines produce no matches, no refusal, and no `lines`."""
    seg = _make_seg(tmp_path, [("001.png", (800, 1200))])
    assert ocr_stamps.find_stamps(seg.cv, seg.units[0], boxes, _ctx()) == ocr_stamps.StampResult((), None, ())


@budget(load="fs")
@pytest.mark.parametrize(
    ("extra", "taken_ranges", "existing_overlays"),
    [
        ([], (), None),
        ([((300, 120, 560, 142), _YCR)], (), None),
        ([((300, 300, 560, 322), _YCR)], (), None),
        ([((300, 460, 560, 482), _YCR)], ((450, 485),), None),
        ([((300, 460, 560, 482), _YCR)], (), {0: [(290, 455, 570, 485)]}),
    ],
    ids=["alone", "other-page", "too-far", "taken-companion", "overlaid-companion"],
)
def test_thunder_opaque_translucent_across_seam_is_not_flagged_as_split(
    tmp_path: Path,
    extra: list[ocr.TextBox],
    taken_ranges: tuple[tuple[int, int], ...],
    existing_overlays: dict[int, list[images.Box]] | None,
):
    """A translucent `en-thunderscans.com` spanning a seam stays ignored even with an unusable companion elsewhere."""
    seg = _make_seg(tmp_path, [("001.png", (800, 500)), ("002.png", (800, 500))])
    unit = seg.units[0]
    unit["rows"] = (0, 1000)
    boxes: list[ocr.TextBox] = [((300, 488, 560, 514), "EN-THUNDERSCANS.COM"), *extra]
    ctx = _ctx(taken_ranges=taken_ranges, existing_overlays=existing_overlays)
    assert ocr_stamps.find_stamps(seg.cv, unit, boxes, ctx) == ocr_stamps.StampResult((), None, ())


@budget(load="fs")
@pytest.mark.parametrize("translucent_rows", [(680, 706), (488, 514)], ids=["single-page", "across-seam"])
def test_thunder_opaque_mixed_unit_refuses_on_residual_and_lists_only_opaque_rows(
    tmp_path: Path, translucent_rows: tuple[int, int]
):
    """A unit holding both an opaque pill and a translucent address refuses cleanly and omits the translucent rows."""
    seg = _make_seg(tmp_path, [("001.png", (800, 500)), ("002.png", (800, 500))])
    unit = seg.units[0]
    unit["rows"] = (0, 1000)
    boxes: list[ocr.TextBox] = [
        ((300, 174, 560, 196), _YCR),
        ((300, 200, 560, 226), "EN-THUNDERSCANS.COM"),
        ((300, translucent_rows[0], 560, translucent_rows[1]), "EN-THUNDERSCANS.COM"),
    ]
    res = ocr_stamps.find_stamps(seg.cv, unit, boxes, _ctx())
    assert res.matches == ()
    assert res.refused is not None
    assert res.refused.startswith("residual junk keyword:")
    assert res.lines == ((200, 226),)


@budget(load="pure")
@pytest.mark.parametrize(
    ("text", "expect"),
    [
        ("MANHUAFAST.NET", False),
        ("visit and read at\nMANHUAFAST.NET\nfor the fastest releases", False),
        ("READ FIRST AT\nMANHUAFAST.NET", True),
        ("EZMANGA.ORG", False),
        ("VISIT OUR WEBSITE:\nEZMANGA.ORG", True),
        ("VISITOUR WEBSITE\nEZMANGA.ORG", True),
        ("READ AT: MAGUSTOON.COM", False),
        ("WWW.MAGUSMANGA.COM", False),
        ("ON SCYTHESCANS.COM", False),
    ],
    ids=[
        "manhuafast-bare",
        "manhuafast-visit-banner",
        "manhuafast-paired",
        "ezmanga-bare",
        "ezmanga-paired",
        "ezmanga-visitour",
        "magustoon-chibi-inline",
        "magusmanga-card",
        "scythescans-on-inline",
    ],
)
def test_batch_c_might_contain_stamp_excludes_non_pill_variants(text: str, *, expect: bool):
    """`manhuafast`/`ezmanga` require their companion, and excluded credit/card lines never trigger."""
    assert ocr_stamps.might_contain_stamp(text) is expect


@budget(load="fs")
@pytest.mark.parametrize(
    "boxes",
    [
        [((14, 490, 306, 539), "MANHUAFAST.NET")],
        [
            ((50, 450, 270, 494), "visit and read at"),
            ((14, 490, 306, 539), "MANHUAFAST.NET"),
            ((14, 542, 306, 580), "for the fastest releases"),
        ],
        [((66, 439, 209, 467), "EZMANGA.ORG")],
    ],
    ids=["manhuafast-bare", "manhuafast-visit-banner", "ezmanga-bare-footer"],
)
def test_batch_c_companion_identifies_ignores_unpaired_marks(tmp_path: Path, boxes: list[ocr.TextBox]):
    """Unpaired `manhuafast` and `ezmanga` marks yield no matches, no refusal, and no `lines`."""
    seg = _make_seg(tmp_path, [("001.png", (800, 1200))])
    assert ocr_stamps.find_stamps(seg.cv, seg.units[0], boxes, _ctx()) == ocr_stamps.StampResult((), None, ())


@budget(load="fs")
def test_batch_c_unpaired_ezmanga_costamp_is_refused_on_other_profile(tmp_path: Path):
    """An unpaired `EZMANGA.ORG` on another profile's unit still refuses via `_check_residual`."""
    seg = _make_seg(tmp_path, [("001.png", (800, 1200))])
    boxes: list[ocr.TextBox] = [
        ((300, 100, 520, 132), "LIKEMANGA.IO"),
        ((66, 439, 209, 467), "EZMANGA.ORG"),
    ]
    res = ocr_stamps.find_stamps(seg.cv, seg.units[0], boxes, _ctx())
    assert res.matches == ()
    assert res.refused is not None
    assert res.refused.startswith("residual junk keyword:")


@budget(load="fs")
def test_scythescans_dual_sword_credit_frame_is_refused(tmp_path: Path):
    """A `SCYTHESCANS.COM` corner pill on a `BY SCYTHE TEAM` credit frame refuses the whole unit."""
    seg = _make_seg(tmp_path, [("001.png", (800, 771))])
    boxes: list[ocr.TextBox] = [
        ((240, 290, 560, 340), "THIS CHAPTER IS"),
        ((230, 345, 570, 395), "BROUGHT TO YOU"),
        ((250, 400, 550, 450), "BY SCYTHE TEAM"),
        ((622, 690, 780, 718), "SCYTHESCANS.COM"),
    ]
    res = ocr_stamps.find_stamps(seg.cv, seg.units[0], boxes, _ctx())
    assert res.matches == ()
    assert res.refused == "residual stamp site: scythe team"


@budget(load="fs")
def test_zinmanga_pad_scales_above_min_pad_floor(tmp_path: Path):
    """At `cw = 20`, `zinmanga` pads `18 px` horizontally (`0.9 * cw`) and `10 px` vertically (`0.5 * cw`)."""
    seg = _make_seg(tmp_path, [("001.png", (800, 900))])
    res = ocr_stamps.find_stamps(seg.cv, seg.units[0], [((300, 200, 540, 232), "zinmanga.net")], _ctx())
    assert res.refused is None
    assert [(m.profile, m.box) for m in res.matches] == [("zinmanga", (282, 190, 558, 242))]


@budget(load="fs")
def test_thunder_opaque_painted_pill_over_seam_is_skipped_while_other_pill_paints(tmp_path: Path):
    """An already-painted opaque pill read 2 rows over a seam is skipped so another opaque pill in the unit paints."""
    seg = _make_seg(tmp_path, [("001.png", (800, 500)), ("002.png", (800, 500))])
    unit = seg.units[0]
    unit["rows"] = (0, 1000)
    boxes: list[ocr.TextBox] = [
        ((300, 498, 560, 524), "EN-THUNDERSCANS.COM"),
        ((300, 526, 560, 548), _YCR),
        ((300, 174, 560, 196), _YCR),
        ((300, 200, 560, 226), "EN-THUNDERSCANS.COM"),
    ]
    ctx = _ctx(existing_overlays={1: [(200, 0, 620, 60)]})
    res = ocr_stamps.find_stamps(seg.cv, unit, boxes, ctx)
    assert res.refused is None
    assert [(m.profile, m.page) for m in res.matches] == [("thunder_opaque", 0)]


@budget(load="fs")
def test_thunder_opaque_split_anchor_with_same_page_companion_is_refused(tmp_path: Path):
    """An opaque pill whose address spans a seam with its bare companion on 1 page refuses as split."""
    seg = _make_seg(tmp_path, [("001.png", (800, 500)), ("002.png", (800, 500))])
    unit = seg.units[0]
    unit["rows"] = (0, 1000)
    boxes: list[ocr.TextBox] = [
        ((300, 460, 560, 482), _YCR),
        ((300, 488, 560, 514), "EN-THUNDERSCANS.COM"),
    ]
    res = ocr_stamps.find_stamps(seg.cv, unit, boxes, _ctx())
    assert res == ocr_stamps.StampResult((), "stamp anchor spans multiple pages", ((488, 514),))


@budget(load="fs")
@pytest.mark.parametrize(
    ("profile", "address", "phrase", "phrase_y"),
    [
        ("thunder_opaque", "EN-THUNDERSCANS.COM", _YCR, (232, 254)),
        ("shojoscans", "SHOJOSCANS.COM", _YCR, (232, 254)),
        ("thunder_opaque", "EN-THUNDERSCANS.COM", "YOU CAN READ THECHAPTER ONI", (174, 196)),
    ],
    ids=["thunder-phrase-below", "shojo-phrase-below", "thunder-merged-oni"],
)
def test_companion_phrase_position_and_ocr_variants(
    tmp_path: Path, profile: str, address: str, phrase: str, phrase_y: tuple[int, int]
):
    """Both new profiles accept the companion below the address and with OCR-merged trailing `I`."""
    seg = _make_seg(tmp_path, [("001.png", (800, 1200))])
    boxes: list[ocr.TextBox] = [
        ((300, 200, 560, 226), address),
        ((300, phrase_y[0], 560, phrase_y[1]), phrase),
    ]
    res = ocr_stamps.find_stamps(seg.cv, seg.units[0], boxes, _ctx())
    assert res.refused is None
    assert [m.profile for m in res.matches] == [profile]


@budget(load="fs")
def test_thunder_opaque_companion_on_neighbouring_page_is_ignored(tmp_path: Path):
    """When the companion lies on the next page, an opaque Thunder address on the previous page is ignored."""
    seg = _make_seg(tmp_path, [("001.png", (800, 500)), ("002.png", (800, 500))])
    unit = seg.units[0]
    unit["rows"] = (0, 1000)
    boxes: list[ocr.TextBox] = [
        ((300, 460, 560, 486), "EN-THUNDERSCANS.COM"),
        ((300, 504, 560, 526), _YCR),
    ]
    assert ocr_stamps.find_stamps(seg.cv, unit, boxes, _ctx()) == ocr_stamps.StampResult((), None, ())


@budget(load="fs")
def test_thunder_opaque_partially_overlaid_translucent_sliver_stays_in_residual(tmp_path: Path):
    """A seam-spanning translucent address with 1 page overlaid and no companion stays in residual and refuses."""
    seg = _make_seg(tmp_path, [("001.png", (800, 500)), ("002.png", (800, 500))])
    unit = seg.units[0]
    unit["rows"] = (0, 1000)
    boxes: list[ocr.TextBox] = [
        ((300, 174, 560, 196), _YCR),
        ((300, 200, 560, 226), "EN-THUNDERSCANS.COM"),
        ((300, 490, 560, 514), "EN-THUNDERSCANS.COM"),
    ]
    ctx = _ctx(existing_overlays={1: [(290, 0, 570, 20)]})
    res = ocr_stamps.find_stamps(seg.cv, unit, boxes, ctx)
    assert res.matches == ()
    assert res.refused is not None
    assert res.refused.startswith("residual junk keyword:")


@budget(load="pure")
def test_stamp_profile_rejects_both_require_companion_and_companion_identifies():
    """Setting both `require_companion` and `companion_identifies` raises `ValueError` at construction."""
    with pytest.raises(ValueError, match="mutually exclusive"):
        ocr_stamps.StampProfile(
            name="bad",
            anchor=re.compile(r"^bad\.com$"),
            companions=(re.compile(r"^read$"),),
            mode="pill",
            require_companion=True,
            companion_identifies=True,
        )


@budget(load="fs")
@pytest.mark.parametrize(
    ("size", "boxes", "mark", "op_box"),
    [
        (
            (800, 900),
            [((200, 440, 365, 482), "QISCANS.ORG")],
            [(130, 440), (130, 482), (385, 440), (385, 482)],
            (116, 426, 399, 497),
        ),
        (
            (800, 900),
            [((200, 440, 365, 482), "QISCANS.ORG"), ((200, 412, 365, 436), "Discovermore chapters onI")],
            [(130, 440), (130, 482), (200, 412), (365, 436), (385, 440), (385, 482)],
            (116, 404, 399, 497),
        ),
        (
            (800, 900),
            [((200, 440, 500, 486), "KAISCANS.COM")],
            [(114, 427), (114, 494), (512, 427), (512, 494)],
            (96, 408, 533, 511),
        ),
        (
            (800, 900),
            [((200, 440, 500, 492), "KAISCANS.COM"), ((215, 392, 340, 422), "READ AT:")],
            [(184, 466), (344, 411), (553, 466)],
            (166, 376, 573, 514),
        ),
        (
            (800, 900),
            [((300, 440, 468, 482), "READ ON AKAICOMIC.ORG")],
            [(258, 461), (292, 446), (484, 446), (508, 461)],
            (244, 432, 523, 490),
        ),
    ],
    ids=["qi", "qi-companion", "kaiscans", "kaiscans_arrow", "akaicomic"],
)
def test_flat_shape_mask_holds_the_mark(
    tmp_path: Path, size: tuple[int, int], boxes: list[ocr.TextBox], mark: list[tuple[int, int]], op_box: images.Box
):
    """Flat-topped shapes cover every mark landmark with 4 px clearance and match their tight box bounds."""
    m, painted = _shape_paint(tmp_path, size, boxes)
    assert m.box == op_box
    for x, y in mark:
        around = [(x, y), (max(0, x - 4), y), (x + 4, y), (x, y - 4), (x, y + 4)]
        assert all(painted[py, px] for px, py in around), f"the mark's point {(x, y)} is not 4 px inside the mask"


@budget(load="fs")
@pytest.mark.parametrize(
    ("text", "width", "expect_right"),
    [
        ("NIGHTSUP.NET", 144, 397),
        ("NIGHTSCANSORG", 156, 409),
        ("NIGHTSCANS.ORG", 168, 421),
        ("NIGHT-SCANS.ORG", 180, 433),
    ],
    ids=["12ch-nightsup", "13ch-lost-dot", "14ch-baseline", "15ch-hyphen"],
)
def test_nightscans_right_edge_scales_with_address_length(tmp_path: Path, text: str, width: int, expect_right: int):
    """At equal `cw = 12`, `nightscans` (`chars=14`) shifts its right edge by `(len - 14) * cw`."""
    m, _ = _shape_paint(tmp_path, (800, 900), [((200, 440, 200 + width, 468), text)])
    assert m.profile == "nightscans"
    assert m.box == (121, 414, expect_right, 495)


@budget(load="fs")
def test_kaiscans_arrow_falls_back_to_kaiscans_when_unpaired_or_overlaid(tmp_path: Path):
    """Without a bare same-page `READ AT:`, `kaiscans_arrow` falls through to `kaiscans`."""
    seg = _make_seg(tmp_path, [("001.png", (800, 1200))])
    arrow_boxes: list[ocr.TextBox] = [
        ((200, 440, 500, 492), "KAISCANS.COM"),
        ((215, 392, 340, 422), "READ AT:"),
    ]
    arrow_res = ocr_stamps.find_stamps(seg.cv, seg.units[0], arrow_boxes, _ctx())
    assert arrow_res.refused is None
    assert [m.profile for m in arrow_res.matches] == ["kaiscans_arrow"]

    colon_i_res = ocr_stamps.find_stamps(seg.cv, seg.units[0], [arrow_boxes[0], (arrow_boxes[1][0], "READATI")], _ctx())
    assert colon_i_res.refused is None
    assert [m.profile for m in colon_i_res.matches] == ["kaiscans_arrow"]

    bare_res = ocr_stamps.find_stamps(seg.cv, seg.units[0], [arrow_boxes[0]], _ctx())
    assert bare_res.refused is None
    assert [m.profile for m in bare_res.matches] == ["kaiscans"]

    distant_boxes: list[ocr.TextBox] = [
        ((200, 440, 500, 492), "KAISCANS.COM"),
        ((215, 80, 340, 110), "READ AT:"),
    ]
    distant_res = ocr_stamps.find_stamps(seg.cv, seg.units[0], distant_boxes, _ctx())
    assert distant_res.refused is None
    assert [m.profile for m in distant_res.matches] == ["kaiscans"]
    assert distant_res.matches[0].box[1] > 110

    distant_junk_res = ocr_stamps.find_stamps(
        seg.cv, seg.units[0], [*distant_boxes, ((215, 116, 340, 146), "DISCORD")], _ctx()
    )
    assert distant_junk_res.matches == ()
    assert distant_junk_res.refused == "residual junk keyword: read at"
    assert distant_junk_res.lines == ((440, 492),)

    overlaid_ctx = _ctx(existing_overlays={0: [(210, 388, 345, 426)]})
    overlaid_res = ocr_stamps.find_stamps(seg.cv, seg.units[0], arrow_boxes, overlaid_ctx)
    assert overlaid_res.refused is None
    assert [m.profile for m in overlaid_res.matches] == ["kaiscans"]


@budget(load="fs")
def test_kaiscans_painted_over_seam_is_skipped_while_bare_pill_paints(tmp_path: Path):
    """An already-painted `KAISCANS.COM` over a seam is skipped whole while another bare pill still paints."""
    seg = _make_seg(tmp_path, [("001.png", (800, 500)), ("002.png", (800, 500))])
    unit = seg.units[0]
    unit["rows"] = (0, 1000)
    boxes: list[ocr.TextBox] = [
        ((200, 498, 500, 536), "KAISCANS.COM"),
        ((215, 540, 340, 568), "READ AT:"),
        ((200, 180, 440, 220), "KAISCANS.COM"),
    ]
    ctx = _ctx(existing_overlays={1: [(180, 0, 540, 80)]})
    res = ocr_stamps.find_stamps(seg.cv, unit, boxes, ctx)
    assert res.refused is None
    assert [(m.profile, m.page) for m in res.matches] == [("kaiscans", 0)]


@budget(load="fs")
def test_kaiscans_bare_project_unit_boxes_fallthrough_at_seam(tmp_path: Path):
    """Bare `KAISCANS.COM` falls through `kaiscans_arrow` in `_project_unit_boxes` for seam split and skip."""
    seg = _make_seg(tmp_path, [("001.png", (800, 500)), ("002.png", (800, 500))])
    unit = seg.units[0]
    unit["rows"] = (0, 1000)
    seam_box: list[ocr.TextBox] = [((200, 486, 440, 526), "KAISCANS.COM")]

    split_res = ocr_stamps.find_stamps(seg.cv, unit, seam_box, _ctx())
    assert split_res == ocr_stamps.StampResult((), "stamp anchor spans multiple pages", ((486, 526),))

    overlaid_ctx = _ctx(existing_overlays={1: [(180, 0, 460, 60)]})
    skipped_res = ocr_stamps.find_stamps(seg.cv, unit, seam_box, overlaid_ctx)
    assert skipped_res == ocr_stamps.StampResult((), None, ())


@budget(load="fs")
def test_kaiscans_mixed_unit_paints_arrow_and_bare_with_distinct_profiles(tmp_path: Path):
    """A page holding both a `READ AT:` arrow plate and a bare pill paints each with its own profile."""
    seg = _make_seg(tmp_path, [("001.png", (800, 1200))])
    boxes: list[ocr.TextBox] = [
        ((200, 210, 500, 262), "KAISCANS.COM"),
        ((215, 162, 340, 192), "READ AT:"),
        ((200, 800, 500, 846), "KAISCANS.COM"),
    ]
    res = ocr_stamps.find_stamps(seg.cv, seg.units[0], boxes, _ctx())
    assert res.refused is None
    assert [m.profile for m in res.matches] == ["kaiscans_arrow", "kaiscans"]
