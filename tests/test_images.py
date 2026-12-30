"""Page images (images; SPEC "Conversion").

The formats present in the library (JPEG, PNG, lossy/lossless WebP, AVIF, GIF), header-only dimensions, open_image's
decode rules, real alpha (open_flat), to_gray, save_png and the page classes (gray-mark included).
"""

import io
import struct
import subprocess
import sys
import zipfile
import zlib
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image, ImageCms

from manga_pipeline import config, images

from tests import pages as fx
from tests.builders import present
from tests.timing import budget

WINDOWS_CMYK = Path(r"C:\Windows\System32\spool\drivers\color\RSWOP.icm")
# page_class's limits: colour_block_spread 22, tint_p99_spread 6, mark caps 1% / 35% / 8% / 5000 px2
LIMITS = {
    "colour_block_spread": 22,
    "tint_p99_spread": 6,
    "mark_max_frac": 0.01,
    "mark_max_w": 0.35,
    "mark_max_h": 0.08,
    "mark_min_area": 5000,
}
BADGE = (900, 1650, 260, 40)  # Reset Scans badge (x, y, w, h) on Akuyaku Kizoku's 1200 x 1723 pages
W, H = 120, 400  # alpha pages


def riff(*chunks):
    """Return a RIFF/WEBP stream of (fourcc, payload) chunks, each padded to an even size as the container requires."""
    body = b"".join(c + len(p).to_bytes(4, "little") + p + b"\0" * (len(p) & 1) for c, p in chunks)
    return b"RIFF" + (len(body) + 4).to_bytes(4, "little") + b"WEBP" + body


def badge_page(*badges, fill=(0, 200, 220)):
    """Return a 1200 x 1723 gray manga page with solid colour boxes (x, y, w, h).

    The page: Akuyaku Kizoku to shite Hitsuyou na Sore.
    """
    a = np.asarray(fx.manga_page(fx.PILOT)).copy()
    for x, y, w, h in badges:
        a[y : y + h, x : x + w] = fill
    return a


def page_class(rgb, limits=LIMITS):
    """images.page_class with LIMITS' thresholds."""
    return images.page_class(rgb, limits["colour_block_spread"], limits["tint_p99_spread"], limits)


# detect


@budget(load="fs")
@pytest.mark.parametrize(
    ("make", "want"),
    [
        (fx.jpeg, images.JPEG),
        (fx.png, images.PNG),
        (fx.webp, images.WEBP_LOSSY),
        (lambda p: fx.webp(p, lossless=True), images.WEBP_LOSSLESS),
        (lambda p: fx.encode(p, "AVIF", quality=60), images.AVIF),
        (lambda p: fx.encode(p.convert("P"), "GIF"), images.GIF),
        (lambda p: fx.encode(p, "BMP"), images.BMP),
    ],
    ids=["jpeg", "png", "webp-lossy", "webp-lossless", "avif", "gif", "bmp"],
)
def test_library_formats(make, want):
    assert images.detect(make(fx.webtoon_page((200, 300)))) == want, "each format is told apart by its own bytes"


@budget(load="pure")
@pytest.mark.parametrize(
    "head",
    [b"\xff\x0a\xff\x07", b"\x00\x00\x00\x0cJXL \x0d\x0a\x87\x0a\x00\x00\x00\x14ftypjxl "],
    ids=["codestream", "container"],
)
def test_jxl_signatures(head):
    assert images.detect(head) == images.JXL, "both JPEG XL signatures (codestream, ISO-BMFF container) are JXL"


@budget(load="pure")
@pytest.mark.parametrize(
    "head",
    [
        b"\x00\x00\x00\x1cftypmif1\x00\x00\x00\x00mif1avifmiaf",
        b"\x00\x00\x00\x1cftypavis\x00\x00\x00\x00msf1miafMA1B",
    ],
    ids=["avif-compatible-brand", "avis-major-brand"],
)
def test_avif_brand_anywhere_in_ftyp(head):
    assert images.detect(head) == images.AVIF, "avif or avis as major or compatible brand is AVIF"


@budget(load="pure")
def test_heif_without_an_avif_brand_is_unknown():
    assert images.detect(b"\x00\x00\x00\x18ftypheic\x00\x00\x00\x00mif1heic") == images.UNKNOWN, (
        "a HEIF ftyp box carrying neither avif nor avis (a HEIC photo) is not AVIF"
    )


@budget(load="fs")
def test_animated_webp():
    """6 chapters on the share carry one animated WebP page."""
    frames = [fx.webtoon_page((200, 300), seed=s) for s in (1, 2)]
    data = fx.encode(frames[0], "WEBP", save_all=True, append_images=frames[1:], duration=200, loop=0)
    assert images.detect(data) == images.WEBP_ANIMATED, "an ANIM chunk makes the page animated"


@pytest.fixture
def extended():
    """VP8X WebP pages (29 sample chapters): (lossy, lossless)."""
    page = fx.webtoon_page((200, 300))
    return fx.webp(page, extended=True), fx.webp(page, lossless=True, extended=True)


@budget(load="fs")
def test_extended_webp_fixtures_are_vp8x(extended):
    assert (extended[0][12:16], extended[1][12:16]) == (b"VP8X", b"VP8X"), (
        "precondition: both fixtures start with the VP8X chunk"
    )


@budget(load="fs")
def test_extended_webp_reports_inner_codec(extended):
    assert (images.detect(extended[0]), images.detect(extended[1])) == (images.WEBP_LOSSY, images.WEBP_LOSSLESS), (
        "detect walks past VP8X to the real codec chunk"
    )


@budget(load="fs")
def test_extended_webp_needs_the_whole_file(extended):
    assert images.detect(extended[0][:64]) != images.WEBP_LOSSY, "the lossy kind sits past the first 64 bytes"


@budget(load="pure")
@pytest.mark.parametrize(
    ("data", "want"),
    [
        (riff((b"VP8X", bytes(10)), (b"ICCP", bytes(3)), (b"VP8L", bytes(5))), images.WEBP_LOSSLESS),
        (riff((b"VP8X", bytes(10)), (b"ANIM", bytes(6))), images.WEBP_ANIMATED),
        (riff((b"VP8X", bytes(10)))[:30] + b"VP8L" + bytes(4), images.WEBP_LOSSLESS),
        (riff((b"VP8X", bytes(10))), images.UNKNOWN),
    ],
    ids=["odd-chunk-padded", "anim", "kind-header-at-the-end", "no-kind-chunk"],
)
def test_webp_chunk_walk(data, want):
    assert images.detect(data) == want, (
        "chunks are stepped over by size plus the pad byte; a header ending at the data's end is read; "
        "no codec chunk after VP8X is UNKNOWN"
    )


@budget(load="pure")
@pytest.mark.parametrize("data", [fx.ZERO_BYTE, fx.zero_filled()], ids=["zero-byte", "zero-filled"])
def test_broken_downloads_are_unknown(data):
    assert images.detect(data) == images.UNKNOWN, "pages written with no data or with zeros are UNKNOWN"


# dimensions


@budget(2.0, load="fs")  # measured 1.3 s: a lossless WebP encode of a 1125 x 1600 page
@pytest.mark.parametrize(
    "make",
    [
        fx.webp,
        lambda p: fx.webp(p, lossless=True),
        lambda p: fx.webp(p, extended=True),
        fx.jpeg,
        fx.png,
    ],
    ids=["webp-lossy", "webp-lossless", "webp-vp8x", "jpeg", "png"],
)
def test_dimensions_from_header_only(make):
    assert images.dimensions(make(fx.webtoon_page((1125, 1600)))[:4096]) == (1125, 1600), (
        "4 KB of a page's head gives its size"
    )


@budget(load="fs")
@pytest.mark.parametrize(
    ("make", "n"),
    [
        (fx.webp, 30),
        (lambda p: fx.webp(p, extended=True), 30),
        (lambda p: fx.webp(p, lossless=True), 25),
    ],
    ids=["webp-lossy-30", "webp-vp8x-30", "webp-lossless-25"],
)
def test_dimensions_from_the_shortest_webp_head(make, n):
    assert images.dimensions(make(fx.webtoon_page((301, 449)))[:n]) == (301, 449), (
        "the size fields end at byte 30 (VP8, VP8X) or 25 (VP8L)"
    )


@budget(load="pure")
@pytest.mark.parametrize(
    "head",
    [b"RIFF\x00\x00\x00\x00WEBPVP8 " + bytes(20), fx.zero_filled()],
    ids=["webp-without-start-code", "zero-filled"],
)
def test_dimensions_of_an_unreadable_header_is_none(head):
    assert images.dimensions(head) is None, "a header dimensions() can't read gives None instead of raising"


@budget(load="fs")
def test_file_dimensions_reads_a_path(tmp_path):
    p = tmp_path / "p.webp"
    p.write_bytes(fx.webp(fx.webtoon_page((200, 300))))
    assert images.file_dimensions(p) == (200, 300), "file_dimensions takes a page path"


@budget(load="fs")
def test_file_dimensions_reads_an_open_file(tmp_path):
    p = tmp_path / "p.webp"
    p.write_bytes(fx.webp(fx.webtoon_page((200, 300))))
    with Path(p).open("rb") as f:
        assert images.file_dimensions(f) == (200, 300), "file_dimensions takes an open binary file"


@budget(load="fs")
def test_page_size_from_the_header(tmp_path):
    p = tmp_path / "p.webp"
    p.write_bytes(fx.webp(fx.webtoon_page((200, 300))))
    assert images.page_size(p) == (200, 300), "page_size of a page whose header is readable"


@budget(load="fs")
def test_page_size_decodes_when_the_header_is_past_the_head(tmp_path):
    data = fx.jpeg(fx.webtoon_page((120, 90)))
    p = tmp_path / "p.jpg"
    p.write_bytes(data[:2] + (b"\xff\xfe\xff\xff" + bytes(65533)) * 5 + data[2:])  # 5 COM segments of 64 KB
    assert (images.file_dimensions(p), images.page_size(p)) == (None, (120, 90)), (
        "a JPEG whose size marker sits after HEADER_BYTES is sized by decoding it"
    )


# open_image


@budget(load="fs")
def test_16bit_gray_png_is_scaled_not_clipped():
    a = np.asarray(fx.manga_page((300, 400)).convert("L")).astype(np.uint16) * 257
    im, alpha = images.open_image(fx.encode(Image.fromarray(a), "PNG"))
    assert (im.mode, alpha) == ("L", False), "16-bit gray decodes to 8-bit gray"
    assert np.asarray(im).mean() == pytest.approx(a.mean() / 257, abs=1), "16-bit values are shifted down 8 bits"


@budget(load="fs")
def test_palette_transparency_is_kept():
    p = Image.new("P", (40, 40), 0)
    p.putpalette([0, 0, 0, 255, 255, 255])
    p.info["transparency"] = 0
    p.paste(1, (10, 10, 30, 30))
    im, alpha = images.open_image(fx.encode(p, "PNG"))
    assert (im.mode, alpha) == ("RGBA", True), "a palette page with a tRNS colour in use decodes to RGBA with alpha"


@budget(load="fs")
def test_palette_without_transparency_is_rgb():
    im, alpha = images.open_image(fx.encode(fx.webtoon_page((50, 50)).convert("P"), "GIF"))
    assert (im.mode, alpha) == ("RGB", False), "a palette GIF without tRNS decodes to plain RGB"


@budget(load="fs")
def test_opaque_alpha_is_dropped():
    im, alpha = images.open_image(fx.encode(fx.webtoon_page((50, 50)).convert("RGBA"), "PNG"))
    assert (im.mode, alpha) == ("RGB", False), "a fully opaque alpha channel carries nothing"


@budget(load="fs")
def test_opaque_gray_alpha_is_dropped_to_gray():
    im, alpha = images.open_image(fx.encode(fx.manga_page((50, 50)).convert("LA"), "PNG"))
    assert (im.mode, alpha) == ("L", False), "a fully opaque LA page decodes to L"


@budget(load="fs")
def test_cmyk_without_a_profile_is_rgb():
    data = fx.encode(fx.webtoon_page((60, 80), seed=3).convert("CMYK"), "JPEG", quality=95)
    im, alpha = images.open_image(data)
    assert (im.mode, alpha, im.tobytes()) == ("RGB", False, Image.open(io.BytesIO(data)).convert("RGB").tobytes()), (
        "a CMYK JPEG without a profile decodes to RGB by Pillow's conversion"
    )


@budget(load="fs")
def test_open_image_takes_a_path(tmp_path):
    p = tmp_path / "p.png"
    p.write_bytes(fx.png(fx.webtoon_page((50, 40))))
    assert images.open_image(p)[0].size == (50, 40), "open_image decodes a page file as well as bytes"


@budget(load="fs")
@pytest.mark.parametrize(
    "name",
    ["icc_srgb_iec61966.icc", "icc_srgb_google.icc", "icc_srgb_gimp.icc"],
    ids=["iec61966", "google", "gimp"],
)
def test_srgb_profile_variants_are_srgb(name):
    """Every ICC profile in the 142,780 sample pages is one of these sRGB profiles."""
    assert images.is_srgb((fx.PAGE_FIX / name).read_bytes()) is True, f"{name} is an sRGB profile"


@budget(load="pure")
@pytest.mark.parametrize(
    ("icc", "want"),
    [(None, True), (b"", True), (b"junk sRGB junk", True), (b"junk", False)],
    ids=["none", "empty", "unparsable-naming-srgb", "unparsable"],
)
def test_is_srgb_without_a_readable_profile(icc, want):
    assert images.is_srgb(icc) is want, "no profile is sRGB; an unparsable one is sRGB only when its bytes name sRGB"


@budget(load="fs")
def test_gray_profile_is_not_srgb():
    assert images.is_srgb((fx.PAGE_FIX / "icc_gray_azumi.icc").read_bytes()) is False, (
        "Azumi's GRAY 'Dot Gain 20%' profile is not sRGB"
    )


@budget(load="fs")
def test_profile_of_another_colour_space_is_ignored():
    """Azumi Unknown_Chapter 100 p001 on: RGB JPEGs carrying the GRAY "Dot Gain 20%" profile."""
    data = fx.encode(
        fx.webtoon_page((60, 80), seed=3),
        "JPEG",
        quality=95,
        icc_profile=(fx.PAGE_FIX / "icc_gray_azumi.icc").read_bytes(),
    )
    im, alpha = images.open_image(data)
    assert (im.mode, alpha, im.tobytes()) == ("RGB", False, Image.open(io.BytesIO(data)).convert("RGB").tobytes()), (
        "a profile of another colour space is ignored: the pixels are taken as sRGB"
    )


def wide_icc():
    """Return a non-sRGB RGB profile: an sRGB profile renamed (no such profile in the sample)."""
    return (fx.PAGE_FIX / "icc_srgb_iec61966.icc").read_bytes().replace(b"sRGB IEC61966-2.1", b"Wide IEC61966-2.1")


@budget(load="fs")
def test_rgb_profile_conversion_keeps_alpha():
    src = fx.webtoon_page((40, 40)).convert("RGBA")
    src.putalpha(Image.linear_gradient("L").resize((40, 40)))
    im, alpha = images.open_image(fx.encode(src, "PNG", icc_profile=wide_icc()))
    assert (im.mode, alpha, images.is_srgb(im.info.get("icc_profile"))) == ("RGBA", True, True), (
        "an RGBA page in a non-sRGB RGB profile is converted to sRGB"
    )
    assert im.getchannel("A").tobytes() == src.getchannel("A").tobytes(), "the alpha channel passes through unchanged"


@budget(load="fs")
def test_rgb_profile_conversion_without_alpha():
    im, alpha = images.open_image(fx.encode(fx.webtoon_page((40, 40)), "PNG", icc_profile=wide_icc()))
    assert (im.mode, alpha, images.is_srgb(im.info.get("icc_profile"))) == ("RGB", False, True), (
        "an RGB page in a non-sRGB RGB profile decodes to RGB in sRGB, no alpha added"
    )


@pytest.mark.skipif(not WINDOWS_CMYK.exists(), reason="needs Windows' built-in CMYK profile")
@budget(load="fs")
def test_cmyk_pixels_in_a_cmyk_profile_go_straight_to_srgb():
    data = fx.encode(
        fx.webtoon_page((60, 80), seed=3).convert("CMYK"),
        "JPEG",
        quality=95,
        icc_profile=WINDOWS_CMYK.read_bytes(),
    )
    im, _ = images.open_image(data)
    raw = Image.open(io.BytesIO(data))
    want = present(
        ImageCms.profileToProfile(
            raw, ImageCms.ImageCmsProfile(str(WINDOWS_CMYK)), ImageCms.createProfile("sRGB"), outputMode="RGB"
        )
    )
    assert (im.mode, im.tobytes()) == ("RGB", want.tobytes()), "CMYK pixels go through their CMYK profile to sRGB"
    assert im.tobytes() != raw.convert("RGB").tobytes(), "the CMYK profile is applied, not Pillow's naive conversion"


# real alpha: open_flat (pages modelled on Caught by the Villain's edge-alpha slices, Protected by My
# Dragon Knight's fully transparent page, The Villainess Turns the Hourglass's all-255 alpha)


def rgba(a):
    return fx.webp(Image.fromarray(a, "RGBA"), lossless=True)


def edge_slice(seed=1):
    """Return a WebP RGBA strip slice, alpha 64 in column 0, opaque elsewhere."""
    a = np.dstack([np.asarray(fx.webtoon_page((W, H), seed=seed)), np.full((H, W), 255, np.uint8)])
    a[:, 0, 3] = 64
    return rgba(a)


def transparent_page():
    """Every pixel alpha 0 (stored black under it)."""
    return rgba(np.zeros((H, W, 4), np.uint8))


def opaque_rgba():
    """RGBA PNG whose alpha is 255 everywhere."""
    a = np.dstack([np.asarray(fx.manga_page((W, H), seed=4, noise=3)), np.full((H, W), 255, np.uint8)])
    return fx.png(Image.fromarray(a, "RGBA"))


@budget(load="fs")
@pytest.mark.parametrize(
    "data",
    [
        lambda: fx.jpeg(fx.webtoon_page((W, H))),
        lambda: fx.png(fx.manga_page((W, H)).convert("L")),
        opaque_rgba,
        lambda: fx.png(fx.webtoon_page((W, H)).quantize(32)),
    ],
    ids=["rgb-jpeg", "l-png", "opaque-rgba", "p-png"],
)
def test_a_page_without_real_alpha_comes_back_exactly_as_open_image_returns_it(data):
    d = data()
    a, b = images.open_image(d)[0], images.open_flat(d)[0]
    assert (a.mode, np.asarray(a).tobytes()) == (b.mode, np.asarray(b).tobytes()), "byte-identical: nothing re-measured"


@budget(load="fs")
@pytest.mark.parametrize("data", [edge_slice, transparent_page], ids=["edge-alpha", "fully-transparent"])
def test_real_alpha_is_composited_onto_white(data):
    d = data()
    im, real = images.open_flat(d)
    a = np.asarray(images.open_image(d)[0].convert("RGBA"), np.float32)
    want = np.rint(a[..., :3] * a[..., 3:] / 255 + 255 * (1 - a[..., 3:] / 255))
    assert real, "a page with any alpha under 255 has real alpha"
    assert float(np.abs(np.asarray(im, np.float32) - want).max()) <= 1, "real alpha is composited onto white"


# to_gray, save_png


@budget(load="fs")
def test_to_gray_drops_a_colour_profile():
    """Gunslinger Girl ch38-56: an sRGB-profiled colour JPEG classed gray."""
    data = fx.encode(
        fx.manga_page((40, 40)).convert("RGB"),
        "JPEG",
        icc_profile=(fx.PAGE_FIX / "icc_srgb_google.icc").read_bytes(),
    )
    im, alpha = images.open_image(data)
    g = images.to_gray(im, alpha=alpha)
    assert (g.mode, "icc_profile" in g.info) == ("L", False), "a gray version loses a colour profile"


@budget(load="fs")
def test_to_gray_keeps_a_gray_profile():
    im = fx.manga_page((40, 40)).convert("L")
    im.info["icc_profile"] = (fx.PAGE_FIX / "icc_gray_azumi.icc").read_bytes()
    assert "icc_profile" in images.to_gray(im, alpha=False).info, "a GRAY profile describes gray pixels and stays"


@budget(load="pure")
def test_to_gray_keeps_alpha():
    assert images.to_gray(Image.new("RGBA", (4, 4), (10, 20, 30, 0)), alpha=True).mode == "LA", (
        "a page with alpha is LA"
    )


@budget(load="fs")
def test_save_png_is_lossless(tmp_path):
    im = fx.webtoon_page((30, 20))
    images.save_png(im, tmp_path / "p.png")
    data = (tmp_path / "p.png").read_bytes()
    assert (images.detect(data), Image.open(io.BytesIO(data)).tobytes()) == (images.PNG, im.tobytes()), (
        "save_png writes a PNG holding exactly the page's pixels"
    )


# page classes: gray-mark (Akuyaku Kizoku to shite Hitsuyou na Sore, Reset Scans badge: 1200 x 1723 pages, one
# 260 x 40 badge, 0.13-0.45% of tiles; the 23 real colour pages of that series start at 2.56%)


@budget(load="fs")
def test_one_small_badge_is_gray_mark():
    assert page_class(badge_page(BADGE)) == images.GRAY_MARK, "one compact badge as the only colour is gray-mark"


@budget(load="fs")
def test_the_mark_box_is_the_dilated_badge():
    """The badge covers tiles x 112..144, y 206..211; 3 tiles of dilation give px (872, 1624)-(1184, 1720)."""
    assert images.classify(badge_page(BADGE), 22, 6, LIMITS) == (images.GRAY_MARK, (872, 1624, 1184, 1720)), (
        "the mark box is the dilated badge"
    )


@budget(load="fs")
def test_two_badges_are_colour():
    assert page_class(badge_page(BADGE, (40, 40, 260, 40))) == images.COLOUR, "two separate marks are not one mark"


@budget(load="fs")
def test_large_colour_area_is_colour():
    rgb = badge_page((100, 300, 400, 140))
    assert (np.ptp(rgb, axis=2) > 22).mean() >= 0.026, "precondition: patch as large as a real colour page"
    assert images.classify(rgb, 22, 6, LIMITS) == (images.COLOUR, None), "a large colour area is colour"


@budget(load="fs")
@pytest.mark.parametrize("box", [(100, 1650, 520, 24), (100, 100, 24, 200)], ids=["wide", "tall"])
def test_wide_or_tall_mark_is_colour(box):
    assert page_class(badge_page(box)) == images.COLOUR, "a mark wider than 35% or taller than 8% is colour"


@budget(load="fs")
@pytest.mark.parametrize(
    ("box", "want"),
    [
        ((400, 1648, 368, 40), images.GRAY_MARK),
        ((400, 1648, 376, 40), images.COLOUR),
        ((400, 400, 24, 88), images.GRAY_MARK),
        ((400, 400, 24, 96), images.COLOUR),
        ((896, 1600, 16, 16), images.COLOUR),
        ((896, 1600, 32, 32), images.GRAY_MARK),
    ],
    ids=[
        "width-under-cap",
        "width-over-cap",
        "height-under-cap",
        "height-over-cap",
        "under-min-area",
        "over-min-area",
    ],
)
def test_mark_size_limits(box, want):
    """Tile-aligned marks dilate by 3 tiles (48 px) per axis.

    Width 416 is within 35% of 1200 (420), 424 is not; height 136 is within 8% of 1723 (137.84), 144 is not; a 16 px
    square dilates to 64 x 64 (4096 px2 < 5000) and stays colour, a 32 px one to 80 x 80 (6400 px2) is gray-mark.
    """
    assert page_class(badge_page(box)) == want, "the mark's dilated box is held to the width, height and area caps"


@budget(load="fs")
@pytest.mark.parametrize(
    ("limit", "want"),
    [(0.0062, images.GRAY_MARK), (0.0061, images.COLOUR)],
    ids=["cap-above-mark", "cap-below-mark"],
)
def test_mark_tile_fraction_must_be_under_the_cap(limit, want):
    """The badge colours 198 of 32,250 tiles (0.614%)."""
    assert page_class(badge_page(BADGE), dict(LIMITS, mark_max_frac=limit)) == want, (
        "the mark's tile fraction must be under mark_max_frac"
    )


@budget(load="fs")
def test_gray_page_is_gray():
    assert images.classify(badge_page(), 22, 6, LIMITS) == (images.GRAY, None), "no colour and no cast is gray"


@budget(load="fs")
def test_tinted_page_is_tinted():
    assert page_class(np.asarray(fx.with_tint(fx.manga_page(fx.PILOT)))) == images.TINTED, (
        "a faint overall cast with no coloured patch is tinted"
    )


@budget(load="fs")
def test_lone_faint_speck_keeps_colour():
    """For My Derelict Favorite Official_Chapter 74 p084: a tiny near-threshold speck, not a badge."""
    rgb = badge_page((900, 1650, 16, 16), fill=(100, 140, 100))
    assert page_class(rgb) == images.COLOUR, "a speck under mark_min_area keeps the page colour"


@budget(load="fs")
def test_mark_limits_come_from_the_caller():
    rgb = badge_page(BADGE)
    narrow = dict(LIMITS, mark_max_w=0.10)
    assert (page_class(rgb), page_class(rgb, narrow)) == (images.GRAY_MARK, images.COLOUR), (
        "the caller's mark caps decide gray-mark vs colour"
    )


@budget(load="pure")
@pytest.mark.parametrize(("threshold", "want"), [(99, images.COLOUR), (100, images.GRAY)], ids=["below", "at"])
def test_colour_strength_is_the_strongest_tile_mean(threshold, want):
    """An 8 x 8 tile half filled with spread 200 has mean 100; the patch covers 1 of 4 tiles, never a gray mark."""
    rgb = np.zeros((16, 16, 3), np.uint8)
    rgb[0:4, 8:16] = (200, 0, 0)
    assert images.classify(rgb, threshold, 1000, LIMITS)[0] == want, "the strongest tile mean is the strength"


@budget(load="pure")
@pytest.mark.parametrize("shape", [(4, 4, 3), (4, 64, 3)], ids=["both-sides", "height-only"])
def test_page_smaller_than_a_tile_uses_its_max_spread(shape):
    rgb = np.zeros(shape, np.uint8)
    rgb[0, 0] = (0, 90, 30)
    assert [images.classify(rgb, t, 1000, LIMITS) for t in (89, 90)] == [
        (images.COLOUR, None),
        (images.GRAY, None),
    ], "the strongest pixel (spread 90) is the strength"


@budget(load="fs")
@pytest.mark.parametrize(
    ("box", "want"),
    [((940, 1683, 260, 40), (912, 1656, 1200, 1720)), ((0, 0, 260, 40), (0, 0, 288, 64))],
    ids=["bottom-right", "top-left"],
)
def test_mark_in_a_page_corner(box, want):
    assert images.classify(badge_page(box), 22, 6, LIMITS) == (images.GRAY_MARK, want), (
        "a badge's dilation stops at the page edge"
    )


@budget(load="fs")
def test_mark_pieces_joined_by_dilation_are_one_mark():
    """Two 24 x 64 bars 136 px apart joined by a 184 x 16 bar form one U-shaped mark."""
    rgb = badge_page((400, 800, 24, 64), (560, 800, 24, 64), (400, 848, 184, 16))
    assert images.classify(rgb, 22, 6, LIMITS) == (images.GRAY_MARK, (376, 776, 608, 888)), (
        "the box is the dilated whole"
    )


@budget(load="fs")
def test_tile_spread_at_the_threshold_is_not_colour():
    rgb = badge_page(BADGE)
    rgb[96:112, 96:112] = (100, 122, 100)
    box = (872, 1624, 1184, 1720)
    assert images.classify(rgb, 22, 6, LIMITS) == (images.GRAY_MARK, box), (
        "a patch of spread exactly 22 beside the badge is no second mark (coloured tiles have spread > 22)"
    )


@budget(load="fs")
def test_page_whose_strongest_tile_is_at_the_threshold_is_gray():
    rgb = badge_page()
    rgb[96:112, 96:112] = (100, 122, 100)
    assert images.classify(rgb, 22, 6, LIMITS) == (images.GRAY, None), "spread exactly 22 is not colour"


@budget(load="fs")
@pytest.mark.parametrize(
    ("limits", "want"),
    [
        (dict(LIMITS, mark_max_w=0.26), images.GRAY_MARK),
        (dict(LIMITS, mark_max_h=96 / 1723), images.GRAY_MARK),
        (dict(LIMITS, mark_min_area=29952), images.GRAY_MARK),
        (dict(LIMITS, mark_max_frac=198 / 32250), images.COLOUR),
    ],
    ids=["width-at-cap", "height-at-cap", "area-at-min", "tiles-at-frac"],
)
def test_mark_limits_at_equality(limits, want):
    """The badge's dilated box is 312 x 96 (29,952 px2) over 198 of 32,250 tiles."""
    assert page_class(badge_page(BADGE), limits) == want, (
        "width, height and area equal to their limits pass; a tile fraction equal to its cap does not"
    )


@budget(load="fs")
@pytest.mark.parametrize(("spread", "want"), [(6, images.GRAY), (7, images.TINTED)], ids=["at-threshold", "above"])
def test_tint_threshold(spread, want):
    rgb = np.full((1723, 1200, 3), 128, np.uint8)
    rgb[..., 1] = 128 + spread
    assert page_class(rgb) == want, "tinted when the p99 spread is above tint_p99 (6)"


@budget(load="fs")
def test_tint_is_the_99th_percentile_not_the_max():
    rgb = np.full((1723, 1200, 3), 128, np.uint8)
    rgb[:16, :, 1] = 138
    assert page_class(rgb) == images.GRAY, "a cast on under 1% of the page leaves its p99 spread at 0"


# ---------------------------------------------------------------- JPEG XL


@budget(load="pure")
def test_a_lossless_jxl_page_decodes_to_its_own_pixels():
    src = fx.manga_page((90, 130), seed=4).convert("RGB")
    data = fx.jxl(src)
    assert images.detect(data) == images.JXL
    got, alpha = images.open_image(data)
    assert not alpha
    assert np.array_equal(np.asarray(got), np.asarray(src)), "a lossless JPEG XL reads as the pixels it was made of"


@budget(load="pure")
def test_a_jxl_repacked_jpeg_decodes_as_its_jpeg():
    jpeg = fx.jpeg(fx.manga_page((90, 130), seed=5).convert("RGB"))
    data = fx.jxl_of_jpeg(jpeg)
    assert b"jbrd" in data, "the fixture carries JPEG reconstruction data"
    got = np.asarray(images.open_image(data)[0])
    assert np.array_equal(got, np.asarray(images.open_image(jpeg)[0])), "the page reads as the JPEG it repacks"


@budget(load="fs")
def test_a_jxl_page_is_measured(tmp_path):
    data = fx.jxl_of_jpeg(fx.jpeg(fx.manga_page((90, 130), seed=6).convert("RGB")))
    (page,) = images.measure_pages(fx.cbz(tmp_path / "c.cbz", {"001.jxl": data}))
    assert (page["format"], page["width"], page["height"], page["chroma"]) == (images.JXL, 90, 130, "444")


@budget(load="fs")
def test_from_loaded_and_to_gray_tolerate_malformed_icc_profiles():
    """Corrupt ICC profile bytes do not crash from_loaded or to_gray."""
    src = fx.manga_page((40, 40)).convert("RGB")
    data_no_srgb = fx.encode(src, "PNG", icc_profile=b"corrupt-icc-header")
    im, alpha = images.open_image(data_no_srgb)
    assert (im.mode, alpha) == ("RGB", False)

    data_fake_srgb = fx.encode(src, "PNG", icc_profile=b"corrupt-sRGB-header")
    im2, alpha2 = images.open_image(data_fake_srgb)
    gray = images.to_gray(im2, alpha=alpha2)
    assert gray.mode == "L"
    assert "icc_profile" not in gray.info


@budget(load="fs")
def test_measure_pages_rejects_mismatched_known_page_count(tmp_path):
    """measure_pages raises ValueError when known page indexes do not match archive page count."""
    p1 = fx.jpeg(fx.manga_page((60, 80), seed=1))
    p2 = fx.jpeg(fx.manga_page((60, 80), seed=2))
    cbz2 = fx.cbz(tmp_path / "two.cbz", {"001.jpg": p1, "002.jpg": p2})
    measured2 = images.measure_pages(cbz2)
    known2 = {m["index"]: m for m in measured2}
    cbz1 = fx.cbz(tmp_path / "one.cbz", {"001.jpg": p1})
    with pytest.raises(ValueError, match="known page indexes"):
        images.measure_pages(cbz1, known=known2)
    known1 = {0: measured2[0]}
    with pytest.raises(ValueError, match="known page indexes"):
        images.measure_pages(cbz2, known=known1)


def _png_header(width: int, height: int) -> bytes:
    """Return a minimal PNG carrying only an IHDR of (width, height) and IEND."""

    def chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IEND", b"")


@budget(load="pure")
def test_decompression_bomb_header_raises_decompression_bomb_error():
    """A 16000x16000 (256 MP) PNG header exceeds Pillow's 2x pixel cap (250 MP) and raises DecompressionBombError."""
    assert Image.MAX_IMAGE_PIXELS == 125_000_000, "Pillow pixel limit must be 125 MP (bomb error above 250 MP)"
    bomb = _png_header(16_000, 16_000)
    with pytest.raises(Image.DecompressionBombError):
        images.open_image(bomb)


def _field(left, right):
    """Return a 40x60 page, its left half one colour and its right half another."""
    a = np.empty((40, 60, 3), np.uint8)
    a[:, :30], a[:, 30:] = left, right
    return a


@budget(load="pure")
def test_a_blank_without_a_mask_paints_as_the_flat_box():
    page = np.asarray(fx.manga_page(seed=4)).copy()
    box, fill = (10, 20, 70, 50), (200, 30, 30)
    got = images.paint_blank(page, box, fill, None, flat=False)
    assert got.tobytes() == images.blank(page, box, fill).tobytes(), "a logo or --fill blank paints exactly as before"


def _fake_inpainter(patch_rgb, patch_mask):
    out = patch_rgb.copy()
    outside = patch_rgb[~patch_mask]
    fill = np.round(outside.mean(axis=0)).astype(np.uint8) if outside.size else np.zeros(3, dtype=np.uint8)
    out[patch_mask] = fill
    return out


@budget(load="pure")
def test_a_masked_blank_inpaints_only_under_its_mask():
    mask = np.zeros((20, 30), bool)
    mask[5:15, 10:20] = True  # a square across the 2 colours' border (x 30)
    box = (15, 10, 45, 30)
    page = _field((250, 250, 250), (20, 20, 20))
    got = images.inpaint_blank(page, box, images.mask_text(mask), _fake_inpainter)
    under = np.zeros((40, 60), bool)
    under[15:25, 25:35] = True
    assert np.array_equal(got[~under], page[~under]), "no pixel off the mask changes, the box's included"
    lo, hi = int(got[under].min()), int(got[under].max())
    assert 20 - 2 <= lo <= hi <= 250 + 2, f"the inpaint takes values between the 2 colours (rounding aside): {lo}..{hi}"
    white = np.full((40, 60, 3), 255, np.uint8)
    assert (images.inpaint_blank(white, box, images.mask_text(mask), _fake_inpainter) == 255).all(), (
        "on white it stays white"
    )
    with pytest.raises(ValueError, match="inpaint_blank"):
        images.paint_blank(page, box, (0, 0, 0), images.mask_text(mask), flat=False)


@budget(load="pure")
def test_a_flat_masked_blank_fills_only_under_its_mask():
    mask = np.zeros((20, 30), bool)
    mask[5:15, 10:20] = True
    box, fill = (15, 10, 45, 30), (9, 8, 7)
    page = _field((250, 250, 250), (20, 20, 20))
    got = images.paint_blank(page, box, fill, images.mask_text(mask), flat=True)
    under = np.zeros((40, 60), bool)
    under[15:25, 25:35] = True
    assert np.array_equal(got[~under], page[~under]), "no pixel off the mask changes"
    assert (got[under] == fill).all(), "every pixel under the mask takes the fill (a shape badge's flat paint)"
    with pytest.raises(ValueError, match="flat"):
        images.paint_blank(page, box, fill, None, flat=True)


@budget(load="pure")
def test_a_masked_blank_at_the_page_corner_is_painted():
    page = _field((250, 250, 250), (20, 20, 20))
    page[:5, :5] = 0  # the stamp
    mask = np.zeros((8, 8), bool)
    mask[:6, :6] = True
    got = images.inpaint_blank(page, (0, 0, 8, 8), images.mask_text(mask), _fake_inpainter)
    assert got[:5, :5].min() > 100, "a mark at the corner is inpainted from the pixels around it"


@budget(load="pure")
@pytest.mark.parametrize(
    ("mask", "match"),
    [
        (images.mask_text(np.ones((10, 31), bool)), "its box"),
        ("not base64!", "base64"),
        ("aGVsbG8=", "base64 1-bit PNG"),
    ],
    ids=["mis-sized", "not-base64", "not-a-png"],
)
def test_a_malformed_blank_mask_is_refused(mask, match):
    with pytest.raises(ValueError, match=match):
        images.inpaint_blank(np.zeros((40, 60, 3), np.uint8), (0, 0, 30, 10), mask, _fake_inpainter)


def _webp_chunk(fourcc: bytes, data: bytes) -> bytes:
    return fourcc + len(data).to_bytes(4, "little") + data + (b"\x00" if len(data) & 1 else b"")


def _encode_simple_webps() -> tuple[np.ndarray, bytes, bytes]:
    arr = np.random.default_rng(7).integers(0, 256, (65, 83, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="WEBP", quality=85)
    vp8_raw = buf.getvalue()
    vp8x_hdr = _webp_chunk(b"VP8X", b"\x00" * 4 + (82).to_bytes(3, "little") + (64).to_bytes(3, "little"))
    body = b"WEBP" + vp8x_hdr + vp8_raw[12:]
    return arr, vp8_raw, b"RIFF" + len(body).to_bytes(4, "little") + body


def _spy_webp_decoders(monkeypatch: pytest.MonkeyPatch) -> tuple[list[int], list[int]]:
    cv_calls: list[int] = []
    pil_calls: list[int] = []
    real_cv = images.cv2.imdecode
    real_pil = images.Image.open
    monkeypatch.setattr(images.cv2, "imdecode", lambda buf, flags: (cv_calls.append(flags), real_cv(buf, flags))[1])
    monkeypatch.setattr(images.Image, "open", lambda *a, **kw: (pil_calls.append(1), real_pil(*a, **kw))[1])
    return cv_calls, pil_calls


@budget(load="fs")
def test_webp_fast_path_bytes_path_single_open_and_open_rgb(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Static VP8 and zero-flag VP8X->VP8 use OpenCV identically to Pillow; non-WebP Path opens once."""
    _, vp8_raw, vp8x_zero = _encode_simple_webps()
    want_flags = cv2.IMREAD_COLOR_RGB | cv2.IMREAD_IGNORE_ORIENTATION
    with Image.open(io.BytesIO(vp8_raw)) as ref:
        expected_vp8 = np.asarray(ref.convert("RGB"))
    with Image.open(io.BytesIO(vp8x_zero)) as ref:
        expected_vp8x = np.asarray(ref.convert("RGB"))
    vp8_path = tmp_path / "p.webp"
    vp8_path.write_bytes(vp8_raw)
    png_path = tmp_path / "p.png"
    png_path.write_bytes(fx.png(fx.webtoon_page((50, 40))))
    cv_calls, pil_calls = _spy_webp_decoders(monkeypatch)

    for src, expected in [(vp8_raw, expected_vp8), (vp8x_zero, expected_vp8x), (vp8_path, expected_vp8)]:
        cv_calls.clear()
        pil_calls.clear()
        im, alpha = images.open_image(src)
        assert not alpha
        np.testing.assert_array_equal(np.asarray(im), expected)
        np.testing.assert_array_equal(images.open_rgb(src), expected)
        np.testing.assert_array_equal(np.asarray(images.open_flat(src)[0]), expected)
        assert cv_calls == [want_flags, want_flags, want_flags]
        assert pil_calls == []

    opens: list[Path] = []
    real_open = Path.open

    def _spy_open(self: Path, *a, **kw):
        opens.append(self)
        return real_open(self, *a, **kw)

    monkeypatch.setattr(Path, "open", _spy_open)
    assert images.open_image(png_path)[0].size == (50, 40)
    assert opens == [png_path]
    with pytest.raises(FileNotFoundError):
        images.open_rgb(tmp_path / "missing.webp")


@budget(load="fs")
def test_webp_fast_path_measure_pages_and_published_parity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """`measure_pages` and `measure_published` match Pillow's exact output on VP8 and zero-flag VP8X WebP."""
    _, vp8_raw, vp8x_zero = _encode_simple_webps()
    cbz = tmp_path / "ch.cbz"
    with zipfile.ZipFile(cbz, "w", zipfile.ZIP_STORED) as z:
        z.writestr("001.webp", vp8_raw)
        z.writestr("002.webp", vp8x_zero)
    cv_calls, pil_calls = _spy_webp_decoders(monkeypatch)
    fast_pages = images.measure_pages(cbz)
    fast_pub = images.measure_published(cbz)
    assert len(cv_calls) == 4
    assert pil_calls == []

    monkeypatch.setattr(images, "_decode_simple_webp", lambda _raw: None)
    assert fast_pages == images.measure_pages(cbz)
    assert fast_pub == images.measure_published(cbz)


def _pillow_flat_rgb(raw: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(raw)) as ref:
        ref.load()
        loaded, alpha = images.from_loaded(ref)
        return np.asarray(images.flatten(loaded, alpha=alpha)[0].convert("RGB"))


@budget(load="pure")
def test_webp_fast_path_exif_stays_on_cv2_and_vp8l_or_flagged_fall_back(monkeypatch: pytest.MonkeyPatch):
    """Zero-flag VP8X+EXIF stays on OpenCV (ignoring orientation); VP8X+VP8L and flagged VP8X fall back to Pillow."""
    arr, vp8_raw, _ = _encode_simple_webps()
    im = Image.fromarray(arr, mode="RGB")
    buf_l = io.BytesIO()
    im.save(buf_l, format="WEBP", lossless=True)
    vp8l_raw = buf_l.getvalue()
    vp8x_hdr = _webp_chunk(b"VP8X", b"\x00" * 4 + (82).to_bytes(3, "little") + (64).to_bytes(3, "little"))
    vp8x_vp8l_body = b"WEBP" + vp8x_hdr + vp8l_raw[12:]
    vp8x_vp8l = b"RIFF" + len(vp8x_vp8l_body).to_bytes(4, "little") + vp8x_vp8l_body

    exif = Image.Exif()
    exif[0x0112] = 6
    exif_body = b"WEBP" + vp8x_hdr + vp8_raw[12:] + _webp_chunk(b"EXIF", exif.tobytes())
    vp8x_exif = b"RIFF" + len(exif_body).to_bytes(4, "little") + exif_body
    expected_exif = _pillow_flat_rgb(vp8x_exif)

    alpha_buf = io.BytesIO()
    Image.fromarray(np.full((64, 80, 4), (0, 0, 255, 128), dtype=np.uint8), mode="RGBA").save(
        alpha_buf, format="WEBP", quality=85
    )
    alpha_raw = alpha_buf.getvalue()
    icc_buf = io.BytesIO()
    im.save(
        icc_buf,
        format="WEBP",
        quality=85,
        icc_profile=ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes(),
    )
    icc_raw = icc_buf.getvalue()
    expected_fallbacks = [(raw, _pillow_flat_rgb(raw)) for raw in (vp8x_vp8l, alpha_raw, icc_raw)]
    cv_calls, pil_calls = _spy_webp_decoders(monkeypatch)

    np.testing.assert_array_equal(images.open_rgb(vp8x_exif), expected_exif)
    assert cv_calls == [cv2.IMREAD_COLOR_RGB | cv2.IMREAD_IGNORE_ORIENTATION]
    assert pil_calls == []
    for raw in (alpha_raw, icc_raw):
        assert raw[12:16] == b"VP8X"
        assert raw[20] != 0
    for raw, expected in expected_fallbacks:
        cv_calls.clear()
        pil_calls.clear()
        np.testing.assert_array_equal(images.open_rgb(raw), expected)
        assert cv_calls == []
        assert pil_calls == [1]


@budget(load="pure")
def test_webp_fast_path_bomb_cv2_error_no_retry_and_corrupt(monkeypatch: pytest.MonkeyPatch):
    """Bomb limit and cv2.error fall back to Pillow without retrying cv2; corrupt/truncated raise DECODE_ERRORS."""
    _, vp8_raw, _ = _encode_simple_webps()
    expected_vp8 = _pillow_flat_rgb(vp8_raw)
    real_cv = images.cv2.imdecode
    cv_calls, pil_calls = _spy_webp_decoders(monkeypatch)
    real_limit = images.Image.MAX_IMAGE_PIXELS
    monkeypatch.setattr(images.Image, "MAX_IMAGE_PIXELS", 100)
    with pytest.raises(Image.DecompressionBombError):
        images.open_image(vp8_raw)
    assert cv_calls == []
    monkeypatch.setattr(images.Image, "MAX_IMAGE_PIXELS", real_limit)

    def _boom(_buf, flags):
        cv_calls.append(flags)
        msg = "boom"
        raise cv2.error(msg)

    monkeypatch.setattr(images.cv2, "imdecode", _boom)
    cv_calls.clear()
    pil_calls.clear()
    np.testing.assert_array_equal(images.open_rgb(vp8_raw), expected_vp8)
    assert cv_calls == [cv2.IMREAD_COLOR_RGB | cv2.IMREAD_IGNORE_ORIENTATION]
    assert pil_calls == [1]

    monkeypatch.setattr(images.cv2, "imdecode", real_cv)
    corrupt = b"RIFF" + (12).to_bytes(4, "little") + b"WEBP" + b"VP8 " + b"\x00" * 4
    with pytest.raises(images.DECODE_ERRORS):
        images.open_rgb(corrupt)
    with pytest.raises(images.DECODE_ERRORS):
        images.open_image(vp8_raw[: len(vp8_raw) // 2])


def _mixed_format_pages():
    _, vp8_raw, vp8x_zero = _encode_simple_webps()
    alpha_buf = io.BytesIO()
    Image.fromarray(np.full((64, 80, 4), (10, 20, 200, 140), dtype=np.uint8), mode="RGBA").save(
        alpha_buf, format="WEBP", quality=85
    )
    avif_buf = io.BytesIO()
    fx.manga_page((64, 80), seed=11).convert("RGB").save(avif_buf, format="AVIF", quality=70)
    icc_png = fx.encode(
        fx.manga_page((64, 80), seed=12).convert("RGB"),
        "PNG",
        icc_profile=wide_icc(),
    )
    blank = fx.png(Image.new("RGB", (64, 80), (255, 255, 255)))
    uniform = fx.png(Image.new("RGB", (64, 80), (120, 120, 120)))
    return {
        "001.jpg": fx.jpeg(fx.manga_page((64, 80), seed=1)),
        "002.png": icc_png,
        "003.webp": vp8_raw,
        "004.webp": vp8x_zero,
        "005.webp": alpha_buf.getvalue(),
        "006.avif": avif_buf.getvalue(),
        "007.png": blank,
        "008.png": uniform,
    }


@budget(load="fs")
def test_measure_pages_parallel_matches_serial(tmp_path: Path):
    """Parallel measure_pages matches serial output byte-for-field across all page formats."""
    cbz = fx.cbz(tmp_path / "mixed.cbz", _mixed_format_pages())
    serial = images.measure_pages(cbz, workers=1)
    parallel = images.measure_pages(cbz, workers=4)
    assert parallel == serial


@budget(load="fs", seconds=5)
def test_measure_pages_parallel_cold_subprocess(tmp_path: Path):
    """Cold process initializes Pillow plugins before threading AVIF + non-simple WebP decodes."""
    avif_buf = io.BytesIO()
    fx.manga_page((64, 80), seed=1).convert("RGB").save(avif_buf, format="AVIF", quality=70)
    alpha_buf = io.BytesIO()
    Image.fromarray(np.full((64, 80, 4), (0, 200, 100, 128), dtype=np.uint8), mode="RGBA").save(
        alpha_buf, format="WEBP", quality=85
    )
    members = {f"{i:03}.avif": avif_buf.getvalue() for i in range(1, 5)}
    members.update({f"{i:03}.webp": alpha_buf.getvalue() for i in range(5, 9)})
    cbz = fx.cbz(tmp_path / "cold.cbz", members)
    code = (
        "from pathlib import Path; from manga_pipeline import config, images; "
        f"res = images.measure_pages(Path({str(cbz)!r}), workers=4); "
        "assert len(res) == 8; "
        "assert [r['format'] for r in res] == ['AVIF']*4 + ['WEBP_LOSSY']*4"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False, cwd=config.ROOT)
    assert proc.returncode == 0, f"cold parallel decode failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"


@budget(load="fs")
def test_measure_pages_parallel_reports_first_corrupt_page(tmp_path: Path):
    """Parallel measure_pages raises ValueError for the first corrupt page in archive order."""
    good = fx.jpeg(fx.manga_page((64, 80), seed=2))
    cbz = fx.cbz(
        tmp_path / "corrupt.cbz",
        {"001.jpg": good, "002.jpg": fx.zero_filled(), "003.jpg": good, "004.jpg": fx.zero_filled()},
    )
    with pytest.raises(ValueError, match=r"page 1 \(002\.jpg\) cannot be measured"):
        images.measure_pages(cbz, workers=4)


@budget(load="fs")
def test_measure_pages_skips_thread_pool_when_not_needed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """No ThreadPoolExecutor is created for workers=1, complete known, 1-page CBZ, or custom decode."""
    good = fx.jpeg(fx.manga_page((64, 80), seed=3))
    cbz2 = fx.cbz(tmp_path / "two.cbz", {"001.jpg": good, "002.jpg": good})
    cbz1 = fx.cbz(tmp_path / "one.cbz", {"001.jpg": good})
    measured2 = images.measure_pages(cbz2, workers=1)
    known2 = {m["index"]: m for m in measured2}

    def _no_pool(*_a, **_kw):
        msg = "ThreadPoolExecutor should not be created"
        raise AssertionError(msg)

    monkeypatch.setattr(images, "ThreadPoolExecutor", _no_pool)
    assert images.measure_pages(cbz2, workers=1) == measured2
    assert images.measure_pages(cbz2, known=known2, workers=4) == measured2
    assert len(images.measure_pages(cbz1, workers=4)) == 1

    def _custom_decode(_data: bytes) -> images.Decoded:
        return {
            "width": measured2[0]["width"],
            "height": measured2[0]["height"],
            "blank": measured2[0]["blank"],
            "phash": measured2[0]["phash"],
            "junk_signature": measured2[0]["junk_signature"],
            "colour_class": measured2[0]["colour_class"],
        }

    assert len(images.measure_pages(cbz2, decode=_custom_decode, workers=4)) == 2


@budget(load="fs")
def test_measure_pages_propagates_memory_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """MemoryError propagates unwrapped on both serial and threaded paths instead of becoming ValueError."""
    good = fx.jpeg(fx.manga_page((64, 80), seed=4))
    cbz = fx.cbz(tmp_path / "oom.cbz", {"001.jpg": good, "002.jpg": good})

    def _oom(*_a, **_kw) -> images.Decoded:
        msg = "out of memory"
        raise MemoryError(msg)

    with pytest.raises(MemoryError, match="out of memory"):
        images.measure_pages(cbz, decode=_oom, workers=1)

    monkeypatch.setattr(images, "_known_decoded", _oom)
    with pytest.raises(MemoryError, match="out of memory"):
        images.measure_pages(cbz, workers=4)


@budget(load="fs")
def test_measure_published_propagates_memory_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """MemoryError in measure_published propagates unwrapped instead of becoming ValueError (corrupt incident)."""
    good = fx.jpeg(fx.manga_page((64, 80), seed=6))
    cbz = fx.cbz(tmp_path / "pub_oom.cbz", {"001.jpg": good})

    def _oom(_buf):
        msg = "published oom"
        raise MemoryError(msg)

    monkeypatch.setattr(images.Image, "open", _oom)
    with pytest.raises(MemoryError, match="published oom"):
        images.measure_published(cbz)


@budget(load="fs")
@pytest.mark.parametrize("bad_workers", [0, -1, True, False])
def test_measure_pages_rejects_invalid_workers(tmp_path: Path, bad_workers: int):
    cbz = fx.cbz(tmp_path / "w.cbz", {"001.jpg": fx.jpeg(fx.manga_page((40, 40), seed=5))})
    with pytest.raises(ValueError, match="positive integer"):
        images.measure_pages(cbz, workers=bad_workers)
