"""Junk units of a page-format chapter (SPEC "Junk decisions": units, the chapter edit; junk/page_units.py).

Credit bands (find_band, ink_box), the end-page size and text rules (page_candidates, text_features, end_text_page),
and decide() on small scans. The band, size and text tests are ported from the bulk converter's tests/test_restitch.py
and tests/test_segmentation.py; the page sizes are recorded from real chapters.
"""

import base64
import functools
from pathlib import Path
from typing import cast
from unittest import mock

import numpy as np
import pytest
from PIL import Image

from manga_pipeline import db, images, strip
from manga_pipeline.convert import plan
from manga_pipeline.junk import candidates, chapter_scan, frames, marks, ocr, page_units, store
from manga_pipeline.stages import junk as junk_stage

from tests import pages as fx
from tests.builders import db_row, present
from tests.timing import budget

images.signature(Image.new("L", (8, 8)))  # pHash loads its FFT module on first use: here, not in a test's time
BAND = page_units.BAND
ASPECT = 1.42  # series shape 1.42, pages 600 wide -> one page is 852 px


@functools.cache
def art(h=852, seed=1):
    return fx.manga_page((600, h), seed=seed, noise=3)


def find_band(page, where, aspect=ASPECT, cfg: page_units.BandSettings = BAND):
    return page_units.find_band(page, aspect, where, cfg)


def sig_matches(sig, text):
    """Return whether the live signature rule matches a signature and a band's signature text."""
    return images.matches(sig, images.sig_from_str(text))


# ---------------------------------------------------------------- credit bands


@budget(load="pure")
def test_top_band_cut_on_the_gutter():
    """Rescaled page (840, not 852): the naive cut falls in the gutter: cut on the gutter, box from the top."""
    top = present(find_band(fx.stack(fx.warning_banner(), (40, 600), art(840)), "top"))
    assert top["how"] == "gap", "the cut is on the gutter"
    assert 240 <= top["cut"] <= 280, top  # on the white gutter, not in band or art
    assert top["box"] == [0, 0, 600, top["cut"]], "a top band's box runs from the page top to the cut"


@budget(load="pure")
def test_bottom_band_cut_on_the_gutter():
    """The same band under the page: cut on the gutter, box to the page's bottom."""
    page = fx.stack(art(840), (40, 600), fx.warning_banner())
    bottom = present(find_band(page, "bottom"))
    assert 840 <= bottom["cut"] <= 880, bottom
    assert bottom["box"] == [0, bottom["cut"], 600, page.height], "a bottom band's box runs from the cut to the bottom"


@budget(load="pure")
@pytest.mark.parametrize("where", ["top", "bottom"])
def test_band_signed_on_its_ink_whatever_the_gutter_share(where):
    """The band's signature matches the bare banner's ink box signature."""
    ban = fx.warning_banner()
    page = fx.stack(ban, (40, 600), art(840)) if where == "top" else fx.stack(art(840), (40, 600), ban)
    b = present(find_band(page, where))
    assert sig_matches(images.signature(ban.crop(page_units.ink_box(ban))), b["sig"]), "the band is signed on its ink"


@budget(load="pure")
def test_rescaled_page_cut_on_the_seam_not_at_the_naive_height():
    """Art rescaled to 903 px: h - w x aspect = 291 would cut 51 px into the art; the seam is at 240."""
    a = art(903)
    page = fx.stack(fx.warning_banner(), a)
    b = present(find_band(page, "top"))
    assert page.height - round(600 * ASPECT) == 291
    assert (b["how"], b["cut"], b["height"], b["where"], b["box"]) == ("seam", 240, 240, "top", [0, 0, 600, 240]), (
        "cut on the seam, not at the naive height"
    )
    assert np.array_equal(np.asarray(page.crop((0, b["cut"], 600, page.height))), np.asarray(a)), "the art is whole"


@budget(load="pure")
@pytest.mark.parametrize(
    ("page", "where"),
    [
        (art, "top"),
        (lambda: art(858), "top"),
        (lambda: fx.stack((300, 600), art()), "top"),
        (lambda: fx.stack(art(), (6, 600), fx.credit((600, 12))), "bottom"),
    ],
    ids=["series-shape", "within-band-tolerance", "white-only-extra", "band-under-band_min_px"],
)
def test_no_band_on_ordinary_pages_or_blank_extra_margin(page, where):
    """No band: page of the series shape, within band_tolerance, blank extra margin, an 18 px band (ink 12)."""
    assert find_band(page(), where) is None, "no band"


@budget(load="pure")
def test_a_band_under_band_min_px_after_its_gutter_cut_is_no_band():
    """A 3 px gutter at 857 past the naive 852: the cut moves onto it, leaving 13 px (< band_min_px 16)."""
    assert find_band(fx.stack(art(857), (3, 600), fx.credit((600, 10))), "bottom") is None, "a band is >= 16 px"


@budget(load="pure")
def test_a_band_without_ink_is_no_band():
    """A faint gradient band (luma 200-230: not uniform, nothing 40 off its border median) is no band."""
    faint = Image.fromarray(np.tile(np.linspace(200, 230, 600).astype(np.uint8)[None, :, None], (240, 1, 3)))
    assert find_band(fx.stack(faint, (40, 600), art(840)), "top") is None, "a band carries ink"


@budget(load="pure")
def test_the_gutter_nearest_the_naive_cut_wins():
    """Gutters at 840-880 (holding the naive 852) and 910-950: the cut is the naive 852 on the nearer one."""
    page = fx.stack(art(840), (40, 600), fx.blob(3, (600, 30)), (40, 600), fx.warning_banner())
    b = present(find_band(page, "bottom"))
    assert (b["how"], b["cut"], b["box"]) == ("gap", 852, [0, 852, 600, page.height]), "the nearest gutter wins"


@budget(load="pure")
@pytest.mark.parametrize(("gutter", "found"), [(60, False), (61, True)], ids=["at-the-limit", "one-px-over"])
def test_only_a_page_taller_than_the_limit_is_band_checked(gutter, found):
    """Shape 1.0 at 600 px, band_tolerance 0.5: a 900 px page (band + gutter + page) is not examined, 901 px is."""
    page = fx.stack(fx.warning_banner(), (gutter, 600), art(600))
    b = find_band(page, "top", aspect=1.0, cfg={**BAND, "band_tolerance": 0.5})
    assert (b is not None) is found, "only a page strictly taller than the limit is band-checked"


@budget(load="pure")
def test_a_nearer_later_gutter_replaces_an_earlier_one():
    """Gutters at 200-240 and 270-310, the naive top cut 300 in the second: the cut is 300, not 240."""
    page = fx.stack(fx.warning_banner(height=200), (40, 600), fx.blob(3, (600, 30)), (40, 600), art(842))
    b = present(find_band(page, "top"))
    assert (b["how"], b["cut"]) == ("gap", 300), "the later, nearer gutter wins"


@budget(load="pure")
def test_the_seam_nearest_the_naive_cut_wins():
    """No gutter, seams at 200 (banner / strip) and 240 (strip / art), naive cut 240: cut on the nearer seam."""
    page = fx.stack(fx.warning_banner(height=200), fx.webtoon_page((600, 40), seed=3), fx.webtoon_page((600, 852)))
    b = present(find_band(page, "top"))
    assert (b["how"], b["cut"]) == ("seam", 240), "the nearest seam wins"


@budget(load="pure")
def test_a_seam_band_of_exactly_band_seam_min_px_counts():
    """A 100 px banner straight under smooth art: a seam cut band_seam_min_px tall is a band."""
    b = present(find_band(fx.stack(fx.webtoon_page((600, 852)), fx.warning_banner(height=100)), "bottom"))
    assert (b["how"], b["cut"], b["height"]) == ("seam", 852, 100), "a seam band of band_seam_min_px counts"


def footer(x):
    """Draw a 2-line LHTranslation-style footer, its text at x."""
    b = Image.new("RGB", (600, 40), "white")
    b.paste(fx.credit((480, 30)), (x, 6))
    return b


def footer_page(x):
    """After Being Called a Hero: a footer under the last story page behind a 12 px gutter.

    960 x 1378 + 62 px, the line at another x per chapter: Ch 14 / Ch 21; here at 600 wide.
    """
    return fx.stack(fx.blob(1, (600, 852)), (12, 600), footer(x))


@budget(load="pure")
@pytest.mark.parametrize("x", [0, 60, 120])
def test_thin_footer_cut_on_the_gutter(x):
    """A 40 px footer under band_seam_min_px counts: it is cut on the gutter; nothing on top."""
    b = present(find_band(footer_page(x), "bottom"))
    assert (b["how"], b["where"]) == ("gap", "bottom"), "a thin footer is cut on its gutter"
    assert 852 <= b["cut"] <= 864, b  # on the gutter
    assert find_band(footer_page(x), "top") is None, "nothing on top"


@budget(load="pure")
@pytest.mark.parametrize("x", [60, 120])
def test_thin_footer_matched_wherever_its_text_sits(x):
    """The ink box signature: footers with the line at another x match (one cluster, not 44)."""
    b0, b = (present(find_band(footer_page(v), "bottom")) for v in (0, x))
    assert sig_matches(images.sig_from_str(b0["sig"]), b["sig"]), "the ink box signature ignores the text's x"


@budget(load="pure")
@pytest.mark.parametrize(("height", "want"), [(60, None), (240, "seam")], ids=["60-px", "240-px"])
def test_a_band_cut_on_a_seam_needs_band_seam_min_px(height, want):
    """Gunslinger Girl / Immortal Hounds: a seam cut under band_seam_min_px 100 is art or a scan line: never cut."""
    b = find_band(fx.stack(art(852, seed=2), fx.warning_banner(height=height)), "bottom")
    assert (b and b["how"]) == want, "a seam band is at least band_seam_min_px"


@budget(load="pure")
def test_find_band_uses_the_one_gap_row_classifier_unchanged():
    """A Thunder Scans style WARNING band over a rescaled page, cut on the gutter.

    The result is the one the bulk converter's find_band gave (pinned), and the gutter comes from strip.blank_rows.
    """
    page = fx.stack(fx.warning_banner(), (40, 600), fx.webtoon_page((600, 840), seed=1))
    with mock.patch.object(strip, "blank_rows", wraps=strip.blank_rows) as spy:
        b = find_band(page, "top")
    assert spy.call_count == 1, "the gutter rows come from the one classifier"
    assert b == {
        "where": "top",
        "cut": 268,
        "height": 268,
        "how": "gap",
        "sig": "80fe80ff81aa80ff|0.3730769230769231",
        "box": [0, 0, 600, 268],
    }, "the band is the bulk converter's"


# ---------------------------------------------------------------- ink box


@budget(load="pure")
@pytest.mark.parametrize(("delta", "want"), [(41, (10, 5, 11, 6)), (40, None)], ids=["41-off", "40-off"])
def test_ink_is_more_than_ink_delta_from_the_border_median(delta, want):
    """A white band with one pixel delta luma darker: ink only beyond INK_DELTA 40; the box is that pixel."""
    a = np.full((20, 50, 3), 255, np.uint8)
    a[5, 10] = 255 - delta
    assert page_units.ink_box(Image.fromarray(a)) == want, "ink is more than INK_DELTA off the border median"


@budget(load="pure")
def test_ink_box_on_a_dark_band():
    """The background is the border's median, dark here: a light pixel is the ink."""
    a = np.full((20, 50, 3), 20, np.uint8)
    a[12, 30] = 61
    assert page_units.ink_box(Image.fromarray(a)) == (30, 12, 31, 13), "ink is relative to the border tone"


@budget(load="pure")
def test_ink_box_spans_the_text():
    """A credit pasted at (100, 5) on a white band: the box lies within the pasted 300x30 credit."""
    b = Image.new("RGB", (600, 40), "white")
    b.paste(fx.credit((300, 30)), (100, 5))
    x0, y0, x1, y1 = present(page_units.ink_box(b))
    assert x0 >= 100, (x0, y0, x1, y1)
    assert x1 <= 400, (x0, y0, x1, y1)
    assert y0 >= 5, (x0, y0, x1, y1)
    assert y1 <= 35, (x0, y0, x1, y1)


@budget(load="pure")
def test_ink_box_of_a_plain_band_is_none():
    """No pixel off the background: no ink."""
    assert page_units.ink_box(Image.new("RGB", (600, 40), (200, 200, 200))) is None, "a plain band has no ink"


# ---------------------------------------------------------------- end-page size rule (page_candidates)

# Recorded page sizes (CBZ headers) of the pilot "Akuyaku Kizoku to shite Hitsuyou na Sore" originals and
# Gunslinger Girl; the pilot's series shape is 1723 / 1200.
AKUYAKU = [round(1723 / 1200, 3)]
STORY = (1200, 1723)
AK_CH8 = [STORY] * 29 + [(1200, 1726), (2133, 1277)]  # p31: Reset Scans patron page, wide
AK_CH12 = [STORY, (1200, 3418)] + [STORY] * 29 + [(1200, 3181)]  # p2 / p32: banded (band scan's pages)
AK_CH16 = [(1080, 1503)] * 2 + [STORY] * 23 + [(1080, 1551), (1080, 1536)]
AK_CH17 = [(1200, 1855), (1200, 1706)] + [STORY] * 36 + [(1200, 1855)]
AK_CH22 = [(512, 728)] + [STORY] * 32 + [(1200, 1855)]
GG_CH13 = [
    (800, h)
    for h in (
        1161,
        1172,
        1199,
        1124,
        1144,
        1136,
        1169,
        1177,
        1202,
        1166,
        1205,
        1192,
        1186,
        1134,
        1173,
        1136,
        1182,
        1147,
        1193,
        1121,
        1147,
        1129,
        1187,
        1159,
        1177,
        1121,
        1154,
        1130,
        1184,
        1222,
        1191,
        1130,
    )
]  # Gunslinger Girl ch13 (scanned volume)


def names(n):
    return [f"{i:03d}.jpg" for i in range(1, n + 1)]


def cands(sizes, aspects=AKUYAKU, pages=None, banded=(), joined=()):
    """Return page_candidates on a chapter's content pages, as 1-based page numbers of the download.

    banded and joined are download indexes.
    """
    content = strip.content_indexes(pages or names(len(sizes)))
    position = {i: k for k, i in enumerate(content)}
    found = page_units.page_candidates(
        [sizes[i] for i in content], aspects, {position[i] for i in banded}, {position[i] for i in joined}
    )
    return [(content[k] + 1, why) for k, why in found]


@budget(load="pure")
def test_other_width_pages_at_both_ends():
    """Akuyaku ch16: 1080-wide pages among 1200 -> p1, p2 (credit pages), p26 (another source's end page), p27."""
    assert cands(AK_CH16) == [(1, "width"), (2, "width"), (26, "width"), (27, "width")], "another width is listed"


@budget(load="pure")
def test_taller_signoffs_listed_volume_cover_inside_the_margin_not():
    """Akuyaku ch17: p1 / p39 Nerissa pages at 1855 listed; p2 (vol 3 cover, 1706: -1.0%) inside the 3% margin."""
    assert cands(AK_CH17) == [(1, "tall"), (39, "tall")], "taller sign-offs listed, a page inside the margin not"


@budget(load="pure")
def test_small_volume_cover_listed():
    """Akuyaku ch22: p1 vol 4 cover 512x728 (kept by default), p34 sign-off."""
    assert cands(AK_CH22) == [(1, "width"), (34, "tall")], "a small cover and a tall sign-off are listed"


@budget(load="pure")
def test_band_pages_excluded():
    """Akuyaku ch12: p2 (1200x3418) and p32 (1200x3181) carry Reset Scans bands: the band scan owns them."""
    assert cands(AK_CH12, banded={1, 31}) == [], "band pages are never size candidates"


@budget(load="pure")
def test_tall_pages_with_no_band_found_stay_listed():
    """The same pages when the band scan found nothing on them: still page items."""
    assert cands(AK_CH12) == [(2, "tall"), (32, "tall")], "a tall page with no band stays listed"


@budget(load="pure")
def test_wide_page_that_is_not_two_pages_is_listed():
    """P1: Akuyaku ch8 p31, the 2133x1277 Reset Scans patron page: 2 x its aspect is 1.20, not within 10% of 1.436."""
    assert cands(AK_CH8) == [(31, "width")], "a wide page that is no spread is listed"


@budget(load="pure")
def test_monsters_cant_clean_credits_page_is_no_spread():
    """P1: Monsters Can't Clean Ch.8's 1073x598 credits page after 728x1032 pages (2 x 0.557 = 1.11 vs 1.42)."""
    assert cands([(728, 1032)] * 35 + [(1073, 598)], [round(1032 / 728, 3)]) == [(36, "width")], "no spread"


@budget(load="pure")
def test_spread_excluded():
    """Two story pages side by side (2400x1723 among 1200x1723): 2 x its aspect is the story pages' aspect."""
    assert cands([STORY] * 29 + [(2400, 1723)]) == [], "a spread is never listed"


@budget(load="pure")
def test_variable_scan_heights_use_the_chapter_range():
    """Gunslinger Girl ch13 (heights 1121-1205 in the middle): p30 (1222, +1.4% above max) is inside the 3% margin."""
    assert cands(GG_CH13, aspects=[1.45]) == [], "the middle pages' range, widened by 3%"


@budget(load="pure")
def test_page_aspect_margin_ignores_up_to_3_percent_and_flags_above_3_percent():
    """3% aspect margin: +-2.5% stays ignored, +-4% is flagged."""
    base = [(800, 1000)] * 7
    assert cands([*base, (800, 1025)], aspects=[1.25]) == [], "+2.5% is inside the 3% margin"
    assert cands([*base, (800, 975)], aspects=[1.25]) == [], "-2.5% is inside the 3% margin"
    assert cands([*base, (800, 1040)], aspects=[1.25]) == [(8, "tall")], "+4% is above the 3% margin"
    assert cands([*base, (800, 960)], aspects=[1.25]) == [(8, "short")], "-4% is below the 3% margin"


@budget(load="pure")
def test_cover_named_pages_and_joined_slices_never_listed():
    """An inserted 000_cover and a 1,500 + 100 slice at the end (Little Lord ch3) that slice repair joins."""
    sizes = [(700, 1000)] + [(1125, 1600)] * 6 + [(1125, 1500), (1125, 100)]
    assert cands(sizes, [1600 / 1125], ["000_cover.jpg", *names(8)], joined={7, 8}) == [], (
        "cover-named pages and joined slices are never listed"
    )


@budget(load="pure")
def test_a_joined_middle_slice_does_not_widen_the_middle_pages_range():
    """A 1,500 + 100 slice pair in the middle that slice repair joins.

    The 100 px sliver is no page size, so a short end page is still listed.
    """
    sizes = [(1125, 1600)] * 4 + [(1125, 1500), (1125, 100)] + [(1125, 1600)] * 4 + [(1125, 900)]
    assert cands(sizes, [1600 / 1125], joined={4, 5}) == [(11, "short")], "the sliver's aspect is left out"


@budget(load="pure")
def test_unjoined_sliver_is_listed():
    """P2: Outei Denka ondine Ch.10 p32, a 1350x877 credits page after 1350x1920 pages: a slice_pairs hit not joined."""
    sizes = [(1350, 1920)] * 31 + [(1350, 877)]
    assert strip.slice_pairs(sizes) == [31]
    assert cands(sizes, [round(1920 / 1350, 3)]) == [(32, "short")], "an unjoined sliver is listed"


@budget(load="pure")
def test_with_no_middle_page_the_chapter_shape_is_the_range():
    """1155 ch2900: 4 pages of 650 x 924 (1.422), all edge pages, series shape 1.332: none is 'tall'."""
    assert cands([(650, 924)] * 4, aspects=[1.332]) == [], "a short chapter of its own shape lists no page"


@budget(load="pure")
def test_a_one_page_chapter_is_measured_against_the_series_shape():
    """1155: a 1-page chapter of 900 x 1350 (1.5), series shape 1.332: no chapter to compare with, so 'tall'."""
    assert cands([(900, 1350)], aspects=[1.332]) == [(1, "tall")], "1 page has no chapter shape"


@budget(load="pure")
def test_a_chapter_of_cover_named_pages_only_has_no_candidates():
    """No content page: nothing to list."""
    assert cands([(700, 1000)], pages=["cover.jpg"]) == [], "no content page, no candidate"


# ---------------------------------------------------------------- same-size text end page

SIZE = (300, 426)


def text_credits_page(size=SIZE):
    """Draw a scanlator credits page the size of the story pages.

    As Liz, the Magical Tool Maker Art Lapsa Ch.18 026.webp: black text lines on white and one small coloured logo, no
    shading.
    """
    w, h = size
    a = np.full((h, w, 3), 255, np.uint8)
    for k, y in enumerate(range(h // 6, h - h // 6, h // 14)):
        a[y : y + h // 40, w // 8 + (k % 3) * w // 20 : w - w // 8] = 0
    a[h // 20 : h // 20 + w // 7, w // 2 - w // 14 : w // 2 + w // 14] = (220, 40, 160)
    return Image.fromarray(a)


def gray_story_page(seed, size=SIZE):
    """Draw a gray story page: screentone shading (mid-tones) and ink lines on white."""
    a = np.full((size[1], size[0]), 245, np.uint8)
    rng = np.random.default_rng(seed)
    for _ in range(4):
        x, y = int(rng.integers(0, size[0] - 120)), int(rng.integers(0, size[1] - 150))
        a[y : y + 150, x : x + 120] = int(rng.integers(90, 180))
    return Image.fromarray(a).convert("RGB")


def with_stamp(im):
    """Gray page with a small red stamp / coloured SFX."""
    a = np.asarray(im.convert("RGB")).copy()
    a[20:40, 20:60] = (210, 30, 30)
    return Image.fromarray(a)


def gray_tail(last):
    """text_features of a 10-page gray chapter's last 3 content pages: 2 gray story pages, then `last`."""
    tf = page_units.text_features
    return {7: tf(gray_story_page(1)), 8: tf(gray_story_page(2)), 9: last}


@budget(load="pure")
def test_colourful_text_page_closing_a_gray_chapter():
    """Liz, the Magical Tool Maker Art Lapsa Ch.18 026: a same-size credits page is the candidate."""
    texts = gray_tail(page_units.text_features(text_credits_page()))
    assert page_units.end_text_page([SIZE] * 10, texts) == 9, "a credits page closing a gray chapter"


@budget(load="pure")
def test_not_in_a_colour_chapter():
    """The other tail pages are coloured: no gray chapter, no candidate."""
    tf = page_units.text_features
    texts = {7: tf(fx.blob(1, SIZE)), 8: tf(fx.blob(2, SIZE)), 9: tf(text_credits_page())}
    assert page_units.end_text_page([SIZE] * 10, texts) is None, "only in a gray chapter"


@budget(load="pure")
def test_not_another_size():
    """A 300x520 last page is the size rule's, not this one's."""
    texts = gray_tail(page_units.text_features(text_credits_page()))
    assert page_units.end_text_page([SIZE] * 9 + [(300, 520)], texts) is None, "only a page of the modal size"


@budget(load="pure")
@pytest.mark.parametrize(
    "last",
    [lambda: with_stamp(gray_story_page(3)), lambda: text_credits_page().convert("L").convert("RGB")],
    ids=["shaded-story-page", "no-colour"],
)
def test_not_a_shaded_or_colourless_page(last):
    """A shaded story page with a stamp, or the credits page without its colour: no candidate."""
    texts = gray_tail(page_units.text_features(last()))
    assert page_units.end_text_page([SIZE] * 10, texts) is None, "mostly plain, little mid-tone, some colour"


@budget(load="pure")
def test_a_one_page_chapter_has_no_text_end_page():
    """Fewer than 2 content pages: no modal page to compare with."""
    texts = {0: page_units.text_features(text_credits_page())}
    assert page_units.end_text_page([SIZE], texts) is None, "no text end page under 2 pages"


@budget(load="pure")
@pytest.mark.parametrize(
    ("fill", "want"),
    [
        ((128, 128, 128), {"plain": 0.875, "mid": 0.125, "chroma": 0.0}),
        ((255, 0, 0), {"plain": 0.875, "mid": 0.0, "chroma": 0.125}),
    ],
    ids=["gray-block", "red-block"],
)
def test_text_features_shares(fill, want):
    """400x400 white page, a 100x200 block (1/8) away from the border: plain / mid-tone / coloured shares."""
    a = np.full((400, 400, 3), 255, np.uint8)
    a[100:300, 150:250] = fill
    assert page_units.text_features(Image.fromarray(a)) == pytest.approx(want), "shares of the page's pixels"


# ---------------------------------------------------------------- decide


def row(row_id, verdict, series_key="Series", decider="import", decided_at="2026-01-01T00:00:00+00:00") -> db.Row:
    return db_row(
        id=row_id,
        verdict=verdict,
        series_key=series_key,
        key=f"k{row_id}",
        decider=decider,
        decided_at=decided_at,
    )


def decider(rows) -> store.DecideUnit:
    """decide_unit over {(kind, key text): row}: exact keys stand in for the store's match rules."""
    return lambda kind, key: rows.get((kind, key))


def scan_of(tmp_path, ims, names=None, aspects=(ASPECT,)) -> page_units.PageScan:
    """scan() of a chapter of these page images, saved as PNG (a chapter that is not stitched)."""
    names = names or [f"{i:03d}.png" for i in range(1, len(ims) + 1)]
    paths = []
    for name, im in zip(names, ims, strict=True):
        paths.append(tmp_path / name)
        im.save(paths[-1])
    sc = page_units.scan(paths, names, [im.size for im in ims], [images.is_uniform(im) for im in ims], list(aspects))
    assert sc["split"] is False, "the chapter is not stitched"
    return sc


def edge(sc, page):
    return next(u for u in sc["edges"] if u["page"] == page)


def hand_scan(frame_on=None) -> page_units.PageScan:
    """Build a 6-page scan of same-size pages; page `frame_on` has a frame.

    Edges 0, 1, 3, 4, 5; no bands, no slices.
    """
    return {
        "layout": "pages",
        "split": False,
        "content": list(range(6)),
        "sizes": [[600, 852]] * 6,
        "edges": [{"page": i, "sig": f"s{i}", "frame": f"f{i}" if i == frame_on else None} for i in (0, 1, 3, 4, 5)],
        "white": [],
        "bands": {},
        "halves": [],
        "rows": {},
        "aspects": [ASPECT],
        "marks": [],
        "badge_keys": [],
        "badges": [],
        "badge_skipped": [],
    }


@budget(2.0, load="fs")
def test_an_edge_page_decided_junk_is_dropped(tmp_path):
    """The last page's signature decided junk: it is dropped; the other edge pages stay undecided units."""
    sc = scan_of(tmp_path, [art(seed=s) for s in range(6)])
    out = page_units.decide(sc, decider({("page", edge(sc, 5)["sig"]): row(1, "junk")}))
    assert out["edit"] == {"split": False, "split_pages": None, "drop_pages": [5], "bands": [], "join": []}, (
        "a junk page is dropped"
    )
    assert [u["page"] for u in out["undecided"]] == [0, 1, 2, 3, 4], "the first 3 and last 3 pages are edge units"


@budget(2.0, load="fs")
@pytest.mark.parametrize(("all_white", "want"), [(False, [0, 5]), (True, [])], ids=["white-ends", "every-page-white"])
def test_white_end_pages_are_dropped_unless_every_page_is_white(tmp_path, all_white, want):
    """White pages at either end are dropped with no decision; a chapter of white pages only keeps them all."""
    white = Image.new("RGB", (600, 852), "white")
    ims = [white] * 6 if all_white else [white] + [art(seed=s) for s in range(4)] + [white]
    out = page_units.decide(scan_of(tmp_path, ims), decider({}))
    assert out["edit"]["drop_pages"] == want, "white end pages go, unless that would drop every page"
    assert all(u["page"] not in want for u in out["undecided"]), "a dropped page is no unit"


@budget(load="pure")
@pytest.mark.parametrize("mode", ["RGB", "L", "RGBA"])
def test_is_white_reads_each_channels_minimum_in_every_page_mode(mode):
    """The pages it reads are RGB (or L / RGBA); each is read as RGB, 1 (min, max) per channel."""
    assert page_units.is_white(Image.new("RGB", (40, 40), (250, 250, 250)).convert(mode)), f"a white {mode} page"
    assert not page_units.is_white(Image.new("RGB", (40, 40), (200, 200, 200)).convert(mode)), f"a gray {mode} page"


def banded_chapter(tmp_path, on):
    """6 art pages, a WARNING band stacked over page `on` behind a gutter."""
    ims = [art(seed=s) for s in range(6)]
    ims[on] = fx.stack(fx.warning_banner(), (40, 600), art(840, seed=on))
    return scan_of(tmp_path, ims)


@budget(3.0, load="fs")
def test_a_junk_band_is_cropped_to_its_kept_box(tmp_path):
    """A band on middle page 2 decided junk: the page is kept from the cut to its bottom."""
    sc = banded_chapter(tmp_path, 2)
    (b,) = sc["bands"]["2"]
    out = page_units.decide(sc, decider({("band", b["sig"]): row(1, "junk")}))
    assert out["edit"]["bands"] == [{"page": 2, "box": [0, b["cut"], 600, 1120]}], "the band is cropped off"
    assert out["edit"]["drop_pages"] == [], "a banded page is cropped, not dropped"


@budget(3.0, load="fs")
def test_an_undecided_band_on_an_edge_page_offers_only_the_band_not_the_page(tmp_path):
    """A band on edge page 0 that no decision covers: a band unit only, not double-offered on the page."""
    sc = banded_chapter(tmp_path, 0)
    (b,) = sc["bands"]["0"]
    out = page_units.decide(sc, decider({}))
    (page,) = [u for u in out["undecided"] if u["page"] == 0 and u["kind"] != "band"]
    (band,) = [u for u in out["undecided"] if u["kind"] == "band"]
    assert page["reasons"] == [], "an undecided band does not double-offer its edge page"
    assert (band["page"], band["key"], band["where"], band["reasons"]) == (0, b["sig"], "top", ["band"]), (
        "the band itself is offered"
    )
    assert out["edit"]["bands"] == [], "an undecided band crops nothing"


@budget(3.0, load="fs")
def test_an_edge_page_whose_junk_bands_leave_too_little_is_still_offered_as_band(tmp_path):
    """When junk bands on an edge page would leave < band_min_px, the page stays whole and is offered as 'band'."""
    sc = banded_chapter(tmp_path, 0)
    (b,) = sc["bands"]["0"]
    bottom: page_units.Band = {
        "where": "bottom",
        "cut": b["cut"] + 5,
        "height": sc["sizes"][0][1] - (b["cut"] + 5),
        "how": "gap",
        "sig": b["sig"],
        "box": [0, b["cut"] + 5, sc["sizes"][0][0], sc["sizes"][0][1]],
    }
    sc["bands"]["0"] = [b, bottom]
    out = page_units.decide(sc, decider({("band", b["sig"]): row(1, "junk")}))
    (page,) = [u for u in out["undecided"] if u["page"] == 0 and u["kind"] != "band"]
    assert page["reasons"] == ["band"], "too_much still offers the parent edge page"
    assert out["edit"]["bands"] == [], "too_much leaves the page whole"


CARD = 400  # a scanlator card glued onto a page behind a 40 px gutter, then the whole cut into 2 equal halves


def halved(full):
    """Cut an image into 2 equal halves (the first 1 px taller when its height is odd)."""
    cut = (full.height + 1) // 2
    return [full.crop((0, 0, 600, cut)), full.crop((0, cut, 600, full.height))]


def halved_chapter(tmp_path, *, card=True):
    """6 content pages: a card on top of page 0 and under page 3, each halved (pairs 0-1 and 4-5), 2 art pages."""
    head = fx.stack(fx.warning_banner(height=CARD), (40, 600), art(seed=7)) if card else art(1292, seed=7)
    tail = fx.stack(art(seed=8), (40, 600), fx.warning_banner(height=CARD)) if card else art(1292, seed=8)
    return scan_of(tmp_path, [*halved(head), art(seed=2), art(seed=3), *halved(tail)])


def band_rows(sc):
    """{(kind, key): junk row} for every band of a scan."""
    return {("band", b["sig"]): row(n, "junk") for n, b in enumerate((b for bs in sc["bands"].values() for b in bs), 1)}


@budget(4.0, load="fs")
def test_a_halved_pair_is_band_scanned_stacked_at_its_outer_edge(tmp_path):
    """The head pair's card is a top band of its first half, the tail pair's a bottom band of its second; no other."""
    sc = halved_chapter(tmp_path)
    assert sc["halves"] == [[0, 1], [4, 5]], "both pairs gave a band"
    assert sorted(sc["bands"]) == ["0", "5"], "a band only at each pair's outer edge, on the half it lies in"
    ((top,), (bottom,)) = sc["bands"]["0"], sc["bands"]["5"]
    assert (top["where"], top["box"]) == ("top", [0, 0, 600, top["cut"]]), "the card on the first half"
    assert CARD <= top["cut"] <= CARD + 42, "cut at the card's gutter (its edge's sharpest row)"
    assert (bottom["where"], bottom["box"]) == ("bottom", [0, bottom["cut"], 600, 646]), "the card on the second half"
    assert 852 - 646 - 2 <= bottom["cut"] <= 852 + 40 - 646, "cut at the card's gutter, in the second half's rows"


@budget(4.0, load="fs")
def test_junk_halved_bands_are_cropped_and_each_pair_joined_once(tmp_path):
    """Junk cards: both halves cropped, each pair rejoined once (the cropped tail half is also a sliver)."""
    sc = halved_chapter(tmp_path)
    crops = {0: [0, sc["bands"]["0"][0]["cut"], 600, 646], 5: [0, 0, 600, sc["bands"]["5"][0]["cut"]]}
    alone = page_units.decide({**sc, "halves": []}, decider(band_rows(sc)))
    assert alone["edit"]["join"] == [[4, 5]], "precondition: slice repair joins the cropped tail half on its own"
    out = page_units.decide(sc, decider(band_rows(sc)))
    assert out["edit"]["bands"] == [{"page": i, "box": crops[i]} for i in (0, 5)], "the cards are cropped off"
    assert sorted(out["edit"]["join"]) == [[0, 1], [4, 5]], "each pair rejoined, once"
    assert out["undecided"] == [u for u in out["undecided"] if u["kind"] != "band"], "no band is left undecided"


@budget(4.0, load="fs")
def test_kept_halved_bands_still_rejoin_the_pair(tmp_path):
    """A kept card stays on its page; the pair is 1 image and is rejoined."""
    sc = halved_chapter(tmp_path)
    out = page_units.decide(sc, decider({k: row(1, "keep") for k in band_rows(sc)}))
    assert (out["edit"]["bands"], out["edit"]["join"]) == ([], [[0, 1], [4, 5]]), "joined, not cropped"


@budget(4.0, load="fs")
def test_a_dropped_half_is_not_joined(tmp_path):
    """A page junk on the first half drops it; its pair is not joined."""
    sc = halved_chapter(tmp_path)
    out = page_units.decide(sc, decider({("page", edge(sc, 0)["sig"]): row(1, "junk")}))
    assert out["edit"]["drop_pages"] == [0], "the half is dropped"
    assert out["edit"]["join"] == [[4, 5]], "only the other pair is joined"


@budget(4.0, load="fs")
def test_a_halved_pair_whose_band_is_unsignable_stays_2_pages(tmp_path):
    """An unsignable band could take no decision: the pair is not recorded, so it is not joined and stays offered."""
    with mock.patch.object(page_units.store, "unsignable", return_value=True):
        sc = halved_chapter(tmp_path)
    assert (sc["halves"], sc["bands"]) == ([], {}), "an unsignable band is no band: no pair"


@budget(4.0, load="fs")
def test_a_halved_pair_with_no_band_stays_2_pages(tmp_path):
    """Halves of 1 tall art image give no band: no pair is recorded or joined, and the halves keep their size reason."""
    head, tail = art(1292, seed=7), art(1292, seed=8)  # halved_chapter with no card and 1 middle page more
    sc = scan_of(tmp_path, [*halved(head), art(seed=2), art(seed=3), art(seed=4), *halved(tail)])
    assert (sc["halves"], sc["bands"]) == ([], {}), "no band, no pair"
    out = page_units.decide(sc, decider({}))
    assert out["edit"]["join"] == [], "nothing joined"
    assert {u["page"]: u["reasons"] for u in out["undecided"]}[0] == ["short"], "the half is still offered as today"


@budget(load="pure")
def test_a_stitched_chapter_is_only_split():
    """Pages 1.9 x the series shape: the scan says split, decoding nothing; the edit is split and nothing else."""
    sizes = [(600, round(600 * ASPECT * 1.9))] * 4
    sc = page_units.scan([Path("never-decoded.png")] * 4, names(4), sizes, [False] * 4, [ASPECT])
    assert sc == {
        "layout": "pages",
        "split": True,
        "pages": None,
        "marks": [],
        "badge_keys": [],
        "badges": [],
        "badge_skipped": [],
    }, "a stitched chapter has no page or logo units; it is cut per image"
    out = page_units.decide(sc, decider({}))
    assert out == {
        "edit": {"split": True, "split_pages": None, "drop_pages": [], "bands": [], "join": []},
        "undecided": [],
        "kept_problem": None,
    }, "a stitched chapter is only split"


@budget(load="pure")
@pytest.mark.parametrize(
    ("page", "frame", "dropped"),
    [
        (row(1, "keep"), row(2, "junk", ""), False),
        (row(1, "junk", ""), row(2, "keep"), False),
        (row(1, "keep", ""), row(2, "junk", ""), False),
        (row(1, "junk"), row(2, "keep", ""), True),
        (None, row(2, "junk", ""), True),
        (row(1, "keep"), row(2, "junk", decider="claude"), False),
        (
            row(1, "keep", decider="human"),
            row(2, "junk", decider="claude", decided_at="2026-02-01T00:00:00+00:00"),
            False,
        ),
    ],
    ids=[
        "series-page-keep",
        "series-frame-keep",
        "global-keep-first",
        "series-junk-beats-global-keep",
        "frame-only",
        "series-import-keep-beats-pipeline-junk",
        "pipeline-older-keep-first",
    ],
)
def test_the_page_and_frame_decision_ranking_first_decides(page, frame, dropped):
    """Page and frame decisions both apply in lookup order.

    The series' before global, keep before junk within a scope, whoever decided (A26).
    """
    rows = {("page", "s5"): page, ("frame", "f5"): frame}
    out = page_units.decide(hand_scan(frame_on=5), decider({k: v for k, v in rows.items() if v}))
    assert (5 in out["edit"]["drop_pages"]) is dropped, "the decision ranking first decides the page"


@budget(load="pure")
def test_on_a_tie_the_page_decision_wins():
    """A series junk page decision and a series junk frame decision rank alike: the page's row decides."""
    unit: page_units.EdgeUnit = {"page": 5, "sig": "s5", "frame": "f5"}
    rows = {("page", "s5"): row(1, "junk"), ("frame", "f5"): row(2, "junk")}
    assert present(page_units.page_decision(unit, decider(rows)))["id"] == 1, "the page's decision wins a tie"


@budget(load="pure")
def test_an_undecided_framed_page_is_offered_by_its_frame():
    """An undecided page with a frame is a frame unit; one without is a page unit."""
    out = page_units.decide(hand_scan(frame_on=5), decider({}))
    assert [(u["kind"], u["key"]) for u in out["undecided"]] == [
        ("page", "s0"),
        ("page", "s1"),
        ("page", "s3"),
        ("page", "s4"),
        ("frame", "f5"),
    ], "offered by its frame when it has one, else by the whole page"


@budget(3.0, load="fs")
def test_slice_joins_are_found_among_kept_pages(tmp_path):
    """A cover, a junk first page, then pages with a page cut into 700 + 152 px: the join names download indexes."""
    whole = fx.manga_page((600, 852), seed=9, noise=4)
    ims = (
        [art(seed=8)] + [art(seed=s) for s in range(4)] + [whole.crop((0, 0, 600, 700)), whole.crop((0, 700, 600, 852))]
    )
    ims.append(art(seed=7))
    sc = scan_of(tmp_path, ims, names=["000_cover.png", *names(len(ims) - 1)])
    out = page_units.decide(sc, decider({("page", edge(sc, 1)["sig"]): row(1, "junk")}))
    assert out["edit"]["drop_pages"] == [1], "the junk first page is dropped"
    assert out["edit"]["join"] == [[5, 6]], "the page and its sliver are joined, by download index"


def light_rows(h, row):
    """Return h rows of 400 px, each the given row of luma values (RGB)."""
    return Image.fromarray(np.repeat(np.tile(np.asarray(row, np.uint8), (h, 1))[..., None], 3, axis=2))


@budget(load="pure", seconds=0.5)
@pytest.mark.parametrize(
    ("row", "how"),
    [
        ([250] * 399 + [230], "seam"),
        ([250] * 399 + [231], "gap"),
        ([247, 253] * 200, "seam"),
        ([248, 252] * 200, "gap"),
    ],
    ids=["range-20", "range-19", "std-3", "std-2"],
)
def test_gutter_rows_have_std_under_3_and_range_under_20(row, how):
    page = fx.stack(fx.warning_banner(400, 160), light_rows(40, row), fx.manga_page((400, 568), seed=1, noise=3))
    b = present(page_units.find_band(page, 1.42, "top"))
    assert b["how"] == how, "at analysis width a near-white row is a gutter row only with std < 3 and range < 20"


@budget(2.0, load="fs")
@pytest.mark.parametrize("end_page", ["endpage_akuyaku_ch18_p37.jpg", "endpage_akuyaku_ch22_p34.jpg"])
def test_a_frame_decision_on_a_real_end_page_drops_it_in_later_chapters(tmp_path, end_page):
    """Akuyaku Kizoku ch17 / 18 / 22 end pages (real JPEGs): one template, other text.

    Their page signatures differ but their frames match. A frame decision on ch17's drops the end page of a later
    chapter, and only that page.
    """
    first = Image.open(fx.PAGE_FIX / "endpage_akuyaku_ch17_p39.jpg")
    later = Image.open(fx.PAGE_FIX / end_page)
    assert not images.matches(images.signature(first), images.signature(later)), "no page decision covers it"
    decided = frames.frame(first)
    story = [fx.manga_page((300, 464), seed=s, noise=3) for s in range(1, 9)]
    sc = scan_of(tmp_path, [*story, later.convert("RGB")], aspects=[464 / 300])

    def decide_unit(kind, key):
        return row(1, "junk") if kind == "frame" and frames.matches(frames.from_key(key), decided) else None

    out = page_units.decide(sc, decide_unit)
    assert out["edit"]["drop_pages"] == [8], out["edit"]


@budget(3.0, load="fs")
def test_an_undecided_band_on_a_middle_page_is_a_candidate_at_1_chapter(tmp_path):
    """D5.16: a band on middle page 2 that no decision covers is a unit with the per-chapter reason 'band'."""
    sc = banded_chapter(tmp_path, 2)
    (band,) = [u for u in page_units.decide(sc, decider({}))["undecided"] if u["kind"] == "band"]
    assert (band["page"], band["reasons"]) == (2, ["band"]), "offered by its own chapter, on any page"


BAND_SIG = images.sig_to_str(((0x0F0F0F0F0F0F0F0F,), 3.0))
TWO_SHAPES = [1.332, 1.422]  # series 1155's page shapes: whole chapters come in either


def two_shape_scan(page: tuple[int, int], rest: tuple[int, int], aspects=TWO_SHAPES) -> page_units.PageScan:
    """Build an 8-page scan: middle page 3 of size `page` with an undecided top band, the other pages `rest`."""
    w, h = page
    sizes = [list(rest)] * 8
    sizes[3] = [w, h]
    band: page_units.Band = {
        "where": "top",
        "cut": 90,
        "height": 90,
        "how": "gap",
        "sig": BAND_SIG,
        "box": [0, 0, w, 90],
    }
    return {
        "layout": "pages",
        "split": False,
        "content": list(range(8)),
        "sizes": sizes,
        "edges": [{"page": i, "sig": f"s{i}", "frame": None} for i in (0, 1, 5, 6, 7)],
        "white": [],
        "bands": {"3": [band]},
        "halves": [],
        "rows": {},
        "aspects": list(aspects),
        "marks": [],
        "badge_keys": [],
        "badges": [],
        "badge_skipped": [],
    }


def band_reasons(sc: page_units.PageScan, rows=None) -> list[list[str]]:
    return [u["reasons"] for u in page_units.decide(sc, decider(rows or {}))["undecided"] if u["kind"] == "band"]


@budget(load="pure")
def test_a_band_on_a_page_of_its_chapters_shape_is_offered_only_by_recurrence():
    """1155: a chapter of 650 x 924 pages (1.422) against series shape 1.332: every page is band-scanned.

    The band found on a page of the chapter's own shape (an art slice, unique to its page) keeps its unit, with no
    per-chapter reason: only recurrence offers it.
    """
    assert band_reasons(two_shape_scan((650, 924), (650, 924))) == [[]], "no per-chapter 'band' reason"


def credits_ending(sc: page_units.PageScan) -> page_units.PageScan:
    """Give a scan's tail edge pages text features: a gray chapter whose last page (7) is a credits page."""
    gray: page_units.TextFeatures = {"plain": 0.3, "mid": 0.3, "chroma": 0.0}
    credit_page: page_units.TextFeatures = {"plain": 0.9, "mid": 0.0, "chroma": 0.01}
    for u in sc["edges"]:
        if u["page"] in (5, 6, 7):
            u["text"] = credit_page if u["page"] == 7 else gray
    return sc


def page_reasons(sc: page_units.PageScan, page: int, rows=None) -> list[str]:
    (unit,) = [
        u for u in page_units.decide(sc, decider(rows or {}))["undecided"] if u["page"] == page and u["kind"] != "band"
    ]
    return unit["reasons"]


@budget(load="pure")
def test_a_page_of_its_chapters_shape_with_only_undecided_bands_is_judged_as_a_page():
    """Such a band offers nothing at 1 chapter, so its page is no band page: the page rules judge it.

    The band scan cut a gutter on last page 7, a credits page of the chapter's shape: the page is offered as 'text'.
    Once a decision covers its band, it is a band page again (not double-offered).
    """
    sc = two_shape_scan((650, 924), (650, 924))
    sc["bands"] = {"7": sc["bands"]["3"]}
    sc = credits_ending(sc)
    assert page_reasons(sc, 7) == ["text"], "judged as a page"
    assert page_reasons(sc, 7, {("band", BAND_SIG): row(1, "keep")}) == [], "a decided band keeps it a band page"


@budget(load="pure")
def test_a_junk_band_on_a_page_of_its_chapters_shape_is_still_cropped():
    """A decided junk band on such a page is cropped as before (credit strips inside 1.42 pages in 1155)."""
    out = page_units.decide(two_shape_scan((650, 924), (650, 924)), decider({("band", BAND_SIG): row(1, "junk")}))
    assert out["edit"]["bands"] == [{"page": 3, "box": [0, 90, 650, 924]}], "decisions apply as before"
    assert [u for u in out["undecided"] if u["kind"] == "band"] == [], "a decided band is no unit"


@budget(load="pure")
@pytest.mark.parametrize(
    ("page", "rest", "aspects"),
    [
        ((650, 1040), (650, 924), TWO_SHAPES),
        ((650, 924), (650, 866), TWO_SHAPES),
        ((600, 1000), (600, 852), [ASPECT]),
        ((1131, 1608), (650, 924), TWO_SHAPES),
        ((650, 900), (650, 924), TWO_SHAPES),
        ((650, 924), (650, 1300), TWO_SHAPES),
    ],
    ids=[
        "taller-than-its-chapter",
        "mixed-chapter",
        "one-shape-series",
        "another-width",
        "shorter-than-its-chapter",
        "no-chapter-shape",
    ],
)
def test_a_band_on_a_page_taller_than_its_chapters_shape_has_the_band_reason(page, rest, aspects):
    """A 1.6 page in a 1.422 chapter, a 1.422 page in a 1.332 chapter, a 1.667 page in a 1.42 series: 'band'.

    So is a page of the chapter's aspect at another width (a scanlator's 1131 x 1608 page among 650 x 924): a band
    page is no size candidate, so its band is what offers it; a page more than 1 % shorter than its chapter's shape
    (1.385 among 1.422); and any band of a chapter with no shape of its own (1 page-like page among strips).
    """
    assert band_reasons(two_shape_scan(page, rest, aspects)) == [["band"]], "offered by its own chapter"


@budget(3.0, load="fs")
def test_an_unsignable_band_is_no_band_and_its_edge_page_is_judged_as_a_page(tmp_path):
    """An unsignable band is no band, and its edge page is judged as a page.

    A band whose ink signs as a flat image: no decision could be written on it, so it is no unit, and its page is no
    band page: the edge-page size rule still offers the page.
    """
    sc = banded_chapter(tmp_path, 0)
    sc["bands"]["0"][0]["sig"] = images.sig_to_str(((0,), 2.5))
    out = page_units.decide(sc, decider({}))
    assert [u for u in out["undecided"] if u["kind"] == "band"] == [], "an unsignable band is no unit"
    (page,) = [u for u in out["undecided"] if u["page"] == 0]
    assert page["reasons"] == ["tall"], "its page is judged as a page"


@budget(3.0, load="fs")
def test_holds_band_reads_the_signable_bands_of_a_page(tmp_path):
    """A page holds a band when its scan lists a signable one; an unsignable band is no band."""
    sc = banded_chapter(tmp_path, 0)
    assert page_units.holds_band(sc, 0), "page 0 holds its band"
    assert not page_units.holds_band(sc, 1), "page 1 has no band"
    sc["bands"]["0"][0]["sig"] = images.sig_to_str(((0,), 2.5))
    assert not page_units.holds_band(sc, 0), "an unsignable band is no band"


# ---------------------------------------------------------------- agreement on page units (plan phase-10-6, step 2)

PAGE_KEY = images.sig_to_str(((0x0123456789ABCDEF,), ASPECT))
FRAME_KEY = frames.key_text(frames.Frame(np.full(frames.CELLS * 3, 100, np.uint8), ASPECT))


def stored(row_id, series_key, kind, verdict):
    """Return an active imported decision row on PAGE_KEY (page) or FRAME_KEY (frame)."""
    return db_row(
        id=row_id,
        series_key=series_key,
        kind=kind,
        key=PAGE_KEY if kind == "page" else FRAME_KEY,
        verdict=verdict,
        decider="import",
        decided_at="2026-01-01T00:00:00+00:00",
        chain=None,
        bundle=False,
    )


OTHER_SIG = images.sig_to_str(((0x00FF00FF00FF00FF,), 3.0))


def two_band_scan(h: int, top_cut: int, bottom_cut: int) -> page_units.PageScan:
    """two_shape_scan's 8 pages of 768 x 1092, page 3 768 x h with a top band (BAND_SIG) and a bottom band (OTHER_SIG).

    Its edge rows are noise (no page continues another), under every key slice repair may read.
    """
    sc = two_shape_scan((768, h), (768, 1092), [1092 / 768])
    noise = np.random.default_rng(0).integers(0, 256, (2, strip.SEAM_ROWS, 768), np.uint8)
    packed = [base64.b64encode(x.tobytes()).decode() for x in noise]
    crops = [[0, 0, 768, c] for c in (top_cut, bottom_cut)] + [[0, c, 768, h] for c in (top_cut, bottom_cut)]
    sc["rows"] = dict.fromkeys([*map(str, range(8)), *(f"3:{','.join(map(str, b))}" for b in crops)], packed)
    sc["bands"]["3"] = [
        {"where": "top", "cut": top_cut, "height": top_cut, "how": "gap", "sig": BAND_SIG, "box": [0, 0, 768, top_cut]},
        {
            "where": "bottom",
            "cut": bottom_cut,
            "height": h - bottom_cut,
            "how": "gap",
            "sig": OTHER_SIG,
            "box": [0, bottom_cut, 768, h],
        },
    ]
    return sc


@budget(load="pure")
@pytest.mark.parametrize(
    ("h", "cuts", "decided", "boxes", "crop"),
    [
        # 3740 p8: a story page over 2 ad pages, both bands new: the top band (the story and the ads' top) crosses the
        # bottom band's cut; each is shown in its own rows, the story alone and the ads but their top
        (2686, (1600, 1092), {}, {"top": [0, 0, 768, 1092], "bottom": [0, 1600, 768, 2686]}, None),
        # the bottom band (the ads) is junk: the top band shows the story page the crop keeps
        (2686, (1600, 1092), {OTHER_SIG: "junk"}, {"top": [0, 0, 768, 1092]}, [0, 0, 768, 1092]),
        # the mirror (2554 p0): the top band is junk, the bottom band shows the page under it
        (2686, (1600, 1092), {BAND_SIG: "junk"}, {"bottom": [0, 1600, 768, 2686]}, [0, 1600, 768, 2686]),
        # the other band is decided keep: nothing is cropped, the band still shows only its own rows
        (2686, (1600, 1092), {OTHER_SIG: "keep"}, {"top": [0, 0, 768, 1092]}, None),
        # the bands do not cross: each is shown whole
        (2400, (900, 1500), {}, {"top": [0, 0, 768, 900], "bottom": [0, 1500, 768, 2400]}, None),
    ],
    ids=["both-new", "bottom-junk", "top-junk", "beside-keep", "apart"],
)
def test_a_band_crossing_its_pages_other_band_is_shown_in_its_own_rows(h, cuts, decided, boxes, crop):
    """3740: a band crossing the other band's cut showed the story and the ads' top: junk on it cropped the story.

    The shared rows lie on the junk band's side, so each band is shown without them: the page alone, the junk alone.
    """
    rows = {("band", s): row(1, v) for s, v in decided.items()}
    out = page_units.decide(two_band_scan(h, *cuts), decider(rows))
    got = {u["where"]: u["box"] for u in out["undecided"] if u["kind"] == "band"}
    assert got == boxes, "an undecided band is shown in the rows the page's other band does not cover"
    want = [] if crop is None else [{"page": 3, "box": crop}]
    assert out["edit"]["bands"] == want, "the junk crop is as before"


def framed_scan() -> page_units.PageScan:
    """hand_scan with edge page 5 keyed by PAGE_KEY and FRAME_KEY, the other edge pages uniform (no key)."""
    sc = hand_scan()
    sc["edges"] = [{"page": u["page"], "sig": None, "frame": None} for u in sc["edges"][:-1]]
    sc["edges"].append({"page": 5, "sig": PAGE_KEY, "frame": FRAME_KEY})
    return sc


def lookup(rows):
    """Return series S's decide_unit over an index of rows, memoized as the junk stage's (with its memo)."""
    decisions = store.Decisions.of_rows(store.index_of(rows), "S", [])
    memo: junk_stage.Memo = {}

    def decide_unit(kind, text):
        memo[kind, text] = decisions.decide(kind, store.parse_key(kind, text))
        return memo[kind, text]

    return decide_unit, memo


@budget(load="pure")
def test_an_agreed_page_keep_beats_an_agreed_frame_junk_on_1_edge_page():
    rows = [stored(1, "A", "page", "keep"), stored(2, "B", "page", "keep")]
    rows += [stored(3, "A", "frame", "junk"), stored(4, "B", "frame", "junk")]
    decide_unit, _ = lookup(rows)
    got = present(page_units.page_decision(edge(framed_scan(), 5), decide_unit))
    assert (got["kind"], got["verdict"], store.agreeing(got)) == ("page", "keep", (1, 2)), "agreed keep ranks first"
    out = page_units.decide(framed_scan(), decide_unit)
    assert 5 not in out["edit"]["drop_pages"], "the page is kept"


@budget(load="pure")
@pytest.mark.parametrize(
    ("page", "want", "beaten"),
    [
        ("global junk", "frame of page 5 junk by decisions 3 4", "decisions 1"),
        ("agreed keep", "page of page 5 keep by decisions 1 2", "decisions 3 4"),
    ],
    ids=["frame-wins", "page-wins"],
)
def test_the_log_names_the_frame_decision_that_won_not_the_page_row_it_beat(page, want, beaten):
    """Both rows of an edge page are looked up; the log names only the one page_units.page_decision ranks first."""
    pages = [stored(1, "", "page", "junk")] if page == "global junk" else [stored(1, "A", "page", "keep")]
    pages += [] if page == "global junk" else [stored(2, "B", "page", "keep")]
    decide_unit, memo = lookup([*pages, stored(3, "A", "frame", "junk"), stored(4, "B", "frame", "junk")])
    sc = framed_scan()
    applied = chapter_scan.apply(sc, decide_unit)
    assert {("page", PAGE_KEY), ("frame", FRAME_KEY)} <= set(memo), "both of the page's rows were looked up"
    assert junk_stage.agreed_units(sc, applied, memo) == [want], f"only the winner is named, not {beaten}"


@budget(3.0, load="fs")
def test_the_log_names_an_agreed_band_and_logo_and_no_band_left_uncropped(tmp_path):
    sc = banded_chapter(tmp_path, 2)
    (b,) = sc["bands"]["2"]
    template = marks.Template(np.full((20, 40, 3), 200, np.uint8), np.ones((20, 40), bool)).key_text()
    sc["marks"] = [
        {
            "page": 3,
            "tight": [10, 10, 50, 30],
            "box": [0, 0, 60, 40],
            "fill": [0, 0, 0],
            "ring_frac": 1.0,
            "template": template,
        }
    ]
    rows = [
        db_row(
            id=i,
            series_key=s,
            kind=k,
            key=key,
            verdict="junk",
            decider="import",
            decided_at="2026-01-01T00:00:00+00:00",
            chain=None,
            bundle=False,
        )
        for i, s, k, key in (
            (1, "A", "band", b["sig"]),
            (2, "B", "band", b["sig"]),
            (3, "A", "logo", template),
            (4, "B", "logo", template),
        )
    ]
    decide_unit, memo = lookup(rows)
    applied = chapter_scan.apply(sc, decide_unit)
    assert applied.edit["bands"], "the agreed band is cropped off"
    got = junk_stage.agreed_units(sc, applied, memo)
    assert got == ["band on page 2 junk by decisions 1 2", "logo on page 3 junk by decisions 3 4"], got
    uncropped = applied._replace(edit={**applied.edit, "bands": []})  # as when its junk bands leave too little
    assert junk_stage.agreed_units(sc, uncropped, memo) == ["logo on page 3 junk by decisions 3 4"], (
        "a band its page keeps whole is not named as cropped"
    )


@budget(3.0, load="fs")
def test_a_frame_keep_does_not_suppress_band_cropping(tmp_path):
    """Keeping an edge page by its frame (or page keep beating frame junk) still applies its junk bands (10.30)."""
    sc = banded_chapter(tmp_path, 0)
    (b,) = sc["bands"]["0"]
    edge0 = next(u for u in sc["edges"] if u["page"] == 0)
    assert edge0["frame"] is not None, "banded edge page carries a frame"
    assert edge0["sig"] is not None
    out = page_units.decide(
        sc,
        decider({("frame", edge0["frame"]): row(1, "keep"), ("band", b["sig"]): row(2, "junk")}),
    )
    assert out["edit"]["drop_pages"] == [], "frame keep does not drop the page"
    assert out["edit"]["bands"] == [{"page": 0, "box": [0, b["cut"], sc["sizes"][0][0], sc["sizes"][0][1]]}], (
        "junk band is cropped off a page kept by its frame"
    )
    assert [u for u in out["undecided"] if u["page"] == 0] == [], (
        "decided frame and band leave page 0 with no undecided"
    )

    # A frame keep with an undecided band still offers the band unit.
    pending = page_units.decide(sc, decider({("frame", edge0["frame"]): row(1, "keep")}))
    assert [(u["kind"], u["page"], u["reasons"]) for u in pending["undecided"] if u["page"] == 0] == [
        ("band", 0, ["band"])
    ], "undecided band on a frame-kept page is still offered as a band candidate"

    # A page keep beating a frame junk likewise keeps the page and crops its junk band.
    beaten = page_units.decide(
        sc,
        decider(
            {
                ("page", edge0["sig"]): row(3, "keep"),
                ("frame", edge0["frame"]): row(4, "junk"),
                ("band", b["sig"]): row(2, "junk"),
            }
        ),
    )
    assert beaten["edit"]["drop_pages"] == [], "page keep beating frame junk keeps the page"
    assert beaten["edit"]["bands"] == [{"page": 0, "box": [0, b["cut"], sc["sizes"][0][0], sc["sizes"][0][1]]}], (
        "junk band is cropped when page keep beats frame junk"
    )

    # A frame junk that drops the page still skips bands on that page.
    dropped = page_units.decide(
        sc,
        decider({("frame", edge0["frame"]): row(5, "junk"), ("band", b["sig"]): row(2, "junk")}),
    )
    assert dropped["edit"]["drop_pages"] == [0], "frame junk drops the page"
    assert dropped["edit"]["bands"] == [], "bands on a dropped page are skipped"

    # Agreement logging reports agreed bands on pages kept by a frame (or page keep beating frame junk).
    agreed_rows = [
        db_row(
            id=i,
            series_key=s,
            kind=k,
            key=key,
            verdict=v,
            decider="human" if s == "S" else "import",
            decided_at="2026-01-01T00:00:00+00:00",
            chain=None,
            bundle=False,
        )
        for i, s, k, key, v in (
            (1, "S", "frame", edge0["frame"], "keep"),
            (2, "A", "band", b["sig"], "junk"),
            (3, "B", "band", b["sig"], "junk"),
        )
    ]
    decide_unit, memo = lookup(agreed_rows)
    applied = chapter_scan.apply(sc, decide_unit)
    assert memo[("frame", edge0["frame"])] is not None, "series frame keep matched page 0"
    assert junk_stage.agreed_units(sc, applied, memo) == ["band on page 0 junk by decisions 2 3"], (
        "agreed band cropped off a frame-kept page is logged"
    )


# ---------------------------------------------------------------- offered pages (junk offer)


def stitched_scan(tmp_path, offered=()) -> page_units.SplitScan:
    """scan() of a stitched chapter of 2 images (3 art pages each), the images `offered` made units by with_offers."""
    ims = [Image.fromarray(np.vstack([np.asarray(art(seed=3 * k + s)) for s in range(3)])) for k in range(2)]
    paths = []
    for i, im in enumerate(ims, 1):
        paths.append(tmp_path / f"{i:03d}.png")
        im.save(paths[-1])
    sc = page_units.scan(paths, [x.name for x in paths], [im.size for im in ims], [False, False], [ASPECT])
    assert sc["split"] is True, "the chapter is stitched"
    assert sc["pages"] is None, "the chapter is stitched"
    return cast(
        "page_units.SplitScan",
        page_units.with_offers(sc, paths, [0, 1], [False, False], page_units.PageOffers(offered)),
    )


STITCHED_EDIT = {"split": True, "split_pages": None, "drop_pages": [], "bands": [], "join": []}  # today's edit


@budget(2.0, load="fs")
def test_a_stitched_chapter_with_no_offer_is_scanned_and_decided_as_before(tmp_path):
    sc = stitched_scan(tmp_path)
    assert sc == {
        "layout": "pages",
        "split": True,
        "pages": None,
        "marks": [],
        "badge_keys": [],
        "badges": [],
        "badge_skipped": [],
    }, "no offer: the scan as it was"
    assert page_units.decide(sc, decider({})) == {"edit": STITCHED_EDIT, "undecided": [], "kept_problem": None}, (
        "the edit as it was"
    )
    assert chapter_scan.seen_units(sc) == [], "nothing seen"


@budget(2.0, load="fs")
def test_an_offered_image_of_a_stitched_chapter_is_a_page_unit_and_a_junk_decision_drops_it(tmp_path):
    sc = stitched_scan(tmp_path, {0})
    (unit,) = page_units.scan_edges(sc)
    assert (unit["page"], unit.get("offered"), unit["frame"]) == (0, True, None), "the image is an offered unit"
    assert unit["sig"], "it is keyed by its whole-image signature"
    out = page_units.decide(sc, decider({}))
    assert out["edit"] == STITCHED_EDIT, "undecided, nothing is dropped"
    assert out["undecided"] == [
        {"kind": "page", "key": unit["sig"], "page": 0, "reasons": [page_units.OFFERED], "offered": True}
    ], "undecided, it is a page candidate with the offered reason"
    dropped = page_units.decide(sc, decider({("page", unit["sig"]): row(1, "junk")}))
    assert dropped == {"edit": {**STITCHED_EDIT, "drop_pages": [0]}, "undecided": [], "kept_problem": None}, (
        "junk: the image is dropped"
    )
    assert chapter_scan.seen_units(sc) == [("page", unit["sig"])], "the offered image is recorded as seen"
    assert chapter_scan.offer_problems(sc, ["001.png", "002.png"], [0], {}) == [], "the offer is a unit"


@budget(2.0, load="fs")
def test_an_offer_off_a_stitched_chapter_s_content_is_named_not_raised(tmp_path):
    sc = stitched_scan(tmp_path, {5})
    assert "offers" not in sc, "an offer on no content image makes no unit"
    assert chapter_scan.offer_problems(sc, ["001.png", "002.png"], [5], {}) == ["page 5: out of range (0..1)"]


@budget(load="pure")
def test_a_re_sliced_scan_takes_no_offer():
    sc: page_units.SplitScan = {
        "layout": "pages",
        "split": True,
        "pages": 4,
        "marks": [],
        "badge_keys": [],
        "badges": [],
        "badge_skipped": [],
    }
    out = page_units.with_offers(sc, [], [0, 1, 2], [False] * 3, page_units.PageOffers({0}))
    assert out == sc, "a re-sliced scan is returned as it is"
    assert chapter_scan.offer_problems(sc, ["001.png", "002.png", "003.png"], [0], {}) == [
        f"page 0: {chapter_scan.SPLIT}"
    ], "its images are not pages"


def offered_scan(tmp_path, offered) -> page_units.PageScan:
    """scan_of 8 art pages (edge pages 0, 1, 5, 6, 7) with the pages `offered` made units by with_offers."""
    ims = [art(seed=s) for s in range(8)]
    sc = scan_of(tmp_path, ims)
    paths = [tmp_path / f"{i:03d}.png" for i in range(1, 9)]
    out = page_units.with_offers(sc, paths, sc["content"], [False] * 8, page_units.PageOffers(offered))
    assert out["split"] is False, "the chapter is not split"
    return out


@budget(2.0, load="fs")
def test_an_offered_middle_page_is_a_page_unit_offered_by_its_signature(tmp_path):
    sc = offered_scan(tmp_path, {4})
    assert [u["page"] for u in sc["edges"]] == [0, 1, 2, 3, 4, 5, 6, 7], (
        "the offered middle page joins the edge and reserve units, in order"
    )
    unit = edge(sc, 4)
    assert unit.get("offered") is True, "it is marked offered"
    assert unit["sig"], "it is keyed by its signature"
    (got,) = [u for u in page_units.decide(sc, decider({}))["undecided"] if u["page"] == 4]
    assert got == {"kind": "page", "key": unit["sig"], "page": 4, "reasons": [page_units.OFFERED], "offered": True}, (
        "undecided, it is a page unit with the offered reason"
    )


@budget(2.0, load="fs")
def test_a_page_junk_decision_drops_an_offered_middle_page(tmp_path):
    sc = offered_scan(tmp_path, {3})
    out = page_units.decide(sc, decider({("page", edge(sc, 3)["sig"]): row(1, "junk")}))
    assert out["edit"]["drop_pages"] == [3], "a page decision decides an offered page wherever it sits"


@budget(2.0, load="fs")
def test_an_offered_page_has_no_frame_so_no_frame_decision_decides_it(tmp_path):
    """A frame keep on an edge page's frame keeps it; offered, the page holds no frame key (and no frame sighting)."""
    ims = [art(seed=s) for s in range(8)]
    sc = scan_of(tmp_path, ims)
    edge(sc, 7)["frame"] = "frame-of-7"  # decider matches exact keys: any text stands in for a frame key
    keep = decider({("frame", "frame-of-7"): row(1, "keep")})
    assert present(page_units.page_decision(edge(sc, 7), keep))["verdict"] == "keep", "the frame keep decides it"
    paths = [tmp_path / f"{i:03d}.png" for i in range(1, 9)]
    offered = page_units.with_offers(sc, paths, sc["content"], [False] * 8, page_units.PageOffers({7}))
    assert offered["split"] is False, "the chapter is not split"
    assert edge(offered, 7)["frame"] is None, "an offered page holds no frame key"
    assert page_units.page_decision(edge(offered, 7), keep) is None, "no frame decision decides an offered page"
    undecided = {u["page"]: u["kind"] for u in page_units.decide(offered, decider({}))["undecided"]}
    assert undecided[7] == "page", "an offered page is offered by its signature"


@budget(2.0, load="fs")
def test_offer_problems_name_each_offer_the_scan_cannot_apply(tmp_path):
    sc = offered_scan(tmp_path, {3, 4})
    edge(sc, 4)["sig"] = None  # as a uniform page's
    labels = ["000_cover.png", *names(7)]
    got = chapter_scan.offer_problems(sc, labels, [0, 3, 4, 9], {})
    assert got == [
        "page 0: a cover page, never junk-checked",
        "page 4: uniform: no decision can be written on it",
        "page 9: out of range (0..7)",
    ], "each offer that is no signable unit is named; a unit is none"
    strip_scan = cast("chapter_scan.Scan", {"layout": "strip"})  # only its layout is read
    assert chapter_scan.offer_problems(strip_scan, labels, [3], {}) == [
        "page 3: the chapter is a strip (junk cut cuts strips)"
    ], "a strip chapter has no page units"


# ---------------------------------------------------------------- deterministic band rules (auto_rules)


@budget(2.0, load="fs")
def test_band_auto_rules_crop_credit_band_suppress_art_band_and_obey_series_keep(tmp_path):
    words: ocr.WordLists = {"keywords": ["discord"], "weak": [], "paired": [], "suppress": ["yen press"]}
    band_arr = np.full((120, 400, 3), 255, dtype=np.uint8)
    band_arr[35:43, 80:320] = 0
    band_arr[55:63, 110:290] = 0
    band_arr[75:83, 140:260] = 0
    page_with_band = Image.new("RGB", (400, 720), "white")
    page_with_band.paste(fx.manga_page((400, 560), seed=1), (0, 0))
    page_with_band.paste(Image.fromarray(band_arr), (0, 600))
    ims = [fx.manga_page((400, 560), seed=i) for i in range(4)] + [page_with_band]
    paths = []
    for i, im in enumerate(ims):
        p = tmp_path / f"{i:03d}.png"
        im.save(p)
        paths.append(p)
    sc = page_units.scan(paths, [p.name for p in paths], [im.size for im in ims], [False] * len(ims), [560 / 400])
    page_units.attach_page_ocr(sc, paths, lambda b_ims: ["Join our Discord!" for _ in b_ims])
    assert sc["split"] is False
    assert "4" in sc["bands"]
    sig = sc["bands"]["4"][0]["sig"]

    # 1. Undecided credit band -> cropped automatically
    out = page_units.decide(sc, decider({}), words=words)
    assert [b["page"] for b in out["edit"]["bands"]] == [4]
    assert not [u for u in out["undecided"] if u["kind"] == "band"]

    # 2. Series keep ALWAYS beats band-ocr-junk
    kept = page_units.decide(sc, decider({("band", sig): row(1, "keep")}), words=words)
    assert kept["edit"]["bands"] == []

    # 3. Art-slice band (no kw, seam_ink > 0.30) -> suppressed (reasons == [], recurrence-only)
    sc["bands"]["4"][0]["meta"] = {
        "plain_frac": 0.40,
        "seam_ink": 0.45,
        "max_seam_ink": 0.60,
        "ocr_text": "",
        "qr_urls": [],
    }
    sup = page_units.decide(sc, decider({}), words=words)
    assert sup["edit"]["bands"] == []
    band_u = [u for u in sup["undecided"] if u["kind"] == "band"]
    assert len(band_u) == 1
    assert band_u[0]["reasons"] == []


CROP_SIG = "8f3c5a1e9b2d4c6a|0.15"  # a signable band signature (decider matches exact keys)
CROP_OPEN_SIG = "1b2c3d4e5f6a7b8c|0.15"


def band_at(size, where, cut, sig=CROP_SIG) -> page_units.Band:
    w, h = size
    box = [0, 0, w, cut] if where == "top" else [0, cut, w, h]
    return {"where": where, "cut": cut, "height": box[3] - box[1], "how": "gap", "sig": sig, "box": box}


def cropped_scan(sizes, bands, edges=(0, 1, 3, 4, 5)) -> page_units.PageScan:
    """Pages of these sizes (default 1200x1723), {page: [(where, cut, sig)]} bands, these edge pages."""
    return {
        "layout": "pages",
        "split": False,
        "content": list(range(len(sizes))),
        "sizes": [list(z) for z in sizes],
        "edges": [{"page": i, "sig": f"s{i}", "frame": None} for i in edges],
        "white": [],
        "bands": {str(i): [band_at(sizes[i], *b) for b in bs] for i, bs in bands.items()},
        "halves": [],
        "rows": {},
        "aspects": [1.436],
        "marks": [],
        "badge_keys": [],
        "badges": [],
        "badge_skipped": [],
    }


STORY = (1200, 1723)


def reasons_of(sc) -> dict[int, list[str]]:
    """{page: reasons} of the undecided page units, CROP_SIG bands decided junk."""
    out = page_units.decide(sc, decider({("band", CROP_SIG): row(1, "junk")}))
    return {u["page"]: u["reasons"] for u in out["undecided"] if u["kind"] != "band"}


@budget(load="pure")
@pytest.mark.parametrize(
    ("page0", "cut", "want"),
    [((709, 1259), 182, ["width"]), ((1200, 2400), 400, ["tall"]), ((1200, 2223), 500, [])],
    ids=["another-width", "another-aspect", "the-middle-size"],
)
def test_an_edge_page_cropped_by_junk_bands_is_judged_by_its_crops_size(page0, cut, want):
    """A band crop does not hide an ad page from the size rule: the size its crop leaves is judged (SPEC Candidates)."""
    sc = cropped_scan([page0, *[STORY] * 5], {0: [("top", cut)]})
    assert reasons_of(sc)[0] == want, "the crop's size decides the size reason"


@budget(load="pure")
def test_a_cropped_edge_page_with_an_undecided_band_is_offered_by_its_band_alone():
    """1 band junk and cropped, 1 undecided: the page stays a band page, not double-offered by its size."""
    sc = cropped_scan([(709, 2400), *[STORY] * 5], {0: [("top", 182), ("bottom", 2000, CROP_OPEN_SIG)]})
    out = page_units.decide(sc, decider({("band", CROP_SIG): row(1, "junk")}))
    assert out["edit"]["bands"] == [{"page": 0, "box": [0, 182, 709, 2400]}], "the junk band is cropped"
    assert reasons_of(sc)[0] == [], "the page holds no size reason"
    assert [u["page"] for u in out["undecided"] if u["kind"] == "band"] == [0], "its undecided band is offered"


@budget(load="pure")
@pytest.mark.parametrize("offered", [False, True], ids=["middle", "offered-middle"])
def test_a_cropped_middle_page_sets_no_range_even_when_offered(offered):
    """A middle page cropped to another aspect stays out of the middle range, a person's offer of it too (junk offer).

    With no middle page left, the chapter's shape over the uncropped pages sets the range: edge page 0 of the crop's
    aspect is offered.
    """
    sizes = [(1200, 1500), STORY, (1200, 1800), *[STORY] * 3]
    sc = cropped_scan(sizes, {2: [("top", 300)]}, edges=(0, 1, 2, 3, 4, 5) if offered else (0, 1, 3, 4, 5))
    got = reasons_of(sc)
    assert got[0] == ["short"], "no banded middle page sets the range; the chapter's shape does"
    assert all(got[i] == [] for i in (1, 3, 4, 5)), "the story edge pages are not offered"


@budget(load="pure")
def test_the_chapters_shape_is_read_from_uncropped_pages():
    """2 ad pages cropped to 1.0 among 2 story pages: the crops do not make the story pages another shape."""
    ad = (1200, 2200)
    sc = cropped_scan([ad, STORY, STORY, ad], {0: [("top", 1000)], 3: [("top", 1000)]}, edges=(0, 1, 2, 3))
    got = reasons_of(sc)
    assert (got[0], got[3]) == (["short"], ["short"]), "the cropped ad pages are another shape"
    assert (got[1], got[2]) == ([], []), "the story pages keep the series shape"


@budget(load="pure")
def test_a_cropped_last_page_stays_out_of_the_end_text_rule():
    """A last page with a junk band cropped (a crop of the middle size) is not a credits page by its text features."""
    credit: page_units.TextFeatures = {"plain": 0.9, "mid": 0.01, "chroma": 0.02}
    gray: page_units.TextFeatures = {"plain": 0.5, "mid": 0.3, "chroma": 0.0}
    sc = cropped_scan([*[STORY] * 5, (1200, 1753)], {5: [("top", 30)]})
    for u in sc["edges"]:
        if u["page"] >= 3:
            u["text"] = credit if u["page"] == 5 else gray
    assert reasons_of(sc)[5] == [], "a banded last page is never offered by its text"
    del sc["bands"]["5"]
    sc["sizes"][5] = list(STORY)
    assert reasons_of(sc)[5] == ["text"], "the same page unbanded is a credits page"


@budget(2.0, load="fs")
def test_dropping_every_content_page_refuses_the_page_edit(tmp_path):
    """A page edit dropping every content page (cover-named pages excluded) is refused at junk."""
    ims = [art(seed=1), art(seed=2)]
    sc = scan_of(tmp_path, ims)
    sigs = [edge(sc, 0)["sig"], edge(sc, 1)["sig"]]
    one_dropped = page_units.decide(sc, decider({("page", sigs[0]): row(1, "junk")}))
    assert one_dropped["kept_problem"] is None, "leaving 1 content page is not refused"
    both_junk = decider({("page", sigs[0]): row(1, "junk"), ("page", sigs[1]): row(2, "junk")})
    all_dropped = page_units.decide(sc, both_junk)
    assert all_dropped["kept_problem"] == plan.DROPS_EVERY_PAGE, "dropping every content page is refused"
    applied = chapter_scan.apply(sc, both_junk)
    assert applied.problem == plan.DROPS_EVERY_PAGE, "chapter_scan.apply surfaces the all-pages refusal"

    cover_dir = tmp_path / "with-cover"
    cover_dir.mkdir()
    paths = [cover_dir / "000_cover.png", cover_dir / "001.png"]
    for p, im in zip(paths, ims, strict=True):
        im.save(p)
    cover_sc = page_units.scan(paths, [p.name for p in paths], [im.size for im in ims], [False, False], [ASPECT])
    assert cover_sc["split"] is False, "1 content page with cover is unsplit"
    content_sig = edge(cover_sc, 1)["sig"]
    cover_only = page_units.decide(cover_sc, decider({("page", content_sig): row(3, "junk")}))
    assert cover_only["kept_problem"] == plan.DROPS_EVERY_PAGE, "a cover-named page does not count as a content page"


@budget(2.0, load="fs")
def test_dropping_every_content_image_of_a_stitched_chapter_refuses_the_edit(tmp_path):
    """A stitched split edit whose drops cover every content image (cover-named excluded) is refused at junk."""
    sc = stitched_scan(tmp_path, {0, 1})
    u0, u1 = page_units.scan_edges(sc)
    one_dropped = page_units.decide(sc, decider({("page", u0["sig"]): row(1, "junk")}))
    assert one_dropped["kept_problem"] is None, "dropping 1 of 2 stitched images keeps the other"
    both_junk = decider({("page", u0["sig"]): row(1, "junk"), ("page", u1["sig"]): row(2, "junk")})
    all_dropped = page_units.decide(sc, both_junk)
    assert all_dropped["kept_problem"] == plan.DROPS_EVERY_PAGE, "dropping every stitched image is refused"
    applied = chapter_scan.apply(sc, both_junk)
    assert applied.problem == plan.DROPS_EVERY_PAGE, "chapter_scan.apply surfaces the split all-pages refusal"

    cover_dir = tmp_path / "stitched-cover"
    cover_dir.mkdir()
    stitched_im = Image.fromarray(np.vstack([np.asarray(art(seed=10 + s)) for s in range(3)]))
    cover_im = art(seed=99)
    paths = [cover_dir / "000_cover.png", cover_dir / "001.png"]
    cover_im.save(paths[0])
    stitched_im.save(paths[1])
    raw = page_units.scan(paths, [p.name for p in paths], [cover_im.size, stitched_im.size], [False, False], [ASPECT])
    assert raw["split"] is True, "the single tall content image is stitched"
    offered = cast(
        "page_units.SplitScan",
        page_units.with_offers(raw, paths, [1], [False, False], page_units.PageOffers({1})),
    )
    (only_unit,) = page_units.scan_edges(offered)
    cover_only = page_units.decide(offered, decider({("page", only_unit["sig"]): row(3, "junk")}))
    assert cover_only["kept_problem"] == plan.DROPS_EVERY_PAGE, "a cover-named page does not save a stitched chapter"


# ---------------------------------------------------------------- band-kept exemption & reserve head pages


@budget(load="pure")
def test_band_kept_off_size_edge_page_is_judged_by_page_candidates():
    """An edge page whose bands are all decided keep is still judged by page_candidates at its uncropped size."""
    sc = cropped_scan([(1200, 2223), *[STORY] * 5], {0: [("top", 500)]})
    out = page_units.decide(sc, decider({("band", CROP_SIG): row(1, "keep")}))
    reasons = {u["page"]: u["reasons"] for u in out["undecided"] if u["kind"] != "band"}
    assert out["edit"]["bands"] == [], "kept band is not cropped"
    assert reasons[0] == ["tall"], "band-kept tall edge page is no longer exempt from page_candidates"


@budget(load="pure")
def test_band_art_keep_suppressed_off_size_edge_page_is_judged_by_page_candidates():
    """An off-size edge page whose band is suppressed by band-art-keep (reasons == []) is still judged by size."""
    sc = cropped_scan([(1200, 2223), *[STORY] * 5], {0: [("top", 500)]})
    sc["bands"]["0"][0]["meta"] = {
        "plain_frac": 0.40,
        "seam_ink": 0.45,
        "max_seam_ink": 0.60,
        "ocr_text": "",
        "qr_urls": [],
    }
    words = ocr.word_lists({"keywords": ["discord"], "weak": [], "paired": [], "suppress": []})
    out = page_units.decide(sc, decider({}), words=words)
    page_reasons = {u["page"]: u["reasons"] for u in out["undecided"] if u["kind"] != "band"}
    band_reasons = [u["reasons"] for u in out["undecided"] if u["kind"] == "band"]
    assert band_reasons == [[]], "band-art-keep suppresses the band unit to recurrence-only"
    assert page_reasons[0] == ["tall"], "suppressed band does not exempt its tall edge page from page_candidates"


@budget(2.0, load="fs")
def test_reserve_head_pages_stay_inactive_until_leading_drop_and_skip_frame_and_seen(tmp_path):
    """Positions 3 and 4 sit in edges marked reserve with frame=None, absent from seen_units, activating on p0 drop."""
    ims = [art(seed=i + 1) for i in range(9)]
    ims[3] = fx.manga_page((450, 852), seed=99, noise=3)  # narrower p3 so activation surfaces a "width" reason
    sc = scan_of(tmp_path, ims)
    by_page = {u["page"]: u for u in sc["edges"]}
    assert set(by_page) == {0, 1, 2, 3, 4, 6, 7, 8}, "edges holds the 3-page head, reserve positions 3 and 4, the tail"
    assert by_page[3].get("reserve") is True, "p3 is a reserve unit"
    assert by_page[3]["frame"] is None, "p3 reserve unit has no frame key"
    assert by_page[4].get("reserve") is True, "p4 is a reserve unit"
    assert by_page[4]["frame"] is None, "p4 reserve unit has no frame key"
    seen_keys = {k for _, k in chapter_scan.seen_units(sc)}
    assert by_page[3]["sig"] not in seen_keys, "reserve p3 skips junk_seen"
    assert by_page[4]["sig"] not in seen_keys, "reserve p4 skips junk_seen"

    idle = page_units.decide(sc, decider({}))
    assert {u["page"] for u in idle["undecided"]} == {0, 1, 2, 6, 7, 8}, "no drop leaves reserve pages inactive"

    p0_junk = decider({("page", by_page[0]["sig"]): row(1, "junk")})
    after_p0 = page_units.decide(sc, p0_junk)
    assert after_p0["edit"]["drop_pages"] == [0]
    undec = {u["page"]: u["reasons"] for u in after_p0["undecided"]}
    assert set(undec) == {1, 2, 3, 6, 7, 8}, "dropping p0 activates p3 while p4 stays inactive"
    assert undec[3] == ["width"], "activated reserve p3 is judged by page_candidates"

    both_junk = decider({("page", by_page[0]["sig"]): row(1, "junk"), ("page", by_page[3]["sig"]): row(2, "junk")})
    after_p0_p3 = page_units.decide(sc, both_junk)
    assert after_p0_p3["edit"]["drop_pages"] == [0, 3], "activated reserve p3 can be dropped by page decisions"
    assert {u["page"] for u in after_p0_p3["undecided"]} == {1, 2, 4, 6, 7, 8}, "dropping p3 cascades to activate p4"


@budget(2.0, load="fs")
def test_keeping_p0_and_dropping_p1_activates_reserve_p3(tmp_path):
    """When p0 is kept and p1 is dropped, p3 shifts into published page 3 and activates."""
    ims = [art(seed=i + 1) for i in range(8)]
    sc = scan_of(tmp_path, ims)
    by_page = {u["page"]: u for u in sc["edges"]}
    out = page_units.decide(
        sc, decider({("page", by_page[0]["sig"]): row(1, "keep"), ("page", by_page[1]["sig"]): row(2, "junk")})
    )
    assert out["edit"]["drop_pages"] == [1]
    assert {u["page"] for u in out["undecided"]} == {2, 3, 5, 6, 7}, "p3 activates so 3 head pages stand"


@budget(2.0, load="fs")
def test_dropping_p0_and_p1_with_white_end_cascade_activates_p2_and_p3(tmp_path):
    """White-end drops and page-decision drops iterate to a fixed point over p0..p3."""
    white = Image.new("RGB", (600, 852), (255, 255, 255))
    ims = [white, art(seed=2), white, art(seed=4), art(seed=5), art(seed=6), art(seed=7), art(seed=8)]
    sc = scan_of(tmp_path, ims)
    by_page = {u["page"]: u for u in sc["edges"]}
    out = page_units.decide(
        sc, decider({("page", by_page[1]["sig"]): row(1, "junk"), ("page", by_page[3]["sig"]): row(2, "junk")})
    )
    assert out["edit"]["drop_pages"] == [0, 1, 2, 3], "p0 white, p1 junk, p2 white, p3 junk all drop in 1 decide"


@budget(2.0, load="fs")
@pytest.mark.parametrize("n_pages", [1, 2, 3, 4, 5, 6], ids=lambda n: f"{n}p")
def test_short_chapters_never_duplicate_tail_pages_as_reserve(tmp_path, n_pages):
    """Chapters with 1..6 content pages never emit duplicate edge entries or mark tail pages as reserve."""
    ims = [art(seed=i + 1) for i in range(n_pages)]
    sc = scan_of(tmp_path, ims)
    pages = [u["page"] for u in sc["edges"]]
    assert len(pages) == len(set(pages)), f"duplicate edge pages for {n_pages}-page chapter: {pages}"
    edge_set = set(strip.edge_indexes(n_pages))
    reserves = [u["page"] for u in sc["edges"] if u.get("reserve")]
    assert set(reserves).isdisjoint(edge_set), f"tail/edge pages must never be marked reserve: {reserves}"


@budget(load="pure")
def test_short_chapter_modal_width_ignores_dropped_wide_head_pages():
    """Dropping 2 wide credit pages on a 4-page chapter computes modal width from surviving story pages."""
    wide = (1200, 1723)
    story = (800, 1148)
    sc = cropped_scan([wide, wide, story, story], {}, edges=(0, 1, 2, 3))
    out = page_units.decide(sc, decider({("page", "s0"): row(1, "junk"), ("page", "s1"): row(2, "junk")}))
    assert out["edit"]["drop_pages"] == [0, 1]
    reasons = {u["page"]: u["reasons"] for u in out["undecided"]}
    assert reasons == {2: [], 3: []}, "surviving story pages are not falsely tagged 'width'"


@budget(2.0, load="fs")
def test_with_offers_on_reserve_page_clears_reserve_without_duplicating(tmp_path):
    """Offering reserve page 3 via junk offer clears reserve, keeps 1 unit (offered=True, frame=None), always active."""
    ims = [art(seed=i + 1) for i in range(8)]
    paths = [tmp_path / f"{i:03d}.png" for i in range(len(ims))]
    for p, im in zip(paths, ims, strict=True):
        im.save(p)
    sc = page_units.scan(paths, [p.name for p in paths], [im.size for im in ims], [False] * len(ims), [ASPECT])
    assert sc["split"] is False
    assert any(u["page"] == 3 and u.get("reserve") for u in sc["edges"]), "p3 starts as a reserve unit"
    offered = page_units.with_offers(sc, paths, sc["content"], [False] * len(ims), page_units.PageOffers({3}))
    assert offered["split"] is False
    p2_units = [u for u in offered["edges"] if u["page"] == 3]
    assert len(p2_units) == 1, "no duplicate edge unit when offering a reserve page"
    assert p2_units[0].get("offered") is True
    assert p2_units[0]["frame"] is None
    assert not p2_units[0].get("reserve"), "offered page is always active, never reserve"
    out = page_units.decide(offered, decider({}))
    p2_undec = [u for u in out["undecided"] if u["page"] == 3]
    assert len(p2_undec) == 1
    assert page_units.OFFERED in p2_undec[0]["reasons"]


@budget(load="pure")
def test_agreed_pages_omits_unactivated_reserve_pages():
    """_agreed_pages skips unactivated reserve units and logs activated reserve units decided by agreement."""
    sc = cropped_scan([STORY] * 8, {}, edges=(0, 1, 2, 3, 5, 6, 7))
    sc["edges"][3]["reserve"] = True
    ag_p2 = db_row(
        id=42,
        kind="page",
        verdict="keep",
        decider=store.AGREEMENT,
        decided_at="2026-01-01T00:00:00+00:00",
        series_key="Other",
        agreeing=(42, 43),
    )
    ag_p0 = db_row(
        id=10,
        kind="page",
        verdict="junk",
        decider=store.AGREEMENT,
        decided_at="2026-01-01T00:00:00+00:00",
        series_key="Other",
        agreeing=(10, 11),
    )
    idle_edit: plan.ChapterEdit = {
        "split": False,
        "split_pages": None,
        "drop_pages": [],
        "bands": [],
        "join": [],
        "strip_removed": [],
        "blank": [],
    }
    idle_applied = chapter_scan.Applied(idle_edit, [], [], None, [])
    assert junk_stage.agreed_units(sc, idle_applied, {("page", "s3"): ag_p2}) == [], "inactive reserve p3 is not logged"
    active_edit: plan.ChapterEdit = {**idle_edit, "drop_pages": [0]}
    active_applied = chapter_scan.Applied(active_edit, [], [], None, [])
    got = junk_stage.agreed_units(sc, active_applied, {("page", "s0"): ag_p0, ("page", "s3"): ag_p2})
    assert any("page 3" in line for line in got), f"activated reserve p3 must be logged: {got}"


@budget(load="pure")
def test_legacy_scan_without_reserve_or_edge_ocr_decides_unchanged():
    """Guard: historical PageScan dicts lacking reserve flags and edge_ocr decide without error."""
    sc = cropped_scan([(709, 1259), *[STORY] * 5], {})
    out = page_units.decide(sc, decider({}))
    reasons = {u["page"]: u["reasons"] for u in out["undecided"]}
    assert reasons[0] == ["width"]
    assert reasons[1] == []


# ---------------------------------------------------------------- edge-page OCR & head keyword trigger


def _words() -> ocr.WordLists:
    return ocr.word_lists(
        {
            "keywords": ["discord", "translat*", "read on", "next chapter preview", ".com", ".io"],
            "weak": [".com", ".io"],
            "paired": [],
            "suppress": ["official english"],
        }
    )


def _select_page_reasons(out: page_units.PageDecision, words: ocr.WordLists) -> dict[int, list[str]]:
    """Run candidates.text_reason over undecided page/frame units (pure stand-in without DB recurrence)."""
    got: dict[int, list[str]] = {}
    for u in out["undecided"]:
        if u["kind"] not in ("page", "frame"):
            continue
        reasons = list(u["reasons"])
        if (h := u.get("ocr_height")) is not None and (txt := u.get("ocr_text")):
            why = candidates.text_reason(txt, h, words)
            if why is not None:
                reasons.append(why)
        got[u["page"]] = reasons
    return got


@budget(load="pure")
def test_head_page_ocr_keyword_offers_candidate_with_text_for_page_and_frame():
    """Same-size head page and frame units with OCR keywords get text_reason and text, without auto-drop."""
    sc = cropped_scan([STORY] * 6, {}, edges=(0, 1, 3, 4, 5))
    sc["edges"][1]["frame"] = "frame-p1"
    sc["edge_ocr"] = {"0": "Translations on Art Lapsa", "1": "Join our Discord server"}
    out = page_units.decide(sc, decider({}), words=_words())
    assert out["edit"]["drop_pages"] == [], "page OCR never triggers a deterministic auto-drop"
    by_page = {u["page"]: u for u in out["undecided"] if u["kind"] in ("page", "frame")}
    assert by_page[0]["kind"] == "page"
    assert by_page[0].get("text") == "Translations on Art Lapsa"
    assert by_page[0].get("ocr_height") == STORY[1]
    assert by_page[1]["kind"] == "frame"
    assert by_page[1].get("text") == "Join our Discord server"
    assert by_page[1].get("ocr_height") == STORY[1]
    reasons = _select_page_reasons(out, _words())
    assert any("translat*" in r for r in reasons[0]), reasons[0]
    assert any("discord" in r for r in reasons[1]), reasons[1]


@budget(load="pure")
def test_band_cropped_credit_page_uses_kept_crop_ocr_and_clean_crop_stays_clean():
    """Band-cropped head page reads OCR from its kept crop box, not the removed credit band."""
    sc = cropped_scan([(1200, 2223), *[STORY] * 5], {0: [("top", 500)]})
    # Uncropped held the removed band's Discord text; kept crop box [0,500,1200,2223] is clean story art
    sc["edge_ocr"] = {"0": "Join our Discord!", "0:0,500,1200,2223": "Chapter 1 begins"}
    clean_out = page_units.decide(sc, decider({("band", CROP_SIG): row(1, "junk")}), words=_words())
    assert _select_page_reasons(clean_out, _words())[0] == [], "removed band text does not flag a clean story crop"

    # Now the kept crop itself still contains credit text (e.g. truncated SirenScans page)
    sc["edge_ocr"]["0:0,500,1200,2223"] = "Read on our Discord"
    dirty_out = page_units.decide(sc, decider({("band", CROP_SIG): row(1, "junk")}), words=_words())
    dirty_u = next(u for u in dirty_out["undecided"] if u["page"] == 0 and u["kind"] != "band")
    assert dirty_u.get("ocr_height") == 2223 - 500
    assert any("discord" in r for r in _select_page_reasons(dirty_out, _words())[0])


@budget(load="pure")
def test_band_kept_and_suppressed_head_pages_use_uncropped_ocr():
    """Band-kept and band-art-keep head pages read uncropped edge_ocr and emit ocr_height."""
    sc = cropped_scan([STORY] * 6, {0: [("top", 100)]})
    sc["edge_ocr"] = {"0": "Join our Discord"}
    kept = page_units.decide(sc, decider({("band", CROP_SIG): row(1, "keep")}), words=_words())
    assert any("discord" in r for r in _select_page_reasons(kept, _words())[0])

    sc["bands"]["0"][0]["meta"] = {
        "plain_frac": 0.40,
        "seam_ink": 0.45,
        "max_seam_ink": 0.60,
        "ocr_text": "",
        "qr_urls": [],
    }
    sup = page_units.decide(sc, decider({}), words=_words())
    assert any("discord" in r for r in _select_page_reasons(sup, _words())[0])


@budget(load="pure")
def test_activated_reserve_head_and_tail_pages_both_trigger_ocr_keywords():
    """Activated reserve p2 and tail p7 both get text, ocr_text, ocr_height and trigger OCR keywords."""
    sc = cropped_scan([STORY] * 8, {}, edges=(0, 1, 2, 5, 6, 7))
    sc["edges"][2]["reserve"] = True
    sc["edge_ocr"] = {"2": "Translations by Group", "7": "Join our Discord"}
    out = page_units.decide(sc, decider({("page", "s0"): row(1, "junk")}), words=_words())
    by_page = {u["page"]: u for u in out["undecided"] if u["kind"] == "page"}
    assert by_page[2].get("text") == "Translations by Group"
    assert by_page[2].get("ocr_text") == "Translations by Group"
    assert by_page[2].get("ocr_height") == STORY[1]
    assert by_page[7].get("text") == "Join our Discord"
    assert by_page[7].get("ocr_text") == "Join our Discord"
    assert by_page[7].get("ocr_height") == STORY[1]
    reasons = _select_page_reasons(out, _words())
    assert any("translat*" in r for r in reasons[2])
    assert any("discord" in r for r in reasons[7])


@budget(load="pure")
def test_band_cropped_tail_page_uses_kept_crop_ocr_and_clean_crop_stays_clean():
    """Band-cropped tail page reads OCR from its kept crop box so a removed bottom credit band does not flag it."""
    sc = cropped_scan([*[STORY] * 5, (1200, 2223)], {5: [("bottom", 1723)]}, edges=(0, 1, 3, 4, 5))
    sc["edge_ocr"] = {"5": "Join our Discord!", "5:0,0,1200,1723": ""}
    empty_out = page_units.decide(sc, decider({("band", CROP_SIG): row(1, "junk")}), words=_words())
    empty_u = next(u for u in empty_out["undecided"] if u["page"] == 5 and u["kind"] != "band")
    assert empty_u.get("text") == "Join our Discord!", "uncropped text stays for Claude/ML parity"
    assert "ocr_text" not in empty_u, "empty kept crop omits ocr_text"
    assert "ocr_height" not in empty_u, "empty kept crop omits ocr_height"
    assert _select_page_reasons(empty_out, _words())[5] == []

    sc["edge_ocr"]["5:0,0,1200,1723"] = "To be continued"
    clean_out = page_units.decide(sc, decider({("band", CROP_SIG): row(1, "junk")}), words=_words())
    assert _select_page_reasons(clean_out, _words())[5] == [], "removed tail band text does not flag a clean crop"

    sc["edge_ocr"]["5:0,0,1200,1723"] = "Next Chapter Preview"
    dirty_out = page_units.decide(sc, decider({("band", CROP_SIG): row(1, "junk")}), words=_words())
    dirty_u = next(u for u in dirty_out["undecided"] if u["page"] == 5 and u["kind"] != "band")
    assert dirty_u.get("text") == "Join our Discord!"
    assert dirty_u.get("ocr_text") == "Next Chapter Preview"
    assert dirty_u.get("ocr_height") == 1723
    assert any("next chapter preview" in r for r in _select_page_reasons(dirty_out, _words())[5])


@budget(load="pure")
def test_head_page_ocr_weak_domain_ignored_on_full_page():
    """Guard: story page > 800 px tall carrying only weak domains (.com / .io) produces 0 OCR reason."""
    sc = cropped_scan([STORY] * 6, {}, edges=(0, 1, 3, 4, 5))
    sc["edge_ocr"] = {"0": "artlapsa.com likemanga.io"}
    out = page_units.decide(sc, decider({}), words=_words())
    assert _select_page_reasons(out, _words())[0] == []


@budget(load="pure")
def test_joined_sliver_under_800px_skips_edge_ocr_trigger():
    """Guard: joined halved/sliver head or tail pages <= 800 px carrying a weak domain get no ocr_height trigger."""
    sc = cropped_scan([(600, 500), (600, 500), STORY, STORY, (600, 500), (600, 500)], {}, edges=(0, 1, 3, 4, 5))
    sc["halves"] = [[0, 1], [4, 5]]
    sc["edge_ocr"] = {"0": "likemanga.io", "1": "artlapsa.com", "4": "likemanga.io", "5": "artlapsa.com"}
    out = page_units.decide(sc, decider({}), words=_words())
    by_page = {u["page"]: u for u in out["undecided"] if u["kind"] == "page"}
    for p in (0, 1, 4, 5):
        assert "ocr_height" not in by_page[p], f"joined page {p} skips edge OCR trigger"
        assert "partner" not in by_page[p], f"a halved pair's page {p} is no slice-repair pair: no partner"
        assert _select_page_reasons(out, _words())[p] == []


@budget(load="pure")
def test_band_unit_carries_meta_ocr_text_for_claude_and_ml():
    """An undecided band copies its scan-time meta.ocr_text onto BandUnit['text'] with 0 extra OCR calls."""
    sc = cropped_scan([(1200, 2223), *[STORY] * 5], {0: [("top", 500)]})
    sc["bands"]["0"][0]["meta"] = {
        "plain_frac": 0.50,
        "seam_ink": 0.10,
        "max_seam_ink": 0.15,
        "ocr_text": "Visit ExampleScans",
        "qr_urls": [],
    }
    out = page_units.decide(sc, decider({}))
    (band_u,) = [u for u in out["undecided"] if u["kind"] == "band"]
    assert band_u.get("text") == "Visit ExampleScans"


@budget(load="pure")
def test_short_chapter_shape_ignores_dropped_different_aspect_head_pages():
    """Dropping 2 head pages of another page-like aspect does not skew chapter_shape onto surviving story pages."""
    sc = cropped_scan([(800, 1400), (800, 1400), (800, 1120), (800, 1120)], {}, edges=(0, 1, 2, 3))
    sc["aspects"] = [1.4]
    out = page_units.decide(sc, decider({("page", "s0"): row(1, "junk"), ("page", "s1"): row(2, "junk")}))
    assert out["edit"]["drop_pages"] == [0, 1]
    reasons = {u["page"]: u["reasons"] for u in out["undecided"]}
    assert reasons == {2: [], 3: []}, "surviving story pages keep the series shape instead of being tagged 'short'"


@budget(2.0, load="fs")
def test_attach_page_ocr_round_trip_on_banded_page_matches_decide_keys_and_uncropped_text(tmp_path):
    """Real attach_page_ocr -> decide round-trip: text matches uncropped unit.png while ocr_text reads kept crop."""
    band_page = fx.stack(fx.warning_banner(), (40, 600), art(840))
    ims = [band_page, art(seed=2), art(seed=3), art(seed=4), art(seed=5), art(seed=6)]
    paths = [tmp_path / f"{i:03d}.png" for i in range(len(ims))]
    for p, im in zip(paths, ims, strict=True):
        im.save(p)
    sc = page_units.scan(paths, [p.name for p in paths], [im.size for im in ims], [False] * len(ims), [ASPECT])
    assert sc["split"] is False
    assert "0" in sc["bands"]

    def fake_ocr(batch):
        # Differentiate band crop, full page 0, and cropped page 0 by height
        return [f"h={im.height}" for im in batch]

    page_units.attach_page_ocr(sc, paths, fake_ocr)
    band = sc["bands"]["0"][0]
    out = page_units.decide(sc, decider({("band", band["sig"]): row(1, "junk")}), words=_words())
    (p0,) = [u for u in out["undecided"] if u["page"] == 0 and u["kind"] != "band"]
    kept_h = band_page.height - band["cut"]
    assert p0.get("text") == f"h={band_page.height}", "PageUnit['text'] matches uncropped unit.png for ML/Claude"
    assert p0.get("ocr_text") == f"h={kept_h}", "PageUnit['ocr_text'] matches the kept crop box produced by scan"
    assert p0.get("ocr_height") == kept_h


@budget(2.0, load="fs")
def test_attach_page_ocr_maps_ocr_error_to_runtime_error_naming_band_or_page(tmp_path):
    """OcrError inside attach_page_ocr raises RuntimeError naming the failing band or edge page."""
    band_page = fx.stack(fx.warning_banner(), (40, 600), art(840))
    ims = [band_page, art(seed=2), art(seed=3), art(seed=4)]
    paths = [tmp_path / f"{i:03d}.png" for i in range(len(ims))]
    for p, im in zip(paths, ims, strict=True):
        im.save(p)
    sc = page_units.scan(paths, [p.name for p in paths], [im.size for im in ims], [False] * len(ims), [ASPECT])
    assert sc["split"] is False

    def fail_band(_batch):
        raise ocr.OcrError(0, RuntimeError("bad band"))

    with pytest.raises(RuntimeError, match="OCR of page 0 top band failed: RuntimeError: bad band"):
        page_units.attach_page_ocr(sc, paths, fail_band)

    def fail_edge(_batch):
        raise ocr.OcrError(1, RuntimeError("bad edge"))

    with pytest.raises(RuntimeError, match="OCR of edge page 0 failed: RuntimeError: bad edge"):
        page_units.attach_page_ocr(sc, paths, fail_edge)


@budget(2.0, load="fs")
def test_attach_page_ocr_reads_framed_page_even_when_page_signature_is_unsignable(tmp_path):
    """An edge page with a content frame and unsignable page signature still gets edge_ocr text."""
    p = tmp_path / "000.png"
    art(seed=1).save(p)
    uniform_sig = images.sig_to_str(images.signature(Image.new("RGB", (600, 852), (128, 128, 128))))
    sc = cropped_scan([(600, 852)], {}, edges=(0,))
    sc["edges"][0]["sig"] = uniform_sig
    sc["edges"][0]["frame"] = "framed-border-key"
    page_units.attach_page_ocr(sc, [p], lambda batch: ["Framed Credits" for _ in batch])
    assert sc.get("edge_ocr") == {"0": "Framed Credits"}


@budget(2.0, load="fs")
def test_attach_page_clip_and_decide_exclude_framed_cropped_offered_and_share_decode_cache(tmp_path, monkeypatch):
    """CLIP scan embeds uncropped non-framed edge/reserve pages via 1 cache; decide gates clip strictly."""
    band_page = fx.stack(fx.warning_banner(), (40, 600), art(840))
    ims = [band_page, art(seed=2), art(seed=3), art(seed=4), art(seed=5), art(seed=6)]
    paths = [tmp_path / f"{i:03d}.png" for i in range(len(ims))]
    for p, im in zip(paths, ims, strict=True):
        im.save(p)
    sc = page_units.scan(paths, [p.name for p in paths], [im.size for im in ims], [False] * len(ims), [ASPECT])
    assert sc["split"] is False
    # Set explicit frame/offered flags: page 1 framed, page 4 offered, pages 0/2/5 unframed
    for u in sc["edges"]:
        if u["page"] == 1:
            u["frame"] = "fake-frame-key"
        elif u["page"] == 4:
            u["frame"] = None
            u["offered"] = True
        else:
            u["frame"] = None

    opens: list[Path] = []
    real_open = page_units.images.open_image

    def counted_open(path: Path) -> tuple[Image.Image, bool]:
        opens.append(path)
        return real_open(path)

    monkeypatch.setattr(page_units.images, "open_image", counted_open)
    embed_heights: list[int] = []
    embed = page_units.ml_scorer.ClipEmbed(
        "c" * 64,
        lambda batch: [embed_heights.append(im.height) or f"clip-{i}" for i, im in enumerate(batch)],
    )
    page_units.attach_page_ocr(sc, paths, lambda batch: ["" for _ in batch], embed=embed)
    assert sc.get("clip_sha") == "c" * 64
    edge_clip = sc.get("edge_clip") or {}
    assert "0" in edge_clip
    assert "2" in edge_clip
    assert "5" in edge_clip
    assert "1" not in edge_clip, "framed edge page is excluded from edge_clip"
    assert "4" not in edge_clip, "offered edge page is excluded from edge_clip"
    assert len(opens) == len(set(opens)), "attach_page_ocr + embed reuses 1 _OnePage cache (no double decode)"
    assert embed_heights[0] == band_page.height, "edge_clip embeds uncropped whole page (unit.png parity)"

    # Decide with page 0's band marked junk (band.crops[0]): page 0 must NOT carry clip (uncropped parity)
    band = sc["bands"]["0"][0]
    out = page_units.decide(sc, decider({("band", band["sig"]): row(1, "junk")}), words=_words())
    by_page = {u["page"]: u for u in out["undecided"] if u["kind"] != "band"}
    assert "clip" not in by_page[0], "band-cropped page excluded from semantic CLIP trigger"
    assert "clip" not in by_page[1], "framed page excluded from semantic CLIP trigger"
    assert "clip" not in by_page[4], "offered page excluded from semantic CLIP trigger"
    assert "clip" in by_page[2], "the 3rd head page is active and carries its clip"
    assert by_page[5].get("clip") == edge_clip["5"], "active unframed uncropped edge page carries clip"

    # Standalone attach_page_clip on an all-uniform scan still stamps clip_sha + empty edge_clip
    sc_empty = cropped_scan([(600, 852)], {}, edges=(0,))
    sc_empty["edges"][0]["sig"] = None
    page_units.attach_page_clip(sc_empty, [paths[1]], page_units.ml_scorer.ClipEmbed("d" * 64, lambda _b: []))
    assert sc_empty.get("clip_sha") == "d" * 64
    assert sc_empty.get("edge_clip") == {}


# ---------------------------------------------------------------- joined edge pages (plan joined-edge-junk)


def sliced_head_scan(tmp_path, ocr_text=None) -> page_units.PageScan:
    """Scan a chapter whose first page arrives cut into 700 + 152 px (a page and its sliver), then 6 whole pages.

    ocr_text: the first image's edge OCR text, else none.
    """
    whole = fx.manga_page((600, 852), seed=9, noise=4)
    ims = [whole.crop((0, 0, 600, 700)), whole.crop((0, 700, 600, 852)), *[art(seed=s) for s in range(6)]]
    sc = scan_of(tmp_path, ims)
    if ocr_text is not None:
        sc["edge_ocr"] = {"0": ocr_text}
    return sc


@budget(2.0, load="fs")
def test_a_joined_head_page_reads_its_ocr_and_names_its_partner(tmp_path):
    """Series 510 Ch.5: a credit card cut in 2 images is joined, yet its OCR keyword still gives it a reason."""
    sc = sliced_head_scan(tmp_path, "Enjoy more exclusive translations on Art Lapsa")
    out = page_units.decide(sc, decider({}), words=_words())
    assert out["edit"]["join"] == [[0, 1]], "precondition: slice repair joins the page and its sliver"
    by_page = {u["page"]: u for u in out["undecided"] if u["kind"] in ("page", "frame")}
    assert by_page[0].get("partner") == 1, "a page of a slice-repair pair names the other page"
    assert by_page[1].get("partner") == 0, "the sliver names its page"
    assert any("translat*" in r for r in _select_page_reasons(out, _words())[0]), "joined pages read their OCR"


@budget(2.0, load="fs")
def test_a_dropped_half_leaves_its_partner_unjoined(tmp_path):
    """Once the junk half is dropped the sliver is no longer joined: no partner, and its own size reason applies."""
    sc = sliced_head_scan(tmp_path)
    out = page_units.decide(sc, decider({("page", edge(sc, 0)["sig"]): row(1, "junk")}), words=_words())
    assert out["edit"]["join"] == [], "a dropped half is not joined"
    sliver = next(u for u in out["undecided"] if u["page"] == 1)
    assert "partner" not in sliver, "an unjoined page names no partner"
    assert sliver["reasons"], "the lone sliver is offered by its own size"


def sliced(whole, at):
    """Cut a page image into 2 at row `at`: the page and its sliver."""
    return [whole.crop((0, 0, whole.width, at)), whole.crop((0, at, whole.width, whole.height))]


def cover_halves(seed=9):
    """Cut a page into 700 + 152 px: the page and its sliver, which slice repair joins into 1 real page."""
    whole = fx.manga_page((600, 852), seed=seed, noise=4)
    return [whole.crop((0, 0, 600, 700)), whole.crop((0, 700, 600, 852))]


@budget(2.0, load="fs")
def test_the_head_window_counts_a_sliced_page_as_1_real_page(tmp_path):
    """Series 510 Ch.2: a TL page, a cover in 2 images, then a card: the card is the 3rd real page, active at once."""
    narrow = fx.manga_page((450, 852), seed=98, noise=3)  # the card: another width, so a size reason shows it active
    sc = scan_of(tmp_path, [art(seed=1), *cover_halves(), narrow, *[art(seed=s) for s in range(10, 16)]])
    assert page_units.scan_groups(sc)[:3] == [[0], [1, 2], [3]], "the cover's 2 images are 1 real page"
    assert sc.get("real_pages") is True, "the scan marks that it chose its edges by real page"
    assert edge(sc, 3).get("reserve") is True, "the 3rd real page is a reserve unit (no frame key, no sightings)"
    out = page_units.decide(sc, decider({}))
    undec = {u["page"]: u["reasons"] for u in out["undecided"]}
    assert undec[3] == ["width"], "the card is active with no decision"


@budget(2.0, load="fs")
def test_a_4th_real_page_is_scanned_as_reserve_and_activates_once_a_head_page_drops(tmp_path):
    """A promo cover, a TL page, a cover in 2 images, then a card (the 5th image, the 4th real page)."""
    narrow = fx.manga_page((450, 852), seed=98, noise=3)
    ims = [art(seed=1), art(seed=2), *cover_halves(), narrow, *[art(seed=s) for s in range(10, 16)]]
    sc = scan_of(tmp_path, ims)
    assert edge(sc, 4).get("reserve") is True, "the 4th real page is scanned as reserve"
    idle = page_units.decide(sc, decider({}))
    assert 4 not in {u["page"] for u in idle["undecided"]}, "a reserve page is inactive while 3 head pages stand"
    out = page_units.decide(sc, decider({("page", edge(sc, 0)["sig"]): row(1, "junk")}))
    assert {u["page"]: u["reasons"] for u in out["undecided"]}[4] == ["width"], "the promo cover's drop activates it"


@budget(2.0, load="fs")
def test_the_tail_holds_the_last_3_real_pages(tmp_path):
    """A card cut in 2 images 3rd from the end: both are tail units; end-text features stay on the last 3 images."""
    sc = scan_of(tmp_path, [*[art(seed=s) for s in range(1, 9)], *cover_halves(), art(seed=20), art(seed=21)])
    tail = {u["page"] for u in sc["edges"] if u["page"] >= 6}
    assert tail == {8, 9, 10, 11}, "the last 3 real pages are 4 images"
    assert {u["page"] for u in sc["edges"] if "text" in u} == {9, 10, 11}, "end-text features stay on the last 3 images"


@budget(2.0, load="fs")
def test_a_white_sliver_goes_with_its_dropped_page(tmp_path):
    """Series 510 Ch.1: a card cut into 734 + 118 px, the sliver pure white and joined by the source's slice pattern.

    The card's drop takes the white sliver too.
    """
    halves = [art(734, seed=30), Image.new("RGB", (600, 118), (255, 255, 255))]
    story = [im for s in (40, 41, 42) for im in sliced(fx.manga_page((600, 852), seed=s, noise=4), 734)]
    sc = scan_of(tmp_path, [art(seed=1), *halves, *story, *[art(seed=s) for s in range(10, 14)]])
    assert page_units.scan_groups(sc)[1] == [1, 2], "precondition: the card and its sliver are 1 real page"
    assert 2 in sc["white"], "precondition: the sliver is a white page"
    out = page_units.decide(sc, decider({("page", edge(sc, 1)["sig"]): row(1, "junk")}))
    assert out["edit"]["drop_pages"] == [1, 2], "the white sliver is dropped with its page"


@budget(2.0, load="fs")
def test_the_first_image_of_a_tail_real_page_keeps_its_size_reason_once_its_sliver_drops(tmp_path):
    """The 3rd real page from the end is 700 + 152 px; its sliver decided junk, the 700 px page is short and offered."""
    sc = scan_of(tmp_path, [*[art(seed=s) for s in range(1, 9)], *cover_halves(), art(seed=20), art(seed=21)])
    out = page_units.decide(sc, decider({("page", edge(sc, 9)["sig"]): row(1, "junk")}))
    assert out["edit"]["drop_pages"] == [9], "precondition: the sliver is dropped, its page no longer joined"
    assert {u["page"]: u["reasons"] for u in out["undecided"]}[8] == ["short"], (
        "a tail real page's image is a tail page"
    )
