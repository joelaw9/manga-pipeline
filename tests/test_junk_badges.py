"""Badges (SPEC "Junk decisions": units, keys; junk/badges.py).

A person's box made a template, its key, and the matcher on pages. Fixtures are tiny crops of real aggregator marks:
  badge_likemanga_ink.png  "LikeManga.Ink" in gray on a black band (The Strongest Brave..., ch 138 p6, x 1000..1300)
  badge_mangastic9.png     "MangaStic9.com" in white with a gray outline on a light page (Serena ch 32)
"""

import io
from dataclasses import replace

import numpy as np
import pytest
from PIL import Image

from manga_pipeline import images
from manga_pipeline.junk import badges, marks, outcome, propose_lookup

from tests import pages as fx
from tests.timing import budget

INK_BOX = (55, 0, 298, 50)  # the mark in badge_likemanga_ink.png
STIC_BOX = (18, 30, 244, 68)  # the upper mark in badge_mangastic9.png


def crop(name):
    return np.asarray(Image.open(fx.PAGE_FIX / name).convert("RGB"))


def on_page(mark, size, at, colour):
    """Return a page of 1 colour with `mark` pasted at `at` (x, y)."""
    page = np.full((size[1], size[0], 3), colour, np.uint8)
    x, y = at
    page[y : y + mark.shape[0], x : x + mark.shape[1]] = mark
    return page


@budget(load="pure")
def test_key_round_trip():
    badge = badges.make(crop("badge_likemanga_ink.png"), INK_BOX, 1300, None)
    back = badges.Badge.from_key(badge.key_text())
    assert np.array_equal(back.luma, badge.luma), "a key holds the template's luma"
    assert np.array_equal(back.mask, badge.mask), "a key holds the template's mask"
    assert (back.width, back.fill) == (1300, None), "a key holds the chapter width and no override"
    over = badges.Badge.from_key(badges.make(crop("badge_likemanga_ink.png"), INK_BOX, 1300, (1, 2, 3)).key_text())
    assert over.fill == (1, 2, 3), "a key holds the fill override"


@budget(load="pure")
def test_template_is_the_marks_tight_box():
    badge = badges.make(crop("badge_likemanga_ink.png"), (0, 0, 300, 80), 1300, None)
    h, w = badge.luma.shape
    assert w < 250, f"the named box only selects the mark: template {w} wide, not the box's 300"
    assert h < 50, f"the named box only selects the mark: template {h} tall, not the box's 80"
    assert badge.mask[:, 0].any(), "the template starts at the mark's first column"
    assert badge.mask[0, :].any(), "the template starts at the mark's first row"


@pytest.mark.parametrize(
    ("box", "why"),
    [((250, 0, 400, 50), "not inside"), ((0, 60, 40, 80), "no mark")],
)
@budget(load="pure")
def test_make_refuses(box, why):
    with pytest.raises(ValueError, match=why):
        badges.make(crop("badge_likemanga_ink.png"), box, 1300, None)


@budget(load="pure")
def test_parse_fill_refuses_non_colours():
    assert badges.parse_fill("0,128,255") == (0, 128, 255), "R,G,B parses"
    for text in ("1,2", "1,2,256", "a,b,c"):
        with pytest.raises(ValueError, match="R,G,B"):
            badges.parse_fill(text)


@budget(seconds=1.0, load="pure")
def test_found_elsewhere_and_blanked_with_its_ring():
    mark = crop("badge_likemanga_ink.png")
    badge = badges.make(mark, INK_BOX, 1300, None)
    page = on_page(mark, (1300, 600), (400, 300), (0, 0, 0))
    found = badges.find(page, [badge], 1300).matches
    assert len(found) == 1, f"the mark pasted elsewhere is found once, got {found}"
    m = found[0]
    assert 455 <= m.tight[0] <= 470, f"found where it was pasted (x): {m.tight}"
    assert 298 <= m.tight[1] <= 306, f"found where it was pasted (y): {m.tight}"
    assert m.fill == (0, 0, 0), "the fill is the ring's colour"
    assert m.flat, "a box match is filled flat under its paint"
    assert not m.shape, "it is a box badge's match"
    assert m.box == grown(m.tight, badges.GROW), "its blank box is the tight box grown by GROW"
    blanked = images.paint_blank(page, m.box, m.fill, m.mask, flat=True)
    assert int(blanked.max()) < 30, "the blank leaves none of the mark"


def grown(tight, pad):
    """Return a tight box grown by `pad` px on every side (no page edge near)."""
    x0, y0, x1, y1 = tight
    return x0 - pad, y0 - pad, x1 + pad, y1 + pad


def on_art(mark, size, at):
    """Return a page of 3 px gray stripes (no plain ring) with `mark` pasted at `at` (x, y)."""
    page = np.zeros((size[1], size[0], 3), np.uint8)
    page[:, ::6] = page[:, 1::6] = page[:, 2::6] = 120
    x, y = at
    page[y : y + mark.shape[0], x : x + mark.shape[1]] = mark
    return page


def ink_alone():
    """Return the LikeManga.Ink mark cut to its tight box: pasted on art, its ring is all art."""
    mark = crop("badge_likemanga_ink.png")
    (m,) = badges.find(
        on_page(mark, (1300, 600), (400, 300), (0, 0, 0)), [badges.make(mark, INK_BOX, 1300, None)], 1300
    ).matches
    x0, y0, x1, y1 = m.tight
    return mark[y0 - 300 : y1 - 300, x0 - 400 : x1 - 400]


@budget(seconds=1.0, load="pure")
def test_a_box_match_on_art_is_skipped_and_no_later_box_badge_matches_over_it():
    mark = crop("badge_likemanga_ink.png")
    badge = badges.make(mark, INK_BOX, 1300, None)
    over = badges.make(mark, INK_BOX, 1300, (1, 2, 3))
    page = on_art(ink_alone(), (1300, 600), (400, 300))
    finds = badges.find(page, [badge, over], 1300)
    assert finds.matches == [], "a box match on art is never painted, and the later badge does not take its mark"
    (m,) = finds.skipped
    assert m.ring_frac < badges.RING_MIN, f"the stripes make the ring not plain: {m.ring_frac}"
    assert not m.shape, "a box badge's match, skipped"


@budget(seconds=2.0, load="pure")
def test_a_skipped_box_match_still_keeps_a_later_shape_off_its_mark():
    striped = with_mascot((400, 500), stripes=True)
    box = badges.make(with_mascot((100, 100)), (90, 90, 230, 230), 800, None)
    finds = badges.find(striped, [shape_badge((9, 9, 9)), box], 800)
    assert [m.shape for m in finds.skipped] == [False], "the box match lies on art: skipped"
    assert finds.matches == [], "a filled shape, painted even on art, does not take the skipped box match's pixels"


@budget(seconds=1.0, load="pure")
def test_a_fill_override_on_art_paints_the_mark_only():
    mark = crop("badge_likemanga_ink.png")
    over = badges.make(mark, INK_BOX, 1300, (1, 2, 3))
    page = on_art(ink_alone(), (1300, 600), (400, 300))
    (m,) = badges.find(page, [over], 1300).matches
    assert m.ring_frac < badges.RING_MIN, f"on art: {m.ring_frac}"
    painted = images.paint_blank(page, m.box, m.fill, m.mask, flat=m.flat)
    tx0, ty0, tx1, ty1 = m.tight
    assert (painted[ty0:ty1, tx0:tx1] == (1, 2, 3)).all(), "the mark's tight box, all agreeing, is painted"
    x0, y0, x1, y1 = m.box
    stripes = (page[y0:y1, x0:x1] == 120).all(axis=2)
    stripes[ty0 - y0 : ty1 - y0, tx0 - x0 : tx1 - x0] = False
    assert stripes.any(), "the blank box holds stripes beside the mark"
    assert np.array_equal(painted[y0:y1, x0:x1][stripes], page[y0:y1, x0:x1][stripes]), (
        "the stripes beside the mark, 120 off its ground, stay"
    )


@budget(seconds=1.0, load="pure")
def test_a_match_at_the_page_corner_has_a_mask_the_size_of_its_clamped_box():
    mark = crop("badge_likemanga_ink.png")
    badge = badges.make(mark, INK_BOX, 1300, None)
    (inside,) = badges.find(on_page(mark, (1300, 600), (400, 300), (0, 0, 0)), [badge], 1300).matches
    dx, dy = inside.tight[0] - 400, inside.tight[1] - 300  # the mark's tight box in its crop
    tw, th = inside.tight[2] - inside.tight[0], inside.tight[3] - inside.tight[1]
    # its tight box alone at (1, 1), on black
    page = on_page(mark[dy - 1 : dy + th, dx - 1 : dx + tw], (1300, 600), (0, 0), (0, 0, 0))
    (m,) = badges.find(page, [badge], 1300).matches
    assert m.box[:2] == (0, 0), f"the blank box is clamped at the corner: {m.box}"
    x0, y0, x1, y1 = m.box
    assert images.mask_of(m.mask, m.box).shape == (y1 - y0, x1 - x0), "the mask is cut as the box is"
    assert int(images.paint_blank(page, m.box, m.fill, m.mask, flat=True)[y0:y1, x0:x1].max()) < 30, (
        "painted without error"
    )


# a pale mark's bars (x, width): irregular, so the mark matches at 1 place only
BARS = [(10, 4), (18, 8), (31, 3), (39, 6), (52, 10), (68, 4), (77, 7), (91, 3), (99, 9), (115, 5), (126, 6), (140, 4)]


def pale_mark():
    """Return a 40x160 white patch of pale bars (luma 170) and a ghost bar (luma 235, within MASK_TOL of white)."""
    patch = np.full((40, 160, 3), 255, np.uint8)
    for x, w in BARS:
        patch[10:30, x : x + w] = 170
    patch[12:28, 15:17] = 235  # a ghost letter between 2 bars: no mask pixel, inside the tight box
    return patch


def pale_page(at, *, line=False):
    """Return an 800x600 white page with the pale mark at `at` (x, y), a black 2 px line crossing it if `line`."""
    page = on_page(pale_mark(), (800, 600), at, (255, 255, 255))
    if line:
        page[:, at[0] + 40 : at[0] + 42] = 0  # over the bar at 39
    return page


def pale_badge():
    return badges.make(pale_page((100, 100)), (100, 100, 260, 140), 800, None)


@budget(seconds=1.0, load="pure")
def test_a_line_crossing_a_pale_mark_on_white_survives_its_paint():
    page = pale_page((400, 300), line=True)
    (m,) = badges.find(page, [pale_badge()], 800).matches
    out = images.paint_blank(page, m.box, m.fill, m.mask, flat=m.flat)
    assert (out[:, 440:442] == 0).all(), "the line, 170 off the mark and 255 off its ground, is kept whole"
    assert int(np.delete(out, [440, 441], axis=1).min()) == 255, "the pale bars are gone"


@budget(seconds=1.0, load="pure")
def test_a_ghost_letter_inside_the_tight_box_is_painted():
    page = pale_page((400, 300))
    (m,) = badges.find(page, [pale_badge()], 800).matches
    assert m.tight[0] <= 415, f"the ghost bar lies inside the tight box: {m.tight}"
    assert m.tight[2] >= 417, f"the ghost bar lies inside the tight box: {m.tight}"
    out = images.paint_blank(page, m.box, m.fill, m.mask, flat=m.flat)
    assert (out[312:328, 415:417] == 255).all(), "the ghost bar, agreeing with the template, is painted"


@budget(seconds=1.0, load="pure")
def test_a_box_match_with_no_agreeing_pixel_is_no_match():
    page = pale_page((400, 300)) - np.uint8(24)  # every pixel 24 off the template: placed, correlated, none agrees
    finds = badges.find(page, [pale_badge()], 800)
    assert (finds.matches, finds.skipped) == ([], []), f"an empty paint is no match: {finds}"


@budget(seconds=1.0, load="pure")
def test_scaled_with_the_chapter_width():
    mark = crop("badge_likemanga_ink.png")
    badge = badges.make(mark, INK_BOX, 1300, None)
    half = np.asarray(Image.fromarray(mark).resize((mark.shape[1] // 2, mark.shape[0] // 2), Image.Resampling.LANCZOS))
    page = on_page(half, (650, 400), (100, 100), (0, 0, 0))
    assert len(badges.find(page, [badge], 650).matches) == 1, "a chapter half as wide has the mark at half the size"


@budget(seconds=1.0, load="pure")
def test_no_match_on_flat_or_noisy_areas():
    badge = badges.make(crop("badge_likemanga_ink.png"), INK_BOX, 1300, None)
    gray = int(np.median(badge.luma[badge.mask]))
    flat = np.full((600, 1300, 3), gray, np.uint8)
    assert badges.find(flat, [badge], 1300).matches == [], "a flat patch of the mark's own colour is no match"
    rng = np.random.default_rng(7)
    noise = rng.integers(0, 256, (600, 1300, 1), dtype=np.uint8).repeat(3, axis=2)
    assert badges.find(noise, [badge], 1300).matches == [], "noise is no match"


@budget(seconds=1.0, load="pure")
def test_light_mark_two_instances_and_override():
    mark = crop("badge_mangastic9.png")
    badge = badges.make(mark, STIC_BOX, 800, None)
    x0, y0, x1, y1 = STIC_BOX
    tight = mark[y0:y1, x0:x1]  # its crop's JPEG ground around it is not plain (ring under RING_MIN)
    page = np.full((900, 800, 3), 246, np.uint8)
    page[100 : 100 + tight.shape[0], 30 : 30 + tight.shape[1]] = tight
    page[600 : 600 + tight.shape[0], 400 : 400 + tight.shape[1]] = tight
    found = badges.find(page, [badge], 800).matches
    tops = sorted(m.tight[1] for m in found)
    assert len(found) == 2, f"both copies are found: {[m.tight for m in found]}"
    assert tops[0] < 200 < tops[1], f"the 2 matches are the 2 copies: {tops}"
    assert all(m.flat for m in found), "a match on a plain page is filled flat under its paint"
    over = badges.make(mark, STIC_BOX, 800, (10, 20, 30))
    by_over = badges.find(page, [over], 800).matches
    assert all(m.fill == (10, 20, 30) for m in by_over), "an override fills every match"
    on_stripes = on_art(mark, (800, 900), (30, 100))
    assert len(badges.find(on_stripes, [over], 800).matches) == 1, "an override paints even on art"


def found(page, box, tight=None, mask=None, *, shape=False) -> badges.Found:
    """Return a stored match; its mask by default the whole blank box."""
    full = images.mask_text(np.ones((box[3] - box[1], box[2] - box[0]), bool))
    return {
        "id": "b",
        "page": page,
        "tight": tight or box,
        "box": box,
        "fill": [0, 0, 0],
        "ring_frac": 1.0,
        "mask": mask or full,
        "flat": True,
        "shape": shape,
    }


@budget(load="pure")
def test_a_logo_inside_a_badge_match_is_no_unit_of_its_own():
    logos: list[marks.Placed] = [
        {"page": 2, "tight": [12, 12, 30, 20]},
        {"page": 2, "tight": [5, 5, 30, 20]},
        {"page": 3, "tight": [12, 12, 30, 20]},
    ]
    hits = [found(2, [10, 10, 40, 30])]
    assert propose_lookup.unbadged(logos, hits) == logos[1:], "only a logo whose tight box the match's box covers goes"


R = 60  # a disc mascot's radius: a shape badge's fixture


def mascot():
    """Return a busy disc (smooth random blobs) 2R wide and its mask: a mark a person traces around."""
    blobs = np.random.default_rng(5).integers(0, 256, (10, 10), dtype=np.uint8)
    tex = np.asarray(Image.fromarray(blobs).resize((2 * R, 2 * R), Image.Resampling.BILINEAR).convert("RGB"))
    yy, xx = np.mgrid[: 2 * R, : 2 * R]
    return tex, (yy - R + 0.5) ** 2 + (xx - R + 0.5) ** 2 <= (R - 2) ** 2


def with_mascot(at, ground=(255, 255, 255), *, stripes=False):
    """Return a 800x900 page of 1 colour (or gray stripes) with the mascot at `at` (x, y)."""
    tex, disc = mascot()
    page = np.zeros((900, 800, 3), np.uint8)
    page[:] = ground
    if stripes:
        page[:, ::6] = page[:, 1::6] = page[:, 2::6] = 120
    x, y = at
    page[y : y + 2 * R, x : x + 2 * R][disc] = tex[disc]
    return page


def octagon(x, y):
    """Return an octagon traced 3 px around the mascot at (x, y)."""
    c, r = R, R + 3
    k = int(r * 0.41)
    return [
        (x + c - k, y + c - r),
        (x + c + k, y + c - r),
        (x + c + r, y + c - k),
        (x + c + r, y + c + k),
        (x + c + k, y + c + r),
        (x + c - k, y + c + r),
        (x + c - r, y + c + k),
        (x + c - r, y + c - k),
    ]


def shape_badge(fill=None):
    return badges.make_shape(with_mascot((100, 100)), octagon(100, 100), 800, fill)


def pale_shape():
    """Return the pale mark traced as a shape: 22 px tall, so searched at full scale."""
    return badges.make_shape(pale_page((100, 100)), [(108, 109), (246, 109), (246, 130), (108, 130)], 800, None)


def mascot_box():
    """Return the mascot as a box badge: searched on the page DOWN times smaller."""
    return badges.make(with_mascot((100, 100)), (90, 90, 230, 230), 800, None)


@pytest.mark.parametrize(
    ("badge", "page", "down"),
    [
        (pale_badge, pale_page, 1),
        (pale_shape, pale_page, 1),
        (mascot_box, with_mascot, badges.DOWN),
        (shape_badge, with_mascot, badges.DOWN),
    ],
    ids=["box-full", "shape-full", "box-reduced", "shape-reduced"],
)
@budget(seconds=2.0, load="pure")
def test_a_mark_across_a_band_edge_is_found_as_in_1_band(monkeypatch, badge, page, down):
    b = badge()
    band = 32
    edge = 2 * band * down
    art = page((300, edge - 28))  # the mark starts some 20 px above the 2nd band edge and ends below it
    monkeypatch.setattr(badges, "BAND_ROWS", 4096)
    whole = badges.find(art, [b], 800)
    real, rows = badges.cv2.matchTemplate, []

    def match(image, templ, *args, **kwargs):
        rows.append(image.shape[0] - templ.shape[0] + 1)
        return real(image, templ, *args, **kwargs)

    monkeypatch.setattr(badges.cv2, "matchTemplate", match)
    monkeypatch.setattr(badges, "BAND_ROWS", band)
    got = badges.find(art, [b], 800)
    assert max(rows) == band, f"at most BAND_ROWS rows of positions are scored at once: {rows}"
    assert got == whole, "the same matches as in 1 band"
    (m,) = got.matches
    assert m.tight[1] < edge < m.tight[3], f"the match {m.tight} lies across the edge at {edge}"


@budget(load="pure")
def test_a_page_with_no_score_over_the_search_minimum_has_no_match(monkeypatch):
    monkeypatch.setattr(badges, "BAND_ROWS", 64)
    blank = np.full((900, 800, 3), 255, np.uint8)
    assert badges.find(blank, [mascot_box(), shape_badge()], 800) == ([], [])


@budget(seconds=2.0, load="pure")
def test_positions_of_equal_scores_are_tried_in_page_order(monkeypatch):
    def even(image, templ, *_args, **_kwargs):
        return np.full((image.shape[0] - templ.shape[0] + 1, image.shape[1] - templ.shape[1] + 1), 0.5, np.float32)

    tried = []

    def refine(_page, _badge, x, y, **_kwargs):
        tried.append((x, y))
        return x, y, badges.DELTA_MAX + 1

    monkeypatch.setattr(badges.cv2, "matchTemplate", even)
    monkeypatch.setattr(badges, "_refine_place", refine)
    monkeypatch.setattr(badges, "BAND_ROWS", 3)
    badge = replace(pale_badge(), width=300)
    h, w = badge.luma.shape
    half_w, half_h = -(-w // 2), -(-h // 2)
    badges.find(np.zeros((h + 40, 300, 3), np.uint8), [badge], 300)
    grid = [(x, y) for y in range(0, 41, half_h) for x in range(0, 300 - w + 1, half_w)]
    assert tried == grid, "the topmost first, then the leftmost"


@budget(load="pure")
def test_a_shape_key_round_trips_and_a_box_key_keeps_3_parts():
    shape = shape_badge()
    back = badges.Badge.from_key(shape.key_text())
    assert back.shape, "a shape key says it is a shape"
    assert np.array_equal(back.mask, shape.mask), "a shape key holds its polygon's mask"
    assert shape.key_text().endswith("|ring|shape"), "a shape key adds a 4th part"
    box = badges.make(crop("badge_likemanga_ink.png"), INK_BOX, 1300, None)
    assert len(box.key_text().split("|")) == badges.KEY_PARTS, "a box badge's key is as before"
    assert not badges.Badge.from_key(box.key_text()).shape, "a 3-part key is a box badge"


@pytest.mark.parametrize(
    ("points", "why"),
    [
        ([(1, 1), (5, 5)], "at least 3"),
        ([(1, 1), (900, 5), (5, 9)], "not inside"),
        ([(1, 1), (2, 2), (3, 3)], "no mark"),
    ],
)
@budget(load="pure")
def test_make_shape_refuses(points, why):
    with pytest.raises(ValueError, match=why):
        badges.make_shape(with_mascot((100, 100)), points, 800, None)


@budget(seconds=2.0, load="pure")
def test_a_shape_match_paints_only_the_pixels_that_agree_with_the_mark():
    page = with_mascot((400, 500))
    page[570:600, 470:500] += 128  # art over the mascot, inside the polygon: every pixel 128 off the mark (wraps)
    (m,) = badges.find(page, [shape_badge()], 800).matches
    assert m.flat, "a shape match is filled flat"
    assert m.mask is not None, "under its paint mask"
    assert m.fill == (255, 255, 255), "with its ring's colour"
    out = images.paint_blank(page, m.box, m.fill, m.mask, flat=True)
    assert (out[540, 440] == 255).all(), "the mascot is painted out"
    assert np.array_equal(out[585, 485], page[585, 485]), "the art over it, off the mark, stays"
    x0, y0, x1, y1 = m.box
    outside = np.ones(page.shape[:2], bool)
    outside[y0:y1, x0:x1] = False
    assert np.array_equal(out[outside], page[outside]), "nothing outside its box changes"


@budget(seconds=2.0, load="pure")
def test_a_shape_takes_its_rings_colour_and_is_skipped_on_art_unless_filled():
    (grey,) = badges.find(with_mascot((400, 500), ground=(200, 200, 200)), [shape_badge()], 800).matches
    assert grey.fill == (200, 200, 200), "a gray ground fills it gray"
    striped = with_mascot((400, 500), stripes=True)
    finds = badges.find(striped, [shape_badge()], 800)
    assert finds.matches == [], "a shape on art is never painted"
    (skipped,) = finds.skipped
    assert skipped.ring_frac < badges.RING_MIN, f"its ring is not plain: {skipped.ring_frac}"
    (filled,) = badges.find(striped, [shape_badge((9, 9, 9))], 800).matches
    assert filled.fill == (9, 9, 9), "a fill override paints it even on art"


@budget(seconds=2.0, load="pure")
def test_a_box_badge_is_searched_first_and_a_shape_never_paints_over_its_match():
    page = with_mascot((400, 500))
    box = badges.make(with_mascot((100, 100)), (90, 90, 230, 230), 800, None)
    finds = badges.find(page, [shape_badge(), box], 800)
    assert [m.shape for m in finds.matches] == [False], "the box badge matches; the shape over it is dropped"


@budget(load="pure")
def test_a_logo_beside_a_shape_paint_stays_a_unit():
    mask = np.zeros((10, 20), bool)
    mask[:, :10] = True
    hit = found(2, [0, 0, 20, 10], mask=images.mask_text(mask), shape=True)
    logos: list[marks.Placed] = [{"page": 2, "tight": [1, 1, 8, 8]}, {"page": 2, "tight": [12, 1, 18, 8]}]
    assert propose_lookup.unbadged(logos, [hit]) == logos[1:], "only a logo under the shape's paint goes"
    box_hit = found(2, [0, 0, 20, 10], mask=images.mask_text(mask))
    assert propose_lookup.unbadged(logos, [box_hit]) == [], "a box match's blank box takes every logo inside it"


def with_logo(page, at):
    """Return the page with a 22x12 black-on-white logo pasted at `at` (x, y)."""
    logo = np.full((12, 22, 3), 255, np.uint8)
    logo[2:10, 2:4] = logo[2:10, 7:9] = logo[2:4, 7:14] = logo[2:10, 16:18] = logo[6:8, 12:20] = 0
    out = page.copy()
    x, y = at
    out[y : y + 12, x : x + 22] = logo
    return out


@budget(seconds=2.0, load="pure")
def test_a_box_badge_on_a_logo_and_a_shape_traced_around_it_both_blank():
    src = with_logo(with_mascot((100, 100)), (94, 94))  # in the octagon's bounding box, its ring clear of the outline
    shape = badges.make_shape(src, octagon(100, 100), 800, None)
    box = badges.make(src, (93, 93, 117, 107), 800, None)
    page = with_logo(with_mascot((400, 500)), (394, 494))
    found = badges.find(page, [shape, box], 800).matches
    assert sorted(m.shape for m in found) == [False, True], f"the logo and the mascot are each blanked: {found}"
    logo_match, mascot_match = sorted(found, key=lambda m: m.shape)
    assert badges.overlaps(logo_match.tight, mascot_match.tight), "their boxes overlap"
    assert logo_match.box == grown(logo_match.tight, badges.GROW), "the box match's blank box is its tight box +- GROW"
    assert (mascot_match.fill, mascot_match.ring_frac, mascot_match.box) == (
        (255, 255, 255),
        1.0,
        (391, 491, 530, 630),
    ), "the shape's ring leaves out the box match's grown blank box: still all white, its paint as before"
    assert not badges.footprint_overlaps(logo_match, mascot_match), (
        "their pixels do not: neither blanks the other's mark"
    )


def _banner_page(height=400, width=400, *, y=120, banner_h=60, bg=255):
    """Create a white/plain RGB page with a high-contrast structured banner block at rows `[y, y + banner_h)`."""
    page = np.full((height, width, 3), bg, np.uint8)
    bx0, bx1 = width // 4, 3 * width // 4
    by0, by1 = y + 10, y + banner_h - 10
    # Structured horizontal/vertical bars (like real text strokes/logos) so downscaled search finds them reliably.
    page[by0 : by0 + 12, bx0 + 10 : bx1 - 10] = 20
    page[by1 - 12 : by1, bx0 + 30 : bx1 - 30] = 55
    page[by0:by1, bx0 + 10 : bx0 + 22] = 10
    page[by0:by1, bx1 - 22 : bx1 - 10] = 10
    mid = (bx0 + bx1) // 2
    page[by0 + 12 : by1 - 12, mid - 8 : mid + 8] = 80
    return page


@budget(seconds=2.0, load="pure")
def test_cut_template_search_key_and_find_bypass_paint_guards():
    src = _banner_page()
    tpl, pad_top, pad_bottom = badges.make_cut_template(src, 120, 180, 400)
    assert pad_top >= 0
    assert pad_bottom >= 0
    assert tpl.mask.all()
    key = badges.search_key(tpl)
    assert len(key.split("|")) == 2, "decision_key search keys are exactly 2 parts"
    # Full-ones cut template must match via cut_indices even though _stands_out / _mark_paint are bypassed.
    finds = badges.find(src, [tpl], 400, cut_indices={0})
    assert len(finds.matches) == 1
    assert finds.skipped == []
    m = finds.matches[0]
    assert m.delta <= badges.CUT_DELTA_MAX
    assert m.corr >= badges.CUT_CORR_MIN
    assert m.mask == ""
    # With an explicit --box.
    box_tpl, b_top, b_bot = badges.make_cut_template(src, 120, 180, 400, box=(120, 132, 280, 168))
    assert (b_top, b_bot) == (12, 12)
    assert box_tpl.luma.shape == (36, 160)


@budget(seconds=2.0, load="pure")
def test_cut_template_rejects_noisy_high_delta_or_simple_false_match():
    src = _banner_page()
    tpl, _, _ = badges.make_cut_template(src, 120, 180, 400, box=(100, 130, 300, 170))
    # Inverted contrast / uncorrelated texture must be rejected under CUT_DELTA_MAX / CUT_CORR_MIN.
    bad = np.full_like(src, 255)
    bad[130:170, 100:300] = 255 - src[130:170, 100:300]
    assert badges.find(bad, [tpl], 400, cut_indices={0}).matches == []
    # Shift brightness so mean |delta| across the banner exceeds CUT_DELTA_MAX (18) while preserving corr.
    shifted = src.copy()
    shifted[130:170, 100:300] = np.clip(shifted[130:170, 100:300].astype(np.int16) - 35, 0, 255).astype(np.uint8)
    assert badges.find(shifted, [tpl], 400, cut_indices={0}).matches == []
    # Simple pale horizontal border-like full-ones template must NOT fire on unrelated dark art page.
    border = np.full((200, 300, 3), 255, np.uint8)
    border[80:92, 50:250] = 225
    border[92:100, 50:250] = 240
    simple_tpl, _, _ = badges.make_cut_template(border, 70, 110, 300, box=(50, 80, 250, 100))
    unrelated = np.full((300, 300, 3), 20, np.uint8)
    unrelated[100:120, 50:250] = 80
    assert badges.find(unrelated, [simple_tpl], 300, cut_indices={0}).matches == []


@budget(seconds=2.0, load="pure")
def test_solid_shape_paints_full_grown_polygon_and_survives_scaling():
    """Solid shape badge paints every pixel in its grown polygon across luma shifts and keeps solid when scaled."""
    page = with_mascot((400, 500))
    solid_badge = badges.make_shape(with_mascot((100, 100)), octagon(100, 100), 800, None, solid=True)
    assert solid_badge.solid is True
    scaled_badge = badges.scaled(solid_badge, 400)
    assert scaled_badge.solid is True

    # Shift a patch inside the octagon far past AGREE_TOL (same setup where non-solid skips it).
    page[570:600, 470:500] += 128
    (m_solid,) = badges.find(page, [solid_badge], 800).matches
    mask = images.mask_of(m_solid.mask, m_solid.box)
    px0, py0, _, _ = m_solid.box
    assert bool(mask[585 - py0, 485 - px0])
    assert outcome.paint_mask_covers_search(m_solid.mask, m_solid.box, solid_badge.mask, m_solid.tight)


@budget(seconds=2.0, load="pure")
def test_solid_pad_is_8px_while_nonsolid_keeps_6px():
    """Solid shape grows its polygon mask by SOLID_PAD = 8 px; non-solid keeps SHAPE_PAD = 6 px."""
    assert badges.SHAPE_PAD == 6
    assert badges.SOLID_PAD == 8
    page = with_mascot((400, 500))
    b_solid = badges.make_shape(with_mascot((100, 100)), octagon(100, 100), 800, None, solid=True)
    b_plain = badges.make_shape(with_mascot((100, 100)), octagon(100, 100), 800, None, solid=False)
    (m_solid,) = badges.find(page, [b_solid], 800).matches
    (m_plain,) = badges.find(page, [b_plain], 800).matches
    assert m_solid.box == grown(m_solid.tight, badges.SOLID_PAD)
    assert m_plain.box == grown(m_plain.tight, badges.SHAPE_PAD)


def _rect_pts(x0: int, y0: int, x1: int, y1: int) -> list[tuple[int, int]]:
    return [(x0, y0), (x1 - 1, y0), (x1 - 1, y1 - 1), (x0, y1 - 1)]


def _pill_stamp_crop() -> np.ndarray:
    """72x220 synthetic stamp over a dark-to-white horizontal panel step (like RINKOCOMICS pills)."""
    patch = np.full((72, 220, 3), 255, np.uint8)
    patch[:44, :] = 155
    patch[44:48, :] = 30
    # Textured rounded-pill core + pseudo-letter vertical/horizontal strokes (strong 2D Sobel gradients).
    patch[14:58, 18:202] = 175
    patch[14:17, 18:202] = 245
    patch[55:58, 18:202] = 245
    for x in range(30, 190, 14):
        patch[24:48, x : x + 6] = 245
        if (x // 14) % 2 == 0:
            patch[24:29, x : x + 11] = 245
        else:
            patch[43:48, x : x + 11] = 245
    return patch


@budget(seconds=2.0, load="pure")
def test_solid_shape_rejects_panel_border_false_positives():
    """Solid rectangular template rejects clean horizontal border, vertical border, and speech-bubble rim FPs."""
    src = np.full((400, 600, 3), 255, np.uint8)
    src[100:172, 100:320] = _pill_stamp_crop()
    badge_on = badges.make_shape(src, _rect_pts(100, 100, 320, 172), 600, None, solid=True)
    badge_off = badges.make_shape(src, _rect_pts(100, 100, 320, 172), 600, None, solid=False)

    # (a) Clean horizontal panel border matching the dark-top / white-bottom envelope.
    horiz = np.full((400, 600, 3), 255, np.uint8)
    horiz[:144, :] = 170
    horiz[144:148, :] = 30
    f_off = badges.find(horiz, [badge_off], 600)
    assert len(f_off.matches + f_off.skipped) >= 1
    f_on = badges.find(horiz, [badge_on], 600)
    assert (f_on.matches, f_on.skipped) == ([], [])

    # (b) Transposed vertical pill on a clean vertical panel border (exercises the gy gradient gate).
    src_v = np.full((400, 600, 3), 255, np.uint8)
    src_v[100:320, 100:172] = _pill_stamp_crop().transpose(1, 0, 2)
    bv_on = badges.make_shape(src_v, _rect_pts(100, 100, 172, 320), 600, None, solid=True)
    bv_off = badges.make_shape(src_v, _rect_pts(100, 100, 172, 320), 600, None, solid=False)
    vert = np.full((400, 600, 3), 255, np.uint8)
    vert[:, :244] = 170
    vert[:, 244:248] = 30
    fv_off = badges.find(vert, [bv_off], 600)
    assert len(fv_off.matches + fv_off.skipped) >= 1
    fv_on = badges.find(vert, [bv_on], 600)
    assert (fv_on.matches, fv_on.skipped) == ([], [])

    # (c) Curved speech-bubble rim matching the dark-top / white-bottom envelope.
    bubble = np.full((400, 600, 3), 255, np.uint8)
    yy, xx = np.mgrid[:400, :600]
    ell = ((yy + 60) / 210.0) ** 2 + ((xx - 300) / 480.0) ** 2
    bubble[ell < 0.96] = 170
    bubble[(ell >= 0.96) & (ell <= 1.0)] = 30
    fb_off = badges.find(bubble, [badge_off], 600)
    assert len(fb_off.matches + fb_off.skipped) >= 1
    fb_on = badges.find(bubble, [badge_on], 600)
    assert (fb_on.matches, fb_on.skipped) == ([], [])


@budget(seconds=2.0, load="pure")
def test_solid_shape_keeps_real_stamp_on_shifted_background_and_uses_corr_placement():
    """Correlation placement keeps a real stamp aligned <=1 px on a shifted background where SQDIFF drifts >=2 px."""
    # Smooth low-contrast 2D stamp on a sloped base: a uniform brightness shift slides SQDIFF along the ramp.
    yy, xx = np.mgrid[:60, :120]
    base = 120.0 + 0.65 * xx + 0.35 * yy
    blob = 18.0 * np.exp(-(((xx - 60) / 14.0) ** 2 + ((yy - 30) / 10.0) ** 2))
    wave = 14.0 * np.sin(xx / 7.0) * np.cos(yy / 6.0)
    tpl_2d = np.clip(np.round(base + blob + wave), 0, 255).astype(np.uint8)
    src = np.full((400, 600, 3), 120, np.uint8)
    src[100:160, 100:220] = tpl_2d[..., None].repeat(3, axis=2)

    target = np.full((400, 600, 3), 120, np.uint8)
    tx, ty = 260, 180
    yy_t, xx_t = np.mgrid[:80, :140]
    ext_base = 120.0 + 0.65 * (xx_t - 10) + 0.35 * (yy_t - 10)
    ext = np.clip(np.round(ext_base - 18.0), 0, 255).astype(np.uint8)[..., None].repeat(3, axis=2)
    target[ty - 10 : ty + 70, tx - 10 : tx + 130] = ext
    shifted = np.clip(np.round(base + blob + wave - 18.0), 0, 255).astype(np.uint8)[..., None].repeat(3, axis=2)
    target[ty : ty + 60, tx : tx + 120] = shifted

    box_pts = _rect_pts(100, 100, 220, 160)
    poly_pts = [(108, 100), (212, 100), (219, 112), (219, 148), (212, 159), (108, 159), (100, 148), (100, 112)]
    for pts, expect_full in ((box_pts, True), (poly_pts, False)):
        b_on = badges.make_shape(src, pts, 600, None, solid=True)
        b_off = badges.make_shape(src, pts, 600, None, solid=False)
        assert bool(b_on.mask.all()) is expect_full

        f_off = badges.find(target, [b_off], 600)
        h_off = f_off.matches + f_off.skipped
        assert len(h_off) == 1
        assert 2 <= max(abs(h_off[0].tight[0] - tx), abs(h_off[0].tight[1] - ty)) <= badges.NEAR

        f_on = badges.find(target, [b_on], 600)
        h_on = f_on.matches + f_on.skipped
        assert len(h_on) == 1
        assert abs(h_on[0].tight[0] - tx) <= 1
        assert abs(h_on[0].tight[1] - ty) <= 1


@budget(seconds=2.0, load="pure")
def test_solid_shape_rejects_different_interior_text_and_1d_templates():
    """Solid shape rejects same-envelope wrong-interior boxes and synthetic 1D horizontal/vertical templates."""
    src = np.full((400, 600, 3), 255, np.uint8)
    src[100:172, 100:320] = _pill_stamp_crop()
    badge_on = badges.make_shape(src, _rect_pts(100, 100, 320, 172), 600, None, solid=True)
    badge_off = badges.make_shape(src, _rect_pts(100, 100, 320, 172), 600, None, solid=False)

    # (a) Identical dark-top / white-bottom envelope, different interior strokes (clears delta<=40, corr>=0.50).
    wrong = np.full((400, 600, 3), 255, np.uint8)
    patch = _pill_stamp_crop()
    patch[14:58, 18:202] = 175
    for y in range(20, 52, 8):
        patch[y : y + 3, 24:196] = 245
    wrong[150:222, 200:420] = patch
    f_off = badges.find(wrong, [badge_off], 600)
    assert len(f_off.matches + f_off.skipped) >= 1
    f_on = badges.find(wrong, [badge_on], 600)
    assert (f_on.matches, f_on.skipped) == ([], [])

    # (b) Purely 1D horizontal-bar solid template (std(gx) == 0.0).
    bars_h = np.full((400, 600, 3), 255, np.uint8)
    bars_h[100:130, 100:300] = 80
    bars_h[130:160, 100:300] = 240
    tpl_h = badges.make_shape(bars_h, _rect_pts(100, 100, 300, 160), 600, None, solid=True)
    fh = badges.find(bars_h, [tpl_h], 600)
    assert (fh.matches, fh.skipped) == ([], [])

    # (c) Purely 1D vertical-bar solid template (std(gy) == 0.0).
    bars_v = np.full((400, 600, 3), 255, np.uint8)
    bars_v[100:300, 100:130] = 80
    bars_v[100:300, 130:160] = 240
    tpl_v = badges.make_shape(bars_v, _rect_pts(100, 100, 160, 300), 600, None, solid=True)
    fv = badges.find(bars_v, [tpl_v], 600)
    assert (fv.matches, fv.skipped) == ([], [])


@budget(seconds=2.0, load="pure")
def test_nonsolid_shape_unchanged():
    """Non-solid traced shape (solid=False) bypasses both axes of the solid 2D gradient gate."""
    bars_h = np.full((400, 600, 3), 255, np.uint8)
    bars_h[100:130, 100:300] = 80
    bars_h[130:160, 100:300] = 240
    tpl_h = badges.make_shape(bars_h, _rect_pts(100, 100, 300, 160), 600, None, solid=False)
    assert not tpl_h.solid
    fh = badges.find(bars_h, [tpl_h], 600)
    assert len(fh.matches + fh.skipped) == 1

    bars_v = np.full((400, 600, 3), 255, np.uint8)
    bars_v[100:300, 100:130] = 80
    bars_v[100:300, 130:160] = 240
    tpl_v = badges.make_shape(bars_v, _rect_pts(100, 100, 160, 300), 600, None, solid=False)
    assert not tpl_v.solid
    fv = badges.find(bars_v, [tpl_v], 600)
    assert len(fv.matches + fv.skipped) == 1


def icon_stamp(*, mirrored: bool) -> np.ndarray:
    """Return a 40x190 white patch: an icon left of a line of letter strokes, or right of it when mirrored."""
    patch = np.full((40, 190, 3), 255, np.uint8)
    icon, text = (158, 4) if mirrored else (4, 38)
    patch[6:34, icon : icon + 28] = 170
    patch[13:27, icon + 7 : icon + 21] = 225
    for x, width, top in [(0, 6, 8), (13, 14, 20), (34, 5, 8), (46, 18, 14), (71, 7, 22), (86, 15, 8), (109, 5, 16)]:
        patch[top:32, text + x : text + x + width] = 40
        patch[top : top + 5, text + x : text + x + width + 7] = 40
    return patch


def _solid_at(mark: np.ndarray, fill: tuple[int, int, int] | None = None) -> badges.Badge:
    page = on_page(mark, (600, 400), (100, 100), (255, 255, 255))
    h, w = mark.shape[:2]
    return badges.make_shape(page, _rect_pts(100, 100, 100 + w, 100 + h), 600, fill, solid=True)


@pytest.mark.parametrize("mirrored_first", [False, True], ids=["plain-first", "mirrored-first"])
@budget(seconds=2.0, load="pure")
def test_each_stamp_goes_to_the_solid_template_that_fits_it_best_in_either_list_order(mirrored_first):
    """2 solid templates that both fit a stamp and its mirrored form: the higher Sobel correlation takes each one."""
    white = (255, 255, 255)  # a fill: the wrong template leaves the icon in its own ring, and still counts as a match
    plain, mirrored = (_solid_at(icon_stamp(mirrored=side), white) for side in (False, True))
    page = on_page(icon_stamp(mirrored=False), (600, 400), (200, 60), (255, 255, 255))
    page[260:300, 300:490] = icon_stamp(mirrored=True)
    for only in (plain, mirrored):
        assert len(badges.find(page, [only], 600).matches) == 2, "each template alone fits both stamps"
    listed = [mirrored, plain] if mirrored_first else [plain, mirrored]
    won = {m.tight: listed[m.badge] is mirrored for m in badges.find(page, listed, 600).matches}
    assert won == {(200, 60, 390, 100): False, (300, 260, 490, 300): True}, "each stamp goes to its own template"


@pytest.mark.parametrize("fills", [((1, 2, 3), (9, 9, 9)), ((9, 9, 9), (1, 2, 3))])
@budget(seconds=2.0, load="pure")
def test_of_solid_templates_with_equal_scores_the_first_listed_wins(fills):
    mark = icon_stamp(mirrored=False)
    page = on_page(mark, (600, 400), (200, 60), (255, 255, 255))
    (m,) = badges.find(page, [_solid_at(mark, f) for f in fills], 600).matches
    assert (m.badge, m.fill) == (0, fills[0]), "the same pixels score the same: the list order decides"


def _shaded(mark: np.ndarray) -> np.ndarray:
    """Return the mark up to 75 levels darker towards its right end: its luma moves, its edges hardly do."""
    return np.clip(mark.astype(np.int16) - np.linspace(0, 75, mark.shape[1]).astype(np.int16)[:, None], 0, 255).astype(
        np.uint8
    )


def _grained(mark: np.ndarray) -> np.ndarray:
    """Return the mark with grain of up to 30 levels: its edges move, its luma hardly does."""
    grain = np.random.default_rng(6).integers(-30, 31, (*mark.shape[:2], 1))
    return np.clip(mark + grain, 0, 255).astype(np.uint8)


@pytest.mark.parametrize("shaded_first", [False, True], ids=["grained-first", "shaded-first"])
@budget(seconds=2.0, load="pure")
def test_the_sobel_correlation_not_the_luma_correlation_ranks_solid_templates(shaded_first):
    """A shaded template keeps the mark's edges, a grained one its luma: each scores best on 1 measure."""
    mark = icon_stamp(mirrored=False)
    shaded, grained = _solid_at(_shaded(mark), (1, 1, 1)), _solid_at(_grained(mark), (2, 2, 2))
    page = on_page(mark, (600, 400), (200, 60), (255, 255, 255))
    (by_shaded,), (by_grained,) = (badges.find(page, [b], 600).matches for b in (shaded, grained))
    assert by_shaded.corr < by_grained.corr, "the luma correlation alone would choose the grained template"
    listed = [shaded, grained] if shaded_first else [grained, shaded]
    (m,) = badges.find(page, listed, 600).matches
    assert m.fill == (1, 1, 1), "the template whose edges fit takes the mark"


@pytest.mark.parametrize("solid_first", [False, True], ids=["non-solid-first", "solid-first"])
@budget(seconds=2.0, load="pure")
def test_a_shape_that_is_not_solid_takes_a_mark_before_a_solid_one(solid_first):
    page = with_mascot((400, 500))
    traced = shape_badge((1, 1, 1))
    solid = badges.make_shape(with_mascot((100, 100)), octagon(100, 100), 800, (2, 2, 2), solid=True)
    listed = [solid, traced] if solid_first else [traced, solid]
    (m,) = badges.find(page, listed, 800).matches
    assert m.fill == (1, 1, 1), "shapes that are not solid claim their marks first, whatever the list order"


@pytest.mark.parametrize("wide_first", [False, True], ids=["narrow-first", "wide-first"])
@budget(seconds=5.0, load="pure")
def test_of_solid_templates_cut_from_the_same_pixels_the_larger_wins(wide_first):
    """Both score 1 but for rounding, which differs from mark to mark: 12 textures, all won by the wider one."""
    winners = []
    for seed in range(12):
        tones = np.random.default_rng(seed).integers(0, 256, (60, 200), dtype=np.uint8)
        page = np.full((400, 600, 3), 255, np.uint8)
        page[100:160, 100:300] = np.asarray(Image.fromarray(tones[::6, ::6]).resize((200, 60)).convert("RGB"))
        narrow = badges.make_shape(page, _rect_pts(110, 104, 250, 156), 600, (1, 1, 1), solid=True)
        wide = badges.make_shape(page, _rect_pts(100, 100, 300, 160), 600, (2, 2, 2), solid=True)
        listed = [wide, narrow] if wide_first else [narrow, wide]
        winners.append([m.fill for m in badges.find(page, listed, 600).matches])
    assert winners == [[(2, 2, 2)]] * 12, "equal scores go to the template with the larger mask"


@budget(seconds=2.0, load="pure")
def test_an_exact_template_matches_its_own_page_reencoded_and_no_sibling():
    stamp = icon_stamp(mirrored=False)
    h, w = stamp.shape[:2]
    rng = np.random.default_rng(3)
    own = np.full((1000, 800, 3), 200, np.uint8)
    own[100 : 100 + h, 100 : 100 + w] = stamp
    noise = rng.integers(-70, 71, (h, w, 1))
    sibling = np.full_like(own, 255)
    sibling[300 : 300 + h, 200 : 200 + w] = np.clip(stamp.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    plain = badges.make_shape(own, _rect_pts(100, 100, 100 + w, 100 + h), 800, None, solid=True)
    exact = replace(plain, exact=True)
    assert badges.scaled(exact, 400).exact

    def hits(page: np.ndarray, badge: badges.Badge) -> list[badges.Match]:
        found = badges.find(page, [badge], 800)
        return found.matches + found.skipped

    buf = io.BytesIO()
    Image.fromarray(own).save(buf, "JPEG", quality=60)
    (again,) = hits(np.asarray(Image.open(buf).convert("RGB")), exact)
    assert again.grad >= badges.EXACT_GRAD_MIN
    (loose,) = hits(sibling, plain)
    assert badges.SOLID_GRAD_MIN <= loose.grad < badges.EXACT_GRAD_MIN
    assert hits(sibling, exact) == [], "no match at all, on plain ground too"
    narrow = badges.make_shape(own, _rect_pts(100, 100, 100 + w - 20, 100 + h), 800, None, solid=True)
    both = badges.find(sibling, [exact, narrow], 800)
    assert [m.badge for m in both.matches + both.skipped] == [1], "the exact one takes no mark from another template"
