"""Badges (SPEC "Junk decisions": units, keys; junk/badges.py).

A person's box made a template, its key, and the matcher on pages. Fixtures are tiny crops of real aggregator marks:
  badge_likemanga_ink.png  "LikeManga.Ink" in gray on a black band (The Strongest Brave..., ch 138 p6, x 1000..1300)
  badge_mangastic9.png     "MangaStic9.com" in white with a gray outline on a light page (Serena ch 32)
"""

from typing import TYPE_CHECKING

import numpy as np
import pytest
from PIL import Image

from manga_pipeline import images
from manga_pipeline.junk import badges, chapter_scan, logo_units, marks

from tests import pages as fx
from tests.builders import present
from tests.timing import budget

if TYPE_CHECKING:
    from manga_pipeline.convert import plan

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
    found = badges.find(page, [badge], 1300)
    assert len(found) == 1, f"the mark pasted elsewhere is found once, got {found}"
    m = found[0]
    assert 455 <= m.tight[0] <= 470, f"found where it was pasted (x): {m.tight}"
    assert 298 <= m.tight[1] <= 306, f"found where it was pasted (y): {m.tight}"
    assert m.fill == (0, 0, 0), "the fill is the ring's colour"
    assert m.mask is None, "a match on a plain ground is filled flat, not inpainted"
    assert m.box == grown(m.tight, badges.PAD), "a flat blank box is the tight box grown by PAD"
    blanked = images.paint_blank(page, m.box, m.fill, m.mask)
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


@budget(seconds=1.0, load="pure")
def test_a_match_on_art_is_inpainted_under_its_grown_mask():
    mark = crop("badge_likemanga_ink.png")
    badge = badges.make(mark, INK_BOX, 1300, None)
    page = on_art(mark, (1300, 600), (400, 300))
    (m,) = badges.find(page, [badge], 1300)
    assert m.ring_frac < badges.FLAT_RING, f"the stripes make the ring not plain: {m.ring_frac}"
    assert m.box == grown(m.tight, badges.GROW), "an inpainted blank box is the tight box grown by GROW"
    assert badges.GROW >= 7, "a stamp's fringe reaches 7 px past its solid mask (chapter 7810): the mask covers it"
    mask = images.mask_of(present(m.mask), m.box)
    sides = [mask[:, 0], mask[:, -1], mask[0], mask[-1]]
    assert all(side.any() for side in sides), "the solid mask grown by GROW reaches every side of its blank box"
    painted = images.paint_blank(page, m.box, m.fill, m.mask)
    x0, y0, x1, y1 = m.box
    outside = np.ones(page.shape[:2], bool)
    outside[y0:y1, x0:x1] = False
    assert np.array_equal(painted[outside], page[outside]), "nothing outside the blank box changes"
    assert int(painted[y0:y1, x0:x1].max()) <= 125, "the gray mark is gone: only the stripes' values remain"


@budget(seconds=1.0, load="pure")
def test_a_match_at_the_page_corner_has_a_mask_the_size_of_its_clamped_box():
    mark = crop("badge_likemanga_ink.png")
    badge = badges.make(mark, INK_BOX, 1300, None)
    (inside,) = badges.find(on_page(mark, (1300, 600), (400, 300), (0, 0, 0)), [badge], 1300)
    dx, dy = inside.tight[0] - 400, inside.tight[1] - 300  # the mark's tight box in its crop
    tw, th = inside.tight[2] - inside.tight[0], inside.tight[3] - inside.tight[1]
    # its tight box alone at (1, 1), on stripes
    page = on_art(mark[dy - 1 : dy + th, dx - 1 : dx + tw], (1300, 600), (0, 0))
    (m,) = badges.find(page, [badge], 1300)
    assert m.box[:2] == (0, 0), f"the blank box is clamped at the corner: {m.box}"
    x0, y0, x1, y1 = m.box
    assert images.mask_of(present(m.mask), m.box).shape == (y1 - y0, x1 - x0), "the mask is cut as the box is"
    assert int(images.paint_blank(page, m.box, m.fill, m.mask)[y0:y1, x0:x1].max()) <= 125, "painted without error"


@budget(load="pure")
def test_a_hollow_outline_has_a_solid_mask():
    ring = np.zeros((20, 20), bool)
    ring[2:18, 2:18] = True
    ring[4:16, 4:16] = False
    assert badges.solid(ring)[2:18, 2:18].all(), "an outline's inside joins its blank mask"
    assert not badges.solid(ring)[:2].any(), "nothing outside the outline"


@budget(seconds=1.0, load="pure")
def test_scaled_with_the_chapter_width():
    mark = crop("badge_likemanga_ink.png")
    badge = badges.make(mark, INK_BOX, 1300, None)
    half = np.asarray(Image.fromarray(mark).resize((mark.shape[1] // 2, mark.shape[0] // 2), Image.Resampling.LANCZOS))
    page = on_page(half, (650, 400), (100, 100), (0, 0, 0))
    assert len(badges.find(page, [badge], 650)) == 1, "a chapter half as wide has the mark at half the size"


@budget(seconds=1.0, load="pure")
def test_no_match_on_flat_or_noisy_areas():
    badge = badges.make(crop("badge_likemanga_ink.png"), INK_BOX, 1300, None)
    gray = int(np.median(badge.luma[badge.mask]))
    flat = np.full((600, 1300, 3), gray, np.uint8)
    assert badges.find(flat, [badge], 1300) == [], "a flat patch of the mark's own colour is no match"
    rng = np.random.default_rng(7)
    noise = rng.integers(0, 256, (600, 1300, 1), dtype=np.uint8).repeat(3, axis=2)
    assert badges.find(noise, [badge], 1300) == [], "noise is no match"


@budget(seconds=1.0, load="pure")
def test_light_mark_two_instances_and_override():
    mark = crop("badge_mangastic9.png")
    badge = badges.make(mark, STIC_BOX, 800, None)
    page = np.full((900, 800, 3), 246, np.uint8)
    page[100 : 100 + mark.shape[0], 30 : 30 + mark.shape[1]] = mark
    page[600 : 600 + mark.shape[0], 400 : 400 + mark.shape[1]] = mark
    found = badges.find(page, [badge], 800)
    tops = sorted(m.tight[1] for m in found)
    assert len(found) == 2, f"both copies are found: {[m.tight for m in found]}"
    assert tops[0] < 200 < tops[1], f"the 2 matches are the 2 copies: {tops}"
    assert all(m.mask is None for m in found), "a match on a plain page is filled flat, not inpainted"
    over = badges.make(mark, STIC_BOX, 800, (10, 20, 30))
    by_over = badges.find(page, [over], 800)
    assert all(m.fill == (10, 20, 30) for m in by_over), "an override fills every match"
    assert all(m.mask is None for m in by_over), "a badge with an override has no mask: its box is filled"
    on_stripes = on_art(mark, (800, 900), (30, 100))
    assert all(m.mask is None for m in badges.find(on_stripes, [over], 800)), "an override fills even on art"


def found(page, box, tight=None, mask=None) -> badges.Found:
    return {
        "id": "b",
        "page": page,
        "tight": tight or box,
        "box": box,
        "fill": [0, 0, 0],
        "ring_frac": 1.0,
        "mask": mask,
    }


@budget(load="pure")
def test_a_logo_inside_a_badge_match_is_no_unit_of_its_own():
    logos: list[marks.Placed] = [
        {"page": 2, "tight": [12, 12, 30, 20]},
        {"page": 2, "tight": [5, 5, 30, 20]},
        {"page": 3, "tight": [12, 12, 30, 20]},
    ]
    hits = [found(2, [10, 10, 40, 30])]
    assert chapter_scan.unbadged(logos, hits) == logos[1:], "only a logo whose tight box the match's box covers goes"


@budget(load="pure")
def test_a_badge_match_on_a_dropped_or_cropped_away_area_gives_no_blank():
    edit: plan.PageLayoutEdit = {
        "split": False,
        "split_pages": None,
        "drop_pages": [1],
        "bands": [{"page": 2, "box": [0, 100, 600, 800]}],
        "join": [],
    }
    survives = logo_units.page_survives(edit)
    hits = [found(1, [0, 0, 10, 10]), found(2, [0, 0, 10, 10]), found(2, [0, 200, 10, 210])]
    kept = [h for h in hits if survives(h)]
    assert chapter_scan.badge_blanks(kept) == [{"page": 2, "box": [0, 200, 10, 210], "fill": [0, 0, 0]}], (
        "a match on a dropped page, or outside its page's kept crop, is no blank"
    )
    assert chapter_scan.badge_notes(kept) == ["junk: badge blank page 2 box 0,200,10,210 fill 0,0,0 ring 100%"], (
        "1 note per blank"
    )
    masked = [found(2, [0, 0, 2, 1], mask="m")]
    assert chapter_scan.badge_blanks(masked) == [{"page": 2, "box": [0, 0, 2, 1], "fill": [0, 0, 0], "mask": "m"}], (
        "a match's mask goes into its blank"
    )
    assert chapter_scan.badge_notes(masked) == ["junk: badge blank page 2 box 0,0,2,1 inpaint ring 100%"], (
        "an inpainted blank's note says so"
    )
