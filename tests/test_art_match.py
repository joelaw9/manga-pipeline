"""The art match of 2 copies of a chapter (SPEC "Library copies", the same art)."""

import io

import pytest
from PIL import Image, ImageDraw

from manga_pipeline import art_match, library_copy

from tests import pages as fx
from tests.timing import budget

CUTS = (300, 700, 900, 1400)


def score(ours, theirs):
    return art_match.match(art_match.strip(ours), art_match.strip(theirs))


def lettered(pages):
    """Return the pages with a white balloon of text over part of each, as another translation has."""
    out = []
    for data in pages:
        page = Image.open(io.BytesIO(data)).convert("RGB")
        draw = ImageDraw.Draw(page)
        draw.ellipse((10, 10, 90, 60), fill="white", outline="black")
        draw.text((20, 28), "other words", fill="black")
        new = io.BytesIO()
        page.save(new, "JPEG", quality=70)
        out.append(new.getvalue())
    return out


@budget(load="fs")
def test_the_same_chapter_matches_across_slices_width_and_lettering():
    ours = lettered(fx.art_pages(1, (100, 650, 1400), width=230))
    assert present_score(ours, fx.art_pages(1, CUTS)) >= library_copy.SAME_ART["strip"]


@budget(load="fs")
def test_another_chapter_does_not_match():
    assert present_score(fx.art_pages(2, CUTS), fx.art_pages(1, CUTS)) < library_copy.SAME_ART["pages"]


def present_score(ours, theirs):
    found = score(ours, theirs)
    assert found is not None, "both copies hold enough art to compare"
    return found


@budget(load="fs")
@pytest.mark.parametrize(
    ("ours", "theirs"),
    [
        ((300,), CUTS),
        (CUTS, (150,)),
    ],
    ids=["ours-short", "theirs-short"],
)
def test_a_copy_too_short_gives_no_score(ours, theirs):
    assert score(fx.art_pages(1, ours), fx.art_pages(1, theirs)) is None


@budget(load="fs")
def test_a_blank_copy_gives_no_score():
    assert score([fx.png(Image.new("RGB", (160, 1400), "white"))], fx.art_pages(1, CUTS)) is None


@budget(load="fs")
def test_a_sliver_of_a_page_keeps_1_row():
    sliver = fx.png(Image.new("RGB", (800, 2), "white"))
    assert art_match.strip([sliver]).shape == (1, art_match.WIDTH)


@budget(load="pure")
def test_no_pages_are_refused():
    with pytest.raises(ValueError, match="no pages"):
        art_match.strip([])
