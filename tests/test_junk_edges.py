"""Straight horizontal edge rows (SPEC "Junk decisions", decision commands: `junk cut --spans` edges)."""

import numpy as np
import pytest
from PIL import Image

from manga_pipeline.junk import edges

from tests.timing import budget

W = 200


def image(rows):
    return Image.fromarray(np.vstack(rows).astype(np.uint8))


def flat(h, level):
    return np.full((h, W, 3), level, np.uint8)


def noise(h, mean, sd, seed=1):
    rng = np.random.default_rng(seed)
    return np.clip(mean + rng.normal(0, sd, (h, W, 1)), 0, 255).repeat(3, axis=2)


def rows_of(found):
    return [r for r, _ in found]


@budget()
def test_a_black_banner_over_dark_art_gives_its_exact_row():
    """Chapter 29977: a black banner (level 0) glued to dark speckled art (12 +- 8), an edge the hand scripts missed."""
    found = edges.edge_rows(image([flat(200, 0), noise(200, 12, 8)]), 0, 400)
    assert rows_of(found) == [200], "the first art row is listed, exactly"
    assert found[0][1] >= edges.MIN_SCORE, "with its score"


@budget()
def test_a_card_under_textured_art_is_listed_and_a_slanted_art_edge_is_not():
    art = noise(300, 120, 40, seed=2)
    yy, xx = np.mgrid[0:300, 0:W]
    art[yy > xx + 50] = 30  # a slanted edge inside the art
    found = edges.edge_rows(image([art, flat(200, 235)]), 0, 500)
    assert rows_of(found) == [300], "only the straight row where the card starts"


@budget()
@pytest.mark.parametrize("n", [40, 60, 100])
def test_a_fade_is_no_edge(n):
    fade = np.linspace(0, 255, n)[:, None, None].repeat(W, 1).repeat(3, 2)
    found = edges.edge_rows(image([flat(50, 0), fade, flat(50, 255)]), 50 + 2, 50 + n - 2)
    assert found == [], "a fade's rows change alike: no row stands above its neighbours by the margin"


@budget()
def test_a_slanted_edge_and_a_1px_rule_alone_are_no_edge():
    yy, xx = np.mgrid[0:300, 0:W]
    slant = ((yy > xx + 50) * 200)[:, :, None].repeat(3, 2)
    assert edges.edge_rows(image([slant]), 0, 300) == [], "a slant peaks at a different row in each column"
    rule = flat(200, 255)
    rule[100] = 0
    assert edges.edge_rows(image([rule]), 0, 200) == [], "a 1-row line is no boundary between 2 regions"


@budget()
@pytest.mark.parametrize("h", [0, 1, 4, 2 * edges.CONTEXT])
def test_a_short_image_lists_nothing(h):
    assert edges.edge_rows(image([flat(h, 0)]), 0, h) == [], "no row has its windows inside the image"


@budget()
def test_of_2_edges_under_8_rows_apart_only_the_stronger_is_listed():
    im = image([flat(100, 0), flat(5, 200), flat(95, 120)])
    assert rows_of(edges.edge_rows(im, 0, 200)) == [100], "the weaker edge at 105 is no column peak beside 100's"


@budget()
def test_rows_outside_the_rows_asked_are_not_listed():
    """Rows outside [lo, hi) score 0 before rows are picked: they are neither listed nor suppress a row inside."""
    im = image([flat(100, 0), flat(20, 250), flat(80, 120)])  # 100: strong; 120: weaker, 20 rows below
    assert rows_of(edges.edge_rows(im, 0, 200)) == [100, 120], "both, 20 rows apart"
    assert rows_of(edges.edge_rows(im, 114, 200)) == [120], "lo past the strong edge keeps the weaker one"
    assert rows_of(edges.edge_rows(im, 101, 120)) == [], "an edge at lo - 1 or at hi is not given as its neighbour"


@budget()
@pytest.mark.parametrize("gap", [9, 10])
def test_an_edge_more_than_8_rows_inside_the_rows_asked_is_listed(gap):
    """A band starting a span: the span's start edge, outside the rows asked, does not hide the band's foot 9 in."""
    im = image([flat(100, 255), noise(gap, 30, 8), noise(100, 160, 8, seed=3)])
    assert rows_of(edges.edge_rows(im, 101, 100 + gap + 100)) == [100 + gap], "the band's foot, exactly"
