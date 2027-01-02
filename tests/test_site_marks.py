"""Site marks lifted off manga pages (convert/site_marks.py, plan.add_lifts; SPEC "Conversion", Site marks).

The stamps are the shipped one, put on synthetic art by the overlay formula (tests/site_marks_pages.py), so the art
under them is known.
"""

import dataclasses

import numpy as np
import pytest
from PIL import Image

from manga_pipeline.convert import image, plan, site_marks

from tests import site_marks_pages as sp
from tests.builders import present
from tests.convert_pages import Chapter, png
from tests.fakes import convert as fake
from tests.timing import budget

GIVEN_BACK = 5.0  # levels off the art on average under a stamp (0.7 to 3.1 in the first run)
PAPER, LINE, TONE = 2.0, 10.0, 15.0  # the same per kind of art (at most 0.4, 6.3 and 11.1 in the first run)


def off(got, one):
    """Return how far the page is from the art under the stamp, in levels on average."""
    return float(np.abs(got.astype(int) - one.art)[one.covered].mean())


def off_by_kind(got, one):
    """Return whether the paper, the lines and the tones under the stamp are each within their limit (or absent)."""
    tone = one.art[..., 0]
    kinds = ((tone == 255, PAPER), (tone < 30, LINE), ((tone >= 30) & (tone < 255), TONE))
    far = np.abs(got.astype(int) - one.art).mean(axis=2)
    return tuple(not (one.covered & kind).any() or far[one.covered & kind].mean() < limit for kind, limit in kinds)


def lifted(solution, pages):
    """Return {page name: the page with its lifts applied} of the solution."""
    out = {}
    for one in solution.lifts:
        out[one.page] = site_marks.lift(out.get(one.page, pages[int(one.page[:3]) - 1].page), one)
    return out


# ---------------------------------------------------------------- find


@budget(3.0, load="fs")
def test_a_stamp_is_found_where_it_is(tmp_path):
    (found,) = site_marks.find(sp.stamp(sp.art(3)).save(tmp_path / "001.png"))
    assert found.page == "001.png"
    assert found.score > 0.9
    x, y = found.affine[:, 2] + (found.x, found.y)
    assert (round(x), round(y)) == sp.AT


@budget(3.0, load="fs")
def test_a_page_without_a_stamp_has_none(tmp_path):
    Image.fromarray(sp.art(3)).save(tmp_path / "001.png")
    assert site_marks.find(tmp_path / "001.png") == []


@budget(3.0, load="fs")
def test_a_stamp_cut_by_the_pages_edge_is_found(tmp_path):
    (found,) = site_marks.find(sp.stamp(sp.art(7), (-50, 180)).save(tmp_path / "001.png"))
    assert not found.on_page.all(), "the crop leaves the page"
    assert found.x + found.affine[0, 2] == pytest.approx(-50, abs=1)


@budget(10.0, load="fs")
def test_every_stamp_of_a_tall_page_is_found(tmp_path):
    tops = [200 + 1200 * i for i in range(8)]  # over 3 search windows
    page = sp.art(3, (500, 9400))
    for top in tops:
        page = sp.stamp(page, (150, top)).page
    Image.fromarray(page).save(tmp_path / "001.png")
    found = site_marks.find(tmp_path / "001.png")
    assert sorted(round(p.y + p.affine[1, 2]) for p in found) == pytest.approx(tops, abs=1)


@budget(1.0, load="fs")
def test_a_page_too_small_for_the_stamp_has_none(tmp_path):
    Image.new("RGB", (30, 40), "white").save(tmp_path / "001.png")
    assert site_marks.find(tmp_path / "001.png") == []


@budget(load="fs")
def test_a_missing_picture_or_1_that_does_not_fit_is_an_error_naming_it(tmp_path):
    Image.new("L", (100, 20)).save(tmp_path / "small.png")
    with pytest.raises(OSError, match=r"gone\.png"):
        site_marks.read_stamp(tmp_path / "gone.png", site_marks.OUTLINE)
    with pytest.raises(ValueError, match=r"small\.png"):
        site_marks.read_stamp(tmp_path / "small.png", site_marks.OUTLINE)


# ---------------------------------------------------------------- solve and lift


@budget(15.0)
def test_the_art_comes_back_and_nothing_else_changes():
    pages = sp.stamped(8)
    solution = site_marks.solve([sp.place(i, one) for i, one in enumerate(pages)])
    assert solution.left == []
    done = lifted(solution, pages)
    assert len(done) == len(pages)
    for name, got in done.items():
        one = pages[int(name[:3]) - 1]
        assert off(one.page, one) > 10 * GIVEN_BACK
        assert off(got, one) < GIVEN_BACK
        assert off_by_kind(got, one) == (True, True, True), "paper, lines and tones each come back"
        assert np.array_equal(got[~one.covered], one.page[~one.covered]), "only the outline and its 2 px rim change"


@budget(5.0)
def test_6_stamps_are_too_few():
    solution = site_marks.solve([sp.place(i, one) for i, one in enumerate(sp.stamped(6))])
    assert solution.lifts == []
    assert sorted(solution.left) == [f"{i:03d}.png" for i in range(1, 7)]


@budget(15.0)
def test_stamps_half_a_pixel_off_either_way_are_1_group():
    whole, right, left = sp.AT, (sp.AT[0] + 0.49, sp.AT[1]), (sp.AT[0] - 0.49, sp.AT[1])
    at = [whole] * 7 + [right, left] * 4
    pages = [sp.stamp(sp.art(i + 1), where) for i, where in enumerate(at)]
    places = [sp.place(i, *one) for i, one in enumerate(zip(pages, at, strict=True))]
    solution = site_marks.solve(places)
    assert solution.left == []
    assert max(off(got, pages[int(name[:3]) - 1]) for name, got in lifted(solution, pages).items()) < GIVEN_BACK


@budget(15.0)
def test_a_group_out_of_range_is_left_whole():
    # black and white pages in turn, under a stamp that lets through far more than the shipped one
    papers = [np.full((*sp.SIZE[::-1], 3), 255 * (i % 2), np.uint8) for i in range(8)]
    pages = [sp.stamp(paper, through=0.8) for paper in papers]
    solution = site_marks.solve([sp.place(i, one) for i, one in enumerate(pages)])
    assert solution.lifts == []
    assert len(solution.left) == len(pages)


@budget(15.0)
def test_1_stamp_out_of_range_is_left_and_the_others_lifted():
    pages = sp.stamped(8)
    pages[4] = sp.stamp(sp.art(5), light_add=-60)
    solution = site_marks.solve([sp.place(i, one) for i, one in enumerate(pages)])
    assert solution.left == ["005.png"]
    assert len(solution.lifts) == 7


@budget(15.0)
def test_a_stamp_with_nothing_of_it_on_the_page_is_left():
    places = [sp.place(i, one) for i, one in enumerate(sp.stamped(8))]
    places[2] = dataclasses.replace(places[2], on_page=np.zeros_like(places[2].on_page))
    solution = site_marks.solve(places)
    assert solution.left == ["003.png"]
    assert len(solution.lifts) == 7
    assert site_marks.solve(places[:7]).lifts == [], "it does not count toward the 7"


@budget(15.0)
@pytest.mark.parametrize("ratio", [0.45, 0.55, 1.0])
@pytest.mark.parametrize(
    ("tone", "dark"),
    [
        (205, (0, 1, 0, 1)),
        (170, (0, 1, 0, 1)),
        (40, (0, 1, 0, 1)),
        (170, (0, 1, 0.5, 1)),
        (40, (0, 0.3, 0, 1)),
        (40, (0.7, 1, 0, 1)),
        (0, (0.9, 1, 0, 1)),
    ],
    ids=["all light gray", "all gray", "all dark", "right half", "top", "bottom", "a border under the plate"],
)
def test_stamps_with_the_same_dark_art_under_all_of_them_are_left(monkeypatch, tone, dark, ratio):
    monkeypatch.setattr(sp, "RATIO", ratio)
    ys, xs = np.nonzero(sp.stamp(np.full((420, 500, 3), 255, np.uint8)).covered)
    (y, h), (x, w) = (ys.min(), np.ptp(ys)), (xs.min(), np.ptp(xs))
    top, bottom, left, right = dark
    box = (slice(y + int(h * top), y + int(h * bottom) + 1), slice(x + int(w * left), x + int(w * right) + 1))
    pages = []
    for i in range(1, 9):
        art = np.full((420, 500, 3), 255, np.uint8)
        art[box] = sp.art(i)[box] * (tone / 255)
        pages.append(sp.stamp(art))
    solution = site_marks.solve([sp.place(i, one) for i, one in enumerate(pages)])
    assert solution.lifts == [], "the light cannot be told from the art"
    assert len(solution.left) == len(pages)


@budget(15.0)
@pytest.mark.parametrize(
    ("ratio", "at"),
    [
        (0.45, (150, 180)),
        (0.55, (150, 180)),
        (0.45, (150.45, 180)),
        (0.7, (150.45, 180)),
        (1.0, (150, 180.45)),
        (1.0, (150.49, 180.49)),
    ],
)
def test_stamps_of_any_size_and_place_are_lifted(monkeypatch, ratio, at):
    monkeypatch.setattr(sp, "RATIO", ratio)
    solution = site_marks.solve([sp.place(i, one, at) for i, one in enumerate(sp.stamped(8, at))])
    assert len(solution.lifts) == 8


@budget(15.0)
@pytest.mark.parametrize(("ratio", "at"), [(0.55, (150, 180)), (0.7, (150.45, 180)), (0.7, (150.3, 180.4))])
def test_stamps_the_search_places_a_part_of_a_pixel_off_are_lifted(monkeypatch, tmp_path, ratio, at):
    monkeypatch.setattr(sp, "RATIO", ratio)
    pages = [one.save(tmp_path / f"{i:03d}.png") for i, one in enumerate(sp.stamped(8, at), 1)]
    places = [place for page in pages for place in site_marks.find(page)]
    assert len(places) >= site_marks.MIN_GROUP
    assert len(site_marks.solve(places).lifts) == len(places)


@budget(15.0)
def test_opaque_stamps_are_left():
    white = np.full((420, 500, 3), 255, np.uint8)
    letters = (sp.stamp(np.zeros_like(white)).page / (1 - site_marks.THROUGH)).clip(0, 255).astype(np.uint8)
    pages = []
    for i in range(1, 9):
        one = sp.stamp(sp.art(i))
        pages.append(one._replace(page=np.where(one.covered[..., None], letters, one.art).astype(np.uint8)))
    solution = site_marks.solve([sp.place(i, one) for i, one in enumerate(pages)])
    assert solution.lifts == [], "no art shows through: a lift would paint the stamp black"
    assert len(solution.left) == len(pages)


@budget(15.0)
@pytest.mark.parametrize("cut", [50, 55, 75, 105])
def test_stamps_the_pages_edge_cuts_are_lifted(cut):
    pages, places = sp.stamped(8), []
    for i, one in enumerate(pages):
        page, on_page = one.page.copy(), np.ones(one.page.shape[:2], dtype=bool)
        page[:, : sp.AT[0] + cut], on_page[:, : sp.AT[0] + cut] = 128, False
        places.append(dataclasses.replace(sp.place(i, one), crop=page, on_page=on_page))
    solution = site_marks.solve(places)
    assert solution.left == []
    assert len(solution.lifts) == len(pages)


# ---------------------------------------------------------------- the lifts in a plan

STAMP_BOX = (20, 30, 60, 50)


def flat_lift(page="001.png"):
    """Return a lift of an even stamp over STAMP_BOX."""
    x0, y0, x1, y1 = STAMP_BOX
    shape = (y1 - y0, x1 - x0)
    light, through = np.full(shape, 100, np.float32), np.full(shape, 0.5, np.float32)
    return site_marks.Lift(page, x0, y0, light, through)


def under(path):
    """Return the mean colour in STAMP_BOX of the image at path."""
    x0, y0, x1, y1 = STAMP_BOX
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))[y0:y1, x0:x1].mean(axis=(0, 1)).tolist()


def flat_chapter(tmp_path):
    """Return a chapter of 2 even gray pages: 150 under the lift comes back as 100."""
    return Chapter(tmp_path, [(f"00{i}.png", png(Image.new("RGB", (96, 128), (150, 150, 150)))) for i in (1, 2)])


def blank(box):
    return {
        "version": 1,
        "ops": [
            {
                "op": "blank",
                "page": 0,
                "box": box,
                "fill": [200, 30, 30],
                "cause": {"kind": "unit", "unit": 1, "decision": 1, "rule": None},
            }
        ],
    }


@budget(load="pool")
@pytest.mark.parametrize(("score", "outcome", "suffix"), [(90.0, "avif", ".avif"), (50.0, "lossless", ".png")])
def test_both_outcomes_hold_the_lifted_page(tmp_path, score, outcome, suffix):
    fake.SCORE[0] = lambda _ref, _dec: score
    ch = flat_chapter(tmp_path)
    p, covered = plan.add_lifts(ch.plan(), [flat_lift()])
    rec = ch.run(plan.routes(p))
    assert (rec["outcome"], present(rec.get("reshape"))["kind"], rec["blanked"], covered) == (outcome, "lift", [], [])
    assert under(ch.out / f"001{suffix}") == pytest.approx([100] * 3, abs=2)
    assert under(ch.out / f"002{suffix}") == pytest.approx([150] * 3, abs=2), "a page with no lift is as it was"


@budget(load="pool")
def test_a_blank_elsewhere_is_painted_beside_the_lift(tmp_path):
    ch = flat_chapter(tmp_path)
    p, covered = plan.add_lifts(ch.plan(blank([0, 60, 30, 90])), [flat_lift()])
    assert covered == []
    painted = image.paint_pages(
        p, ch.x, tmp_path / "painted", each=lambda fn, names: image.on_pages(fn, names, workers=2)
    )["001.png"]
    with Image.open(painted) as im:
        assert im.convert("RGB").getpixel((10, 70)) == (200, 30, 30)
    assert under(painted) == [100, 100, 100]
    rec = ch.run(plan.routes(p))
    assert (present(rec.get("reshape"))["kind"], rec["blanked"]) == ("blank", ["001.png"])


@budget(load="pool")
@pytest.mark.parametrize(("box", "painted"), [([20, 30, 60, 70], False), ([20, 30, 60, 71], True)])
def test_a_blank_half_on_a_lifted_mark_is_not_painted(tmp_path, box, painted):
    ch = flat_chapter(tmp_path)
    p, covered = plan.add_lifts(ch.plan(blank(box)), [flat_lift()])
    assert bool(p.edits["blank"]) == painted
    assert len(covered) == (not painted)


@budget(load="pool")
def test_a_blank_on_another_page_than_the_lift_is_painted(tmp_path):
    p, covered = plan.add_lifts(flat_chapter(tmp_path).plan(blank(list(STAMP_BOX))), [flat_lift("002.png")])
    assert len(p.edits["blank"]) == 1
    assert covered == []


@budget(load="pool")
def test_a_plan_with_no_lift_is_as_it_was(tmp_path):
    p = flat_chapter(tmp_path).plan()
    assert plan.add_lifts(p, []) == (p, [])


# ---------------------------------------------------------------- the lift at a page's edge


@budget()
def test_a_lift_leaving_the_page_changes_the_part_on_it():
    page = np.full((40, 50, 3), 150, np.uint8)
    one = dataclasses.replace(flat_lift(), x=-20, y=30)
    got = site_marks.lift(page, one)
    assert (got[30:, :20] == 100).all()
    assert (got[:30] == 150).all()
    assert (got[:, 20:] == 150).all()
