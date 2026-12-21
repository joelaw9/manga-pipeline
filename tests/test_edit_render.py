"""Exact-pixel render and plan tests for every redesigned `edit.Edit` operation (Phase 4 PR 4.5a).

Uses lossless PNG sources with hand-made solid colour row bands so every surviving pixel, stack order, crop, merge,
stitched/resliced divide, blank, and Telea infill is verified exactly on both the rendered-AVIF input PNGs and the
rendered-lossless output PNGs (A7, Decision 4.4).
"""

import numpy as np
import pytest
from PIL import Image

from manga_pipeline import edit, images
from manga_pipeline.convert import image, plan

from tests.convert_pages import Chapter, png
from tests.fakes import convert as fake
from tests.timing import budget


def _unit_cause(unit: int = 1, decision: int = 10) -> edit.UnitCause:
    return {"kind": "unit", "unit": unit, "decision": decision, "rule": None}


def _stripe_img(bands: list[tuple[int, tuple[int, int, int]]], width: int = 20) -> Image.Image:
    """Build an RGB image stacked from `(height, (r, g, b))` horizontal bands."""
    total_h = sum(h for h, _ in bands)
    arr = np.zeros((total_h, width, 3), dtype=np.uint8)
    y = 0
    for h, rgb in bands:
        arr[y : y + h, :, :] = rgb
        y += h
    return Image.fromarray(arr, "RGB")


def _arr(path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"))


def _make_edit(*ops: edit.EditOp) -> edit.Edit:
    return {"version": 1, "ops": list(ops)}


# ---------------------------------------------------------------- 1. pages remove_page


@budget(load="fs")
def test_pages_remove_page_drops_target_and_keeps_cover(tmp_path):
    cov = _stripe_img([(10, (10, 20, 30))])
    p1 = _stripe_img([(10, (200, 0, 0))])
    p2 = _stripe_img([(10, (0, 200, 0))])
    p3 = _stripe_img([(10, (0, 0, 200))])
    ch = Chapter(
        tmp_path,
        [("000_cover.png", png(cov)), ("001.png", png(p1)), ("002.png", png(p2)), ("003.png", png(p3))],
    )
    e = _make_edit({"op": "remove_page", "page": 2, "cause": _unit_cause()})
    p = ch.plan(e, layout="pages")
    assert [d["page"] for d in p.edits["drop"]] == ["002.png"]
    assert [q["name"] for q in p.kept()] == ["000_cover.png", "001.png", "003.png"]
    assert not plan.edit_renders(p.edits)


# ---------------------------------------------------------------- 2. pages remove_rows (top, bottom, mid, multi)


@budget(load="fs")
def test_pages_remove_rows_top_bottom_mid_and_multiple_stack_without_synthetic_white(tmp_path):
    # Page 0: top removal [0, 6)
    p0 = _stripe_img([(6, (255, 0, 0)), (14, (10, 100, 10))])
    # Page 1: bottom removal [12, 20)
    p1 = _stripe_img([(12, (20, 20, 200)), (8, (255, 0, 0))])
    # Page 2: mid-page removal [6, 14) -> Decision 4.4: stack remaining directly, 0 white rows added
    p2 = _stripe_img([(6, (30, 150, 30)), (8, (255, 0, 0)), (6, (150, 30, 150))])
    # Page 3: multiple removals [0, 4) and [10, 14) -> keeps [4, 10) and [14, 20)
    p3 = _stripe_img([(4, (255, 0, 0)), (6, (10, 200, 200)), (4, (255, 0, 0)), (6, (200, 200, 10))])
    ch = Chapter(
        tmp_path,
        [("001.png", png(p0)), ("002.png", png(p1)), ("003.png", png(p2)), ("004.png", png(p3))],
    )
    e = _make_edit(
        {"op": "remove_rows", "page": 0, "rows": [0, 6], "cause": _unit_cause(1)},
        {"op": "remove_rows", "page": 1, "rows": [12, 20], "cause": _unit_cause(2)},
        {"op": "remove_rows", "page": 2, "rows": [6, 14], "cause": _unit_cause(3)},
        {"op": "remove_rows", "page": 3, "rows": [0, 4], "cause": _unit_cause(4)},
        {"op": "remove_rows", "page": 3, "rows": [10, 14], "cause": _unit_cause(5)},
    )
    p = ch.plan(e, layout="pages")
    assert plan.edit_renders(p.edits)
    rendered = image.render(p, ch.x, ch.rendered_dir)
    assert len(rendered) == 4
    assert np.array_equal(_arr(rendered[0]), np.asarray(_stripe_img([(14, (10, 100, 10))])))
    assert np.array_equal(_arr(rendered[1]), np.asarray(_stripe_img([(12, (20, 20, 200))])))
    assert np.array_equal(_arr(rendered[2]), np.asarray(_stripe_img([(6, (30, 150, 30)), (6, (150, 30, 150))])))
    assert np.array_equal(_arr(rendered[3]), np.asarray(_stripe_img([(6, (10, 200, 200)), (6, (200, 200, 10))])))


# ---------------------------------------------------------------- 3. pages merge (2- & 3-page chain + remove_rows)


@budget(load="fs")
def test_pages_merge_chains_surviving_slices_exactly(tmp_path):
    p0 = _stripe_img([(6, (20, 40, 60)), (4, (255, 0, 0)), (6, (60, 40, 20))])
    p1 = _stripe_img([(5, (100, 120, 140))])
    p2 = _stripe_img([(4, (255, 0, 0)), (5, (160, 180, 200))])
    p3 = _stripe_img([(7, (50, 200, 50))])
    ch = Chapter(
        tmp_path,
        [("001.png", png(p0)), ("002.png", png(p1)), ("003.png", png(p2)), ("004.png", png(p3))],
    )
    e = _make_edit(
        {"op": "remove_rows", "page": 0, "rows": [6, 10], "cause": _unit_cause(1)},
        {"op": "remove_rows", "page": 2, "rows": [0, 4], "cause": _unit_cause(2)},
        {"op": "merge", "page": 0, "sliver": 1, "cause": {"kind": "cleanup", "reason": "slice"}},
        {"op": "merge", "page": 1, "sliver": 2, "cause": {"kind": "cleanup", "reason": "halved"}},
    )
    p = ch.plan(e, layout="pages")
    assert len(p.render) == 2
    rendered = image.render(p, ch.x, ch.rendered_dir)
    want_0 = _stripe_img([(6, (20, 40, 60)), (6, (60, 40, 20)), (5, (100, 120, 140)), (5, (160, 180, 200))])
    assert np.array_equal(_arr(rendered[0]), np.asarray(want_0))
    assert np.array_equal(_arr(rendered[1]), np.asarray(p3))
    assert plan.reshaped(ch.measured, e, None) == 2


# ---------------------------------------------------------------- 4. pages divide stitched (pages=None)


@budget(load="fs")
def test_pages_divide_stitched_sums_surviving_heights_per_image(tmp_path):
    # Page 0 dropped; Page 1 is 2-page-tall stitched with mid-page junk removed (surviving 30+30 = 60 px -> 2 pages);
    # Page 2 is 30 px -> 1 page. Total kept = 90 px, aspect 1.5 at width 20 (<= stitched_ratio 1.8) -> page_h 30.
    p0 = _stripe_img([(30, (255, 0, 0))], width=20)
    p1 = _stripe_img([(30, (10, 100, 200)), (20, (255, 0, 0)), (30, (200, 100, 10))], width=20)
    p2 = _stripe_img([(30, (50, 180, 90))], width=20)
    ch = Chapter(tmp_path, [("001.png", png(p0)), ("002.png", png(p1)), ("003.png", png(p2))])
    e = _make_edit(
        {"op": "remove_page", "page": 0, "cause": _unit_cause(1)},
        {"op": "remove_rows", "page": 1, "rows": [30, 50], "cause": _unit_cause(2)},
        {"op": "divide", "pages": None, "cause": {"kind": "cleanup", "reason": "stitched"}},
    )
    p = ch.plan(e, layout="pages", page_aspect=[1.5])
    assert p.edits["split"] is not None
    assert p.edits["split"]["cuts"] == [0, 30, 60, 90]
    assert p.edits["split"]["resliced"] is None
    rendered = image.render(p, ch.x, ch.rendered_dir)
    assert len(rendered) == 3
    assert np.array_equal(_arr(rendered[0]), np.asarray(_stripe_img([(30, (10, 100, 200))], width=20)))
    assert np.array_equal(_arr(rendered[1]), np.asarray(_stripe_img([(30, (200, 100, 10))], width=20)))
    assert np.array_equal(_arr(rendered[2]), np.asarray(_stripe_img([(30, (50, 180, 90))], width=20)))
    # 2 kept source images became 3 output pages -> reshaped = 2 - 3 = -1
    assert plan.reshaped(ch.measured, e, [1.5]) == -1


# ---------------------------------------------------------------- 5. pages divide re-sliced (pages=N)


@budget(load="fs")
def test_pages_divide_resliced_intersects_original_cuts_and_drops_empty_slice(tmp_path):
    # Unedited stack: 2 pages of 60 px each = 120 px, resliced into 3 equal slices: [0,40), [40,80), [80,120).
    # Remove [0, 40) from page 0 (drops slice 0 entirely) and remove [10, 20) from page 1 (original rows [70, 80) ->
    # slice 1 shrinks from 40 px to 30 px: [40, 60) from p0 + [60, 70) from p1; slice 2 stays 40 px: [80, 120)).
    p0 = _stripe_img([(40, (255, 0, 0)), (20, (10, 20, 200))], width=20)
    p1 = _stripe_img([(10, (20, 200, 20)), (10, (255, 0, 0)), (40, (200, 20, 20))], width=20)
    ch = Chapter(tmp_path, [("001.png", png(p0)), ("002.png", png(p1))])
    e = _make_edit(
        {"op": "remove_rows", "page": 0, "rows": [0, 40], "cause": _unit_cause(1)},
        {"op": "remove_rows", "page": 1, "rows": [10, 20], "cause": _unit_cause(2)},
        {"op": "divide", "pages": 3, "cause": {"kind": "cleanup", "reason": "resliced"}},
    )
    p = ch.plan(e, layout="pages")
    assert p.edits["split"] is not None
    assert p.edits["split"]["resliced"] == 3
    assert p.edits["split"]["cuts"] == [0, 30, 70]
    rendered = image.render(p, ch.x, ch.rendered_dir)
    assert len(rendered) == 2
    assert np.array_equal(_arr(rendered[0]), np.asarray(_stripe_img([(20, (10, 20, 200)), (10, (20, 200, 20))])))
    assert np.array_equal(_arr(rendered[1]), np.asarray(_stripe_img([(40, (200, 20, 20))])))
    assert plan.reshaped(ch.measured, e, None) == 0


# ---------------------------------------------------------------- 6. strip remove_page and remove_rows


@budget(load="fs")
def test_strip_remove_page_and_remove_rows_cut_exact_rows(tmp_path):
    # Make a 3-page strip tall enough to satisfy strip.cut_strip (> min_page or single slice)
    p0 = _stripe_img([(200, (255, 0, 0))], width=20)
    p1 = _stripe_img([(100, (255, 0, 0)), (500, (20, 120, 220)), (100, (220, 120, 20))], width=20)
    p2 = _stripe_img([(500, (80, 200, 80))], width=20)
    ch = Chapter(tmp_path, [("001.png", png(p0)), ("002.png", png(p1)), ("003.png", png(p2))])
    e = _make_edit(
        {"op": "remove_page", "page": 0, "cause": _unit_cause(1)},
        {"op": "remove_rows", "page": 1, "rows": [0, 100], "cause": _unit_cause(2)},
    )
    p = ch.plan(e, layout="strip")
    assert p.edits["strip"] is not None
    assert p.edits["strip"]["kept"] == [(300, 1400)]
    rendered = image.render(p, ch.x, ch.rendered_dir)
    got = np.concatenate([_arr(path) for path in rendered], axis=0)
    want = np.asarray(_stripe_img([(500, (20, 120, 220)), (100, (220, 120, 20)), (500, (80, 200, 80))], width=20))
    assert np.array_equal(got, want)


# ---------------------------------------------------------------- 7. blank (box + flat masked) on AVIF & lossless


@budget(load="pool")
def test_blank_box_and_masked_flat_apply_on_both_avif_and_rendered_lossless(tmp_path, monkeypatch):
    monkeypatch.setattr(image, "MAX_SIZE_RATIO", 100.0)
    base_arr = np.full((24, 24, 3), 180, dtype=np.uint8)
    base_arr[4:10, 4:10] = (255, 0, 0)  # box-blanked area
    base_arr[14:20, 14:20] = (0, 0, 255)  # masked-blanked area
    mask = np.zeros((6, 6), dtype=bool)
    mask[1:5, 2:4] = True
    mask_txt = images.mask_text(mask)
    e = _make_edit(
        {"op": "blank", "page": 0, "box": [4, 4, 10, 10], "fill": [10, 20, 30], "cause": _unit_cause(1)},
        {
            "op": "blank",
            "page": 0,
            "box": [14, 14, 20, 20],
            "fill": [40, 50, 60],
            "mask": mask_txt,
            "cause": _unit_cause(2),
        },
    )
    expected = images.paint_blank(base_arr, [4, 4, 10, 10], [10, 20, 30], None, flat=False)
    expected = images.paint_blank(expected, [14, 14, 20, 20], [40, 50, 60], mask_txt, flat=True)

    # AVIF path: rendered intermediate PNG fed to avifenc has exact blanked pixels
    ch_avif = Chapter(tmp_path / "avif", [("001.png", png(Image.fromarray(base_arr, "RGB")))])
    p_avif = ch_avif.plan(e, layout="pages")
    assert plan.edit_renders(p_avif.edits)
    rec_avif = ch_avif.run(p_avif)
    assert rec_avif["outcome"] == "avif"
    assert np.array_equal(_arr(ch_avif.rendered_dir / "001.png"), expected)

    # Rendered-lossless path (A7): output PNG has exact blanked pixels
    fake.SCORE[0] = lambda _ref, _dec: 50.0
    ch_ll = Chapter(tmp_path / "lossless", [("001.png", png(Image.fromarray(base_arr, "RGB")))])
    p_ll = ch_ll.plan(e, layout="pages")
    rec_ll = ch_ll.run(p_ll)
    assert rec_ll["outcome"] == "lossless"
    assert np.array_equal(_arr(ch_ll.out / "001.png"), expected)


# ---------------------------------------------------------------- 8. infill (Telea, flat=False) on AVIF & lossless


@budget(load="pool")
def test_infill_applies_telea_on_both_avif_and_rendered_lossless(tmp_path, monkeypatch):
    monkeypatch.setattr(image, "MAX_SIZE_RATIO", 100.0)
    rng = np.random.default_rng(7)
    base_arr = np.repeat(np.linspace(40, 200, 24, dtype=np.uint8)[:, None], 24, axis=1)
    base_rgb = np.dstack([base_arr, base_arr, rng.integers(80, 160, (24, 24), dtype=np.uint8)])
    base_rgb[10:14, 10:14] = (255, 0, 255)  # watermark to inpaint
    mask = np.zeros((8, 8), dtype=bool)
    mask[2:6, 2:6] = True
    mask_txt = images.mask_text(mask)
    e = _make_edit({"op": "infill", "page": 0, "box": [8, 8, 16, 16], "mask": mask_txt, "cause": _unit_cause(1)})
    expected = images.paint_blank(base_rgb, [8, 8, 16, 16], [0, 0, 0], mask_txt, flat=False)
    assert not np.array_equal(expected[10:14, 10:14], base_rgb[10:14, 10:14]), "mask pixels changed"
    assert not np.array_equal(expected[10:14, 10:14], np.zeros((4, 4, 3), dtype=np.uint8)), "not flat filled with 0"

    ch_avif = Chapter(tmp_path / "avif", [("001.png", png(Image.fromarray(base_rgb, "RGB")))])
    p_avif = ch_avif.plan(e, layout="pages")
    assert plan.edit_renders(p_avif.edits)
    assert p_avif.edits["blank"][0]["flat"] is False
    rec_avif = ch_avif.run(p_avif)
    assert rec_avif["outcome"] == "avif"
    assert np.array_equal(_arr(ch_avif.rendered_dir / "001.png"), expected)

    fake.SCORE[0] = lambda _ref, _dec: 50.0
    ch_ll = Chapter(tmp_path / "lossless", [("001.png", png(Image.fromarray(base_rgb, "RGB")))])
    p_ll = ch_ll.plan(e, layout="pages")
    rec_ll = ch_ll.run(p_ll)
    assert rec_ll["outcome"] == "lossless"
    assert np.array_equal(_arr(ch_ll.out / "001.png"), expected)


# ---------------------------------------------------------------- 9. guards (zero-surviving-row, cover, strip all)


@budget(load="fs")
def test_edit_guards_refuse_zero_surviving_rows_cover_and_empty_strip_or_split(tmp_path):
    cov = _stripe_img([(20, (10, 10, 10))], width=20)
    p1 = _stripe_img([(20, (20, 200, 20))], width=20)
    ch = Chapter(tmp_path, [("000_cover.png", png(cov)), ("001.png", png(p1))])

    # Cover-page refusal
    with pytest.raises(plan.EditError, match="cover-named"):
        ch.plan(_make_edit({"op": "remove_page", "page": 0, "cause": _unit_cause()}))

    # Zero surviving rows on pages via remove_rows
    with pytest.raises(plan.EditError, match="0 surviving rows"):
        ch.plan(_make_edit({"op": "remove_rows", "page": 1, "rows": [0, 20], "cause": _unit_cause()}))

    # Strip dropping every row -> NeedsHuman(DROPS_EVERY_PAGE)
    with pytest.raises(plan.NeedsHuman, match=plan.DROPS_EVERY_PAGE):
        ch.plan(_make_edit({"op": "remove_page", "page": 1, "cause": _unit_cause()}), layout="strip")

    # Divided pages dropping every page -> NeedsHuman(DROPS_EVERY_PAGE)
    with pytest.raises(plan.NeedsHuman, match=plan.DROPS_EVERY_PAGE):
        ch.plan(
            _make_edit(
                {"op": "remove_page", "page": 1, "cause": _unit_cause()},
                {"op": "divide", "pages": None, "cause": {"kind": "cleanup", "reason": "stitched"}},
            ),
            layout="pages",
            page_aspect=[1.0],
        )

    # Re-sliced pages dropping every slice -> NeedsHuman(DROPS_EVERY_PAGE)
    with pytest.raises(plan.NeedsHuman, match=plan.DROPS_EVERY_PAGE):
        ch.plan(
            _make_edit(
                {"op": "remove_page", "page": 1, "cause": _unit_cause()},
                {"op": "divide", "pages": 2, "cause": {"kind": "cleanup", "reason": "resliced"}},
            ),
            layout="pages",
        )
