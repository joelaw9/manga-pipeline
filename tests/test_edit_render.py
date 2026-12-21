"""Exact-pixel render and plan tests for every edit operation, old and new (Phase 4 PR 4.5a).

Uses lossless PNG sources with hand-made solid colour row bands so every surviving pixel, stack order, crop, merge,
stitched/resliced divide, blank, and Telea infill is verified exactly on both the rendered-AVIF input PNGs and the
rendered-lossless output PNGs (A7, Decision 4.4).
"""

import numpy as np
import pytest
from PIL import Image

from manga_pipeline import edit, images
from manga_pipeline.convert import image, notes, plan

from tests.convert_pages import NO_EDIT, Chapter, png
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


# ---------------------------------------------------------------- 1. pages remove_page & non-divided drop-all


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
    assert plan.reshaped(ch.measured, e, None) == 0


# ---------------------------------------------------------------- 2. pages remove_rows (top, bottom, mid, multi, adj)


@budget(load="pool")
def test_pages_remove_rows_top_bottom_mid_multi_and_adjacent_on_both_outcomes(tmp_path, monkeypatch):
    monkeypatch.setattr(image, "MAX_SIZE_RATIO", 100.0)
    # Page 0: top removal [0, 6)
    p0 = _stripe_img([(6, (255, 0, 0)), (14, (10, 100, 10))])
    # Page 1: bottom removal [12, 20)
    p1 = _stripe_img([(12, (20, 20, 200)), (8, (255, 0, 0))])
    # Page 2: mid-page removal [6, 14) -> Decision 4.4: stack remaining directly, 0 white rows added
    p2 = _stripe_img([(6, (30, 150, 30)), (8, (255, 0, 0)), (6, (150, 30, 150))])
    # Page 3: multiple removals [0, 4) and [10, 14) -> keeps [4, 10) and [14, 20)
    p3 = _stripe_img([(4, (255, 0, 0)), (6, (10, 200, 200)), (4, (255, 0, 0)), (6, (200, 200, 10))])
    # Page 4: adjacent removals [0, 4) and [4, 8) -> keeps [8, 20)
    p4 = _stripe_img([(4, (255, 0, 0)), (4, (200, 0, 0)), (12, (40, 80, 160))])
    members = [
        ("001.png", png(p0)),
        ("002.png", png(p1)),
        ("003.png", png(p2)),
        ("004.png", png(p3)),
        ("005.png", png(p4)),
    ]
    e = _make_edit(
        {"op": "remove_rows", "page": 0, "rows": [0, 6], "cause": _unit_cause(1)},
        {"op": "remove_rows", "page": 1, "rows": [12, 20], "cause": _unit_cause(2)},
        {"op": "remove_rows", "page": 2, "rows": [6, 14], "cause": _unit_cause(3)},
        {"op": "remove_rows", "page": 3, "rows": [0, 4], "cause": _unit_cause(4)},
        {"op": "remove_rows", "page": 3, "rows": [10, 14], "cause": _unit_cause(5)},
        {"op": "remove_rows", "page": 4, "rows": [0, 4], "cause": _unit_cause(6)},
        {"op": "remove_rows", "page": 4, "rows": [4, 8], "cause": _unit_cause(7)},
    )
    wants = [
        np.asarray(_stripe_img([(14, (10, 100, 10))])),
        np.asarray(_stripe_img([(12, (20, 20, 200))])),
        np.asarray(_stripe_img([(6, (30, 150, 30)), (6, (150, 30, 150))])),
        np.asarray(_stripe_img([(6, (10, 200, 200)), (6, (200, 200, 10))])),
        np.asarray(_stripe_img([(12, (40, 80, 160))])),
    ]

    ch_avif = Chapter(tmp_path / "avif", members)
    p_avif = ch_avif.plan(e, layout="pages")
    assert plan.edit_renders(p_avif.edits)
    rec_avif = ch_avif.run(p_avif)
    assert rec_avif["outcome"] == "avif"
    for i, want in enumerate(wants, 1):
        assert np.array_equal(_arr(ch_avif.rendered_dir / f"{i:03d}.png"), want)

    fake.SCORE[0] = lambda _ref, _dec: 50.0
    ch_ll = Chapter(tmp_path / "lossless", members)
    rec_ll = ch_ll.run(ch_ll.plan(e, layout="pages"))
    assert rec_ll["outcome"] == "lossless"
    for i, want in enumerate(wants, 1):
        assert np.array_equal(_arr(ch_ll.out / f"{i:03d}.png"), want)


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


# ---------------------------------------------------------------- 4. pages divide stitched (AVIF & lossless + mixed w)


@budget(load="pool")
def test_pages_divide_stitched_sums_heights_and_handles_both_outcomes(tmp_path, monkeypatch):
    monkeypatch.setattr(image, "MAX_SIZE_RATIO", 100.0)
    # Page 0 dropped; Page 1 is 2-page-tall stitched with mid-page junk removed (surviving 30+30 = 60 px -> 2 pages);
    # Page 2 is 30 px -> 1 page. Total kept = 90 px, aspect 1.5 at width 20 (<= stitched_ratio 1.8) -> page_h 30.
    p0 = _stripe_img([(30, (255, 0, 0))], width=20)
    p1 = _stripe_img([(30, (10, 100, 200)), (20, (255, 0, 0)), (30, (200, 100, 10))], width=20)
    p2 = _stripe_img([(30, (50, 180, 90))], width=20)
    members = [("001.png", png(p0)), ("002.png", png(p1)), ("003.png", png(p2))]
    e = _make_edit(
        {"op": "remove_page", "page": 0, "cause": _unit_cause(1)},
        {"op": "remove_rows", "page": 1, "rows": [30, 50], "cause": _unit_cause(2)},
        {"op": "divide", "pages": None, "cause": {"kind": "cleanup", "reason": "stitched"}},
    )
    wants = [
        np.asarray(_stripe_img([(30, (10, 100, 200))], width=20)),
        np.asarray(_stripe_img([(30, (200, 100, 10))], width=20)),
        np.asarray(_stripe_img([(30, (50, 180, 90))], width=20)),
    ]

    ch_avif = Chapter(tmp_path / "avif", members)
    p_avif = ch_avif.plan(e, layout="pages", page_aspect=[1.5])
    assert p_avif.edits["split"] is not None
    assert p_avif.edits["split"]["cuts"] == [0, 30, 60, 90]
    assert p_avif.edits["split"]["resliced"] is None
    rec_avif = ch_avif.run(p_avif)
    assert rec_avif["outcome"] == "avif"
    for i, want in enumerate(wants, 1):
        assert np.array_equal(_arr(ch_avif.rendered_dir / f"{i:03d}.png"), want)
    assert plan.reshaped(ch_avif.measured, e, [1.5]) == -1

    fake.SCORE[0] = lambda _ref, _dec: 50.0
    ch_ll = Chapter(tmp_path / "lossless", members)
    rec_ll = ch_ll.run(ch_ll.plan(e, layout="pages", page_aspect=[1.5]))
    assert rec_ll["outcome"] == "lossless"
    for i, want in enumerate(wants, 1):
        assert np.array_equal(_arr(ch_ll.out / f"{i:03d}.png"), want)


# ---------------------------------------------------------------- 5. pages divide re-sliced (+ remove_page + note)


@budget(load="fs")
def test_pages_divide_resliced_intersects_original_cuts_and_drops_empty_slice(tmp_path):
    # Unedited stack: 2 pages of 60 px each = 120 px, resliced into 3 equal slices: [0,40), [40,80), [80,120).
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
    # Verify convert note reports actual emitted slice count when < resliced N
    note_lines = notes.notes(
        p,
        {
            "route": "rendered-avif",
            "pages": 2,
            "formats": {"png": 2},
            "dropped": [],
            "bytes_in": 100,
            "outcome": "avif",
            "gate": "floor",
            "edits": "all",
            "avif_pages": [],
            "blanked": [],
            "cover": None,
            "quality": {"colour": 80, "gray": 80},
            "mean_score": 90.0,
            "min_score": 90.0,
            "gray": False,
            "bytes_out": 100,
            "output": [],
            "scores": {},
            "lossless": {},
        },
        sizes=notes.Sizes(download=100, staged=100),
        odd_chroma=(),
        calibrated=(),
    )
    assert "convert: split: re-sliced into 3 pages (2 kept)" in note_lines


@budget(load="fs")
def test_pages_divide_resliced_with_remove_page_keeps_remaining_slices(tmp_path):
    # 3 pages of 40 px = 120 px, resliced into 3 equal slices [0,40), [40,80), [80,120).
    # remove_page on page 0 drops slice 0 completely; remove_rows [0, 10) on page 1 trims slice 1 to 30 px.
    p0 = _stripe_img([(40, (255, 0, 0))], width=20)
    p1 = _stripe_img([(10, (255, 0, 0)), (30, (20, 120, 220))], width=20)
    p2 = _stripe_img([(40, (80, 200, 80))], width=20)
    ch = Chapter(tmp_path, [("001.png", png(p0)), ("002.png", png(p1)), ("003.png", png(p2))])
    e = _make_edit(
        {"op": "remove_page", "page": 0, "cause": _unit_cause(1)},
        {"op": "remove_rows", "page": 1, "rows": [0, 10], "cause": _unit_cause(2)},
        {"op": "divide", "pages": 3, "cause": {"kind": "cleanup", "reason": "resliced"}},
    )
    p = ch.plan(e, layout="pages")
    assert [d["page"] for d in p.edits["drop"]] == ["001.png"]
    assert p.edits["split"] is not None
    assert p.edits["split"]["cuts"] == [0, 30, 70]
    rendered = image.render(p, ch.x, ch.rendered_dir)
    assert np.array_equal(_arr(rendered[0]), np.asarray(_stripe_img([(30, (20, 120, 220))], width=20)))
    assert np.array_equal(_arr(rendered[1]), np.asarray(_stripe_img([(40, (80, 200, 80))], width=20)))
    assert plan.reshaped(ch.measured, e, None) == 0


# ---------------------------------------------------------------- 6. strip remove_page (middle) & whole-page rows


@budget(load="pool")
def test_strip_remove_page_middle_and_whole_page_rows_cut_and_record_drop(tmp_path, monkeypatch):
    monkeypatch.setattr(image, "MAX_SIZE_RATIO", 100.0)
    p0 = _stripe_img([(500, (20, 120, 220))], width=20)
    p1 = _stripe_img([(200, (255, 0, 0))], width=20)  # middle remove_page -> recorded in edits["drop"]
    p2 = _stripe_img([(100, (200, 0, 0))], width=20)  # full-page remove_rows (preserved on strip per edit.py:573)
    p3 = _stripe_img([(100, (255, 0, 0)), (500, (80, 200, 80))], width=20)
    members = [("001.png", png(p0)), ("002.png", png(p1)), ("003.png", png(p2)), ("004.png", png(p3))]
    e = _make_edit(
        {"op": "remove_page", "page": 1, "cause": _unit_cause(1)},
        {"op": "remove_rows", "page": 2, "rows": [0, 100], "cause": _unit_cause(2)},
        {"op": "remove_rows", "page": 3, "rows": [0, 100], "cause": _unit_cause(3)},
    )
    ch = Chapter(tmp_path, members)
    p = ch.plan(e, layout="strip")
    assert [d["page"] for d in p.edits["drop"]] == ["002.png"], "strip remove_page reaches edits['drop']"
    assert p.edits["strip"] is not None
    assert p.edits["strip"]["kept"] == [(0, 500), (900, 1400)]
    rec = ch.run(p)
    assert rec["dropped"] == ["002.png"]
    assert rec["pages"] == 3
    got = np.concatenate([_arr(ch.rendered_dir / f"{i:03d}.png") for i in range(1, len(p.render) + 1)], axis=0)
    want = np.asarray(_stripe_img([(500, (20, 120, 220)), (500, (80, 200, 80))], width=20))
    assert np.array_equal(got, want)


# ---------------------------------------------------------------- 7. mixed-width proportional scaling


@budget(load="fs")
def test_mixed_width_proportional_scaling_on_strip_and_resliced(tmp_path):
    # strip_layout picks width=40 (max of 40, 20): p0 stays 40x80 (40 cut, 40 kept); p1 (20x60) scales 2x to 40x120.
    p0 = _stripe_img([(40, (255, 0, 0)), (40, (10, 100, 200))], width=40)
    p1 = _stripe_img([(60, (20, 200, 80))], width=20)
    ch_s = Chapter(tmp_path / "strip", [("001.png", png(p0)), ("002.png", png(p1))])
    e_s = _make_edit({"op": "remove_rows", "page": 0, "rows": [0, 40], "cause": _unit_cause(1)})
    p_s = ch_s.plan(e_s, layout="strip")
    assert p_s.edits["strip"] is not None
    assert p_s.edits["strip"]["kept"] == [(40, 200)]
    got_s = np.concatenate([_arr(path) for path in image.render(p_s, ch_s.x, ch_s.rendered_dir)], axis=0)
    assert got_s.shape == (160, 40, 3)
    assert np.array_equal(got_s[:40], np.full((40, 40, 3), (10, 100, 200), dtype=np.uint8))
    assert np.array_equal(got_s[40:], np.full((120, 40, 3), (20, 200, 80), dtype=np.uint8))

    # Same mixed-width pages (stack=200), re-sliced into 2 slices [0, 100) and [100, 200) after removing [0, 40) on p0.
    ch_r = Chapter(tmp_path / "reslice", [("001.png", png(p0)), ("002.png", png(p1))])
    e_r = _make_edit(
        {"op": "remove_rows", "page": 0, "rows": [0, 40], "cause": _unit_cause(1)},
        {"op": "divide", "pages": 2, "cause": {"kind": "cleanup", "reason": "resliced"}},
    )
    p_r = ch_r.plan(e_r, layout="pages")
    assert p_r.edits["split"] is not None
    assert p_r.edits["split"]["cuts"] == [0, 60, 160]
    rendered_r = image.render(p_r, ch_r.x, ch_r.rendered_dir)
    assert np.array_equal(
        _arr(rendered_r[0]), np.asarray(_stripe_img([(40, (10, 100, 200)), (20, (20, 200, 80))], width=40))
    )
    assert np.array_equal(_arr(rendered_r[1]), np.asarray(_stripe_img([(100, (20, 200, 80))], width=40)))


# ---------------------------------------------------------------- 8. blank & infill (hand-made expected + combined)


@budget(load="pool")
def test_blank_box_and_masked_flat_match_hand_made_pixels_on_avif_and_lossless(tmp_path, monkeypatch):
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
    # Independent hand-made expected array (does not call images.paint_blank)
    expected = base_arr.copy()
    expected[4:10, 4:10] = (10, 20, 30)
    expected[14:20, 14:20][mask] = (40, 50, 60)

    ch_avif = Chapter(tmp_path / "avif", [("001.png", png(Image.fromarray(base_arr, "RGB")))])
    p_avif = ch_avif.plan(e, layout="pages")
    assert plan.edit_renders(p_avif.edits)
    rec_avif = ch_avif.run(p_avif)
    assert rec_avif["outcome"] == "avif"
    assert np.array_equal(_arr(ch_avif.rendered_dir / "001.png"), expected)

    fake.SCORE[0] = lambda _ref, _dec: 50.0
    ch_ll = Chapter(tmp_path / "lossless", [("001.png", png(Image.fromarray(base_arr, "RGB")))])
    rec_ll = ch_ll.run(ch_ll.plan(e, layout="pages"))
    assert rec_ll["outcome"] == "lossless"
    assert np.array_equal(_arr(ch_ll.out / "001.png"), expected)


@budget(load="pool")
def test_infill_applies_telea_and_preserves_outside_mask_on_avif_and_lossless(tmp_path, monkeypatch):
    monkeypatch.setattr(image, "MAX_SIZE_RATIO", 100.0)
    rng = np.random.default_rng(7)
    base_arr = np.repeat(np.linspace(40, 200, 24, dtype=np.uint8)[:, None], 24, axis=1)
    base_rgb = np.dstack([base_arr, base_arr, rng.integers(80, 160, (24, 24), dtype=np.uint8)])
    base_rgb[10:14, 10:14] = (255, 0, 255)  # watermark to inpaint
    mask = np.zeros((8, 8), dtype=bool)
    mask[2:6, 2:6] = True
    full_mask = np.zeros((24, 24), dtype=bool)
    full_mask[8:16, 8:16] = mask
    mask_txt = images.mask_text(mask)
    e = _make_edit({"op": "infill", "page": 0, "box": [8, 8, 16, 16], "mask": mask_txt, "cause": _unit_cause(1)})
    expected = images.paint_blank(base_rgb, [8, 8, 16, 16], [0, 0, 0], mask_txt, flat=False)
    assert not np.array_equal(expected[full_mask], base_rgb[full_mask]), "mask pixels changed"
    assert not np.array_equal(expected[full_mask], np.zeros((16, 3), dtype=np.uint8)), "not flat filled with 0"
    assert np.array_equal(expected[~full_mask], base_rgb[~full_mask]), "pixels outside mask strictly unchanged"

    ch_avif = Chapter(tmp_path / "avif", [("001.png", png(Image.fromarray(base_rgb, "RGB")))])
    p_avif = ch_avif.plan(e, layout="pages")
    assert plan.edit_renders(p_avif.edits)
    assert p_avif.edits["blank"][0]["flat"] is False
    rec_avif = ch_avif.run(p_avif)
    assert rec_avif["outcome"] == "avif"
    assert np.array_equal(_arr(ch_avif.rendered_dir / "001.png"), expected)

    fake.SCORE[0] = lambda _ref, _dec: 50.0
    ch_ll = Chapter(tmp_path / "lossless", [("001.png", png(Image.fromarray(base_rgb, "RGB")))])
    rec_ll = ch_ll.run(ch_ll.plan(e, layout="pages"))
    assert rec_ll["outcome"] == "lossless"
    assert np.array_equal(_arr(ch_ll.out / "001.png"), expected)


@budget(load="pool")
def test_blank_combined_with_remove_rows_paints_native_coords_before_crop(tmp_path, monkeypatch):
    monkeypatch.setattr(image, "MAX_SIZE_RATIO", 100.0)
    # Remove top 6 rows [0, 6); blank box [4, 10, 12, 16] in NATIVE coords -> lands at [4, 4, 12, 10] after crop.
    arr = np.full((20, 20, 3), 100, dtype=np.uint8)
    arr[:6, :] = (255, 0, 0)
    arr[10:16, 4:12] = (0, 255, 255)
    e = _make_edit(
        {"op": "remove_rows", "page": 0, "rows": [0, 6], "cause": _unit_cause(1)},
        {"op": "blank", "page": 0, "box": [4, 10, 12, 16], "fill": [15, 25, 35], "cause": _unit_cause(2)},
    )
    want = np.full((14, 20, 3), 100, dtype=np.uint8)
    want[4:10, 4:12] = (15, 25, 35)
    ch = Chapter(tmp_path, [("001.png", png(Image.fromarray(arr, "RGB")))])
    rec = ch.run(ch.plan(e, layout="pages"))
    assert rec["outcome"] == "avif"
    assert np.array_equal(_arr(ch.rendered_dir / "001.png"), want)


# ---------------------------------------------------------------- 9. legacy ops exact-pixel parity (PR 4.5a)


@budget(load="pool")
def test_legacy_ops_drop_bands_join_strip_and_blank_render_exact_pixels(tmp_path, monkeypatch):
    monkeypatch.setattr(image, "MAX_SIZE_RATIO", 100.0)
    # drop_pages + bands + join + blank (box + masked flat)
    p0 = _stripe_img([(10, (255, 0, 0)), (10, (10, 20, 30))], width=20)
    p1 = _stripe_img([(20, (255, 0, 0))], width=20)
    p2 = _stripe_img([(10, (50, 60, 70))], width=20)
    mask = np.zeros((4, 4), dtype=bool)
    mask[1:3, 1:3] = True
    mask_txt = images.mask_text(mask)
    ch_p = Chapter(tmp_path / "pages", [("001.png", png(p0)), ("002.png", png(p1)), ("003.png", png(p2))])
    leg_p: plan.ChapterEdit = {
        **NO_EDIT,
        "drop_pages": [1],
        "bands": [{"page": 0, "box": [0, 10, 20, 20]}],
        "join": [[0, 2]],
        "blank": [
            {"page": 0, "box": [2, 12, 6, 16], "fill": [1, 2, 3]},
            {"page": 2, "box": [4, 2, 8, 6], "fill": [4, 5, 6], "mask": mask_txt, "flat": True},
        ],
    }
    rec_p = ch_p.run(ch_p.plan(leg_p, layout="pages"))
    assert rec_p["outcome"] == "avif"
    want_p = np.asarray(_stripe_img([(10, (10, 20, 30)), (10, (50, 60, 70))], width=20)).copy()
    want_p[2:6, 2:6] = (1, 2, 3)
    want_p[12:16, 4:8][mask] = (4, 5, 6)
    assert np.array_equal(_arr(ch_p.rendered_dir / "001.png"), want_p)

    # legacy strip_removed
    s0 = _stripe_img([(100, (255, 0, 0)), (400, (30, 130, 230))], width=20)
    ch_s = Chapter(tmp_path / "strip", [("001.png", png(s0))])
    leg_s: plan.ChapterEdit = {**NO_EDIT, "strip_removed": [{"start": 0, "end": 100, "why": "match"}]}
    rec_s = ch_s.run(ch_s.plan(leg_s, layout="strip"))
    assert rec_s["outcome"] == "avif"
    assert np.array_equal(_arr(ch_s.rendered_dir / "001.png"), np.asarray(_stripe_img([(400, (30, 130, 230))])))

    # legacy split (stitched) & split_pages (re-sliced)
    sp0 = _stripe_img([(30, (10, 90, 180)), (30, (180, 90, 10))], width=20)
    ch_sp = Chapter(tmp_path / "split", [("001.png", png(sp0))])
    p_st = ch_sp.plan({**NO_EDIT, "split": True}, layout="pages", page_aspect=[1.5])
    rendered_st = image.render(p_st, ch_sp.x, ch_sp.rendered_dir)
    assert np.array_equal(_arr(rendered_st[0]), np.asarray(_stripe_img([(30, (10, 90, 180))])))
    assert np.array_equal(_arr(rendered_st[1]), np.asarray(_stripe_img([(30, (180, 90, 10))])))

    p_rs = ch_sp.plan({**NO_EDIT, "split": True, "split_pages": 3}, layout="pages")
    rendered_rs = image.render(p_rs, ch_sp.x, tmp_path / "reslice_out")
    assert [(_arr(path).shape[0]) for path in rendered_rs] == [20, 20, 20]


# ---------------------------------------------------------------- 10. guards


@budget(load="fs")
def test_edit_guards_refuse_zero_rows_cover_oob_strip_merge_divide_and_drop_all(tmp_path):
    cov = _stripe_img([(20, (10, 10, 10))], width=20)
    p1 = _stripe_img([(20, (20, 200, 20))], width=20)
    p2 = _stripe_img([(20, (200, 20, 20))], width=20)
    ch = Chapter(tmp_path, [("000_cover.png", png(cov)), ("001.png", png(p1)), ("002.png", png(p2))])

    with pytest.raises(plan.EditError, match="cover-named"):
        ch.plan(_make_edit({"op": "remove_page", "page": 0, "cause": _unit_cause()}))

    with pytest.raises(plan.EditError, match="0 surviving rows"):
        ch.plan(_make_edit({"op": "remove_rows", "page": 1, "rows": [0, 20], "cause": _unit_cause()}))

    with pytest.raises(plan.EditError, match="out of bounds"):
        ch.plan(_make_edit({"op": "remove_rows", "page": 1, "rows": [0, 21], "cause": _unit_cause()}))

    with pytest.raises(plan.EditError, match="out of bounds"):
        ch.plan(
            _make_edit({"op": "blank", "page": 1, "box": [0, 0, 25, 10], "fill": [0, 0, 0], "cause": _unit_cause()})
        )

    with pytest.raises(plan.EditError, match="not valid in strip"):
        ch.plan(
            _make_edit({"op": "merge", "page": 1, "sliver": 2, "cause": {"kind": "cleanup", "reason": "slice"}}),
            layout="strip",
        )

    with pytest.raises(plan.EditError, match="not valid in strip"):
        ch.plan(
            _make_edit({"op": "divide", "pages": None, "cause": {"kind": "cleanup", "reason": "stitched"}}),
            layout="strip",
        )

    drop_all: tuple[edit.EditOp, ...] = (
        {"op": "remove_page", "page": 1, "cause": _unit_cause(1)},
        {"op": "remove_page", "page": 2, "cause": _unit_cause(2)},
    )
    # Non-divided pages dropping all content pages (even with cover present) -> NeedsHuman(DROPS_EVERY_PAGE)
    with pytest.raises(plan.NeedsHuman, match=plan.DROPS_EVERY_PAGE):
        ch.plan(_make_edit(*drop_all), layout="pages")

    with pytest.raises(plan.NeedsHuman, match=plan.DROPS_EVERY_PAGE):
        ch.plan(_make_edit(*drop_all), layout="strip")

    with pytest.raises(plan.NeedsHuman, match=plan.DROPS_EVERY_PAGE):
        ch.plan(
            _make_edit(
                *drop_all,
                {"op": "divide", "pages": None, "cause": {"kind": "cleanup", "reason": "stitched"}},
            ),
            layout="pages",
            page_aspect=[1.0],
        )

    with pytest.raises(plan.NeedsHuman, match=plan.DROPS_EVERY_PAGE):
        ch.plan(
            _make_edit(
                *drop_all,
                {"op": "divide", "pages": 2, "cause": {"kind": "cleanup", "reason": "resliced"}},
            ),
            layout="pages",
        )
