"""Unit tests for deterministic OCR-anchored stamp inpainting (`manga_pipeline/junk/ocr_stamps.py`)."""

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
        ("asura", [((4, 100, 180, 134), "ASURACOMIC.NET")], True),
        ("asura", [((400, 100, 580, 134), "asurascans.com")], True),
        ("asura", [((300, 100, 460, 132), "ASURA.GG")], True),
        ("lua", [((400, 110, 580, 140), "LUACOMIC.NET"), ((420, 82, 510, 104), "READ AT")], True),
        (
            "violet",
            [((380, 120, 580, 152), "VIOLETSCANS.org"), ((370, 96, 590, 122), "READ THIS SERIES ONLY AT:")],
            True,
        ),
        ("madara", [((380, 120, 580, 152), "madarascans.com")], True),
        (
            "drake",
            [
                ((260, 100, 520, 132), "DRAKESCANS.COM"),
                ((300, 68, 410, 94), "READ AT"),
                ((290, 138, 480, 162), "TO SUPPORT US!"),
            ],
            False,
        ),
        ("harimanga", [((300, 100, 520, 132), "harimanga.com"), ((320, 72, 410, 94), "READ AT")], False),
        ("likemanga", [((300, 100, 520, 132), "likemanga.io")], True),
    ],
    ids=[
        "asura-flush-left",
        "asura-right",
        "asura-gg",
        "lua-companion",
        "violet-2px-overlap",
        "madara",
        "drake-lines",
        "harimanga-lines",
        "likemanga-lines",
    ],
)
def test_all_7_profiles_match_and_build_expected_mask(
    tmp_path: Path, profile: str, boxes: list[ocr.TextBox], *, mask_is_full: bool
):
    """All 7 stamp profiles match anchored lines, join companions, and produce filled-pill or sparse masks."""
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


@budget(load="fs")
@pytest.mark.parametrize(
    ("anchor_box", "expect_right_larger"),
    [
        ((4, 100, 180, 134), True),
        ((400, 100, 580, 134), False),
    ],
    ids=["flush-left-icon-right", "non-flush-icon-left"],
)
def test_asura_icon_side_padding_uses_flush_left_rule(
    tmp_path: Path, anchor_box: images.Box, *, expect_right_larger: bool
):
    """Flush-left Asura pills pad further right (icon on right); others pad further left (icon on left)."""
    seg = _make_seg(tmp_path, [("001.png", (800, 1200))])
    res = ocr_stamps.find_stamps(seg.cv, seg.units[0], [(anchor_box, "ASURASCANS.COM")], _ctx())
    assert len(res.matches) == 1
    m = res.matches[0]
    ax0, _, ax1, _ = anchor_box
    assert ((m.box[2] - ax1) > (ax0 - m.box[0])) is expect_right_larger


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

    # Gap = 200 - 155 = 45 = 1.5 * bh -> stays separate (not joined into stamp box).
    apart = ocr_stamps.find_stamps(seg.cv, seg.units[0], [anchor, ((320, 135, 430, 155), "READ AT")], _ctx())
    assert apart.refused is None
    assert len(apart.matches) == 1
    assert apart.matches[0].box[1] > 170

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

    huge = ocr_stamps.find_stamps(seg.cv, unit, [((50, 100, 750, 350), "madarascans.com")], _ctx())
    assert huge.matches == ()
    assert huge.refused is not None
    assert "cap" in huge.refused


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
