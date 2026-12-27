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
        native_cache={},
        taken_ranges=taken_ranges,
        existing_overlays=existing_overlays,
    )


@budget(load="fs")
@pytest.mark.parametrize(
    ("profile", "boxes", "want_mode"),
    [
        ("asura", [((4, 100, 180, 134), "ASURACOMIC.NET")], "pill"),
        ("asura", [((400, 100, 580, 134), "asurascans.com")], "pill"),
        ("asura", [((300, 100, 460, 132), "ASURA.GG")], "pill"),
        ("lua", [((400, 110, 580, 140), "LUACOMIC.NET"), ((420, 82, 510, 104), "READ AT")], "pill"),
        (
            "violet",
            [((380, 120, 580, 152), "VIOLETSCANS.org"), ((370, 96, 590, 122), "READ THIS SERIES ONLY AT:")],
            "pill",
        ),
        ("madara", [((380, 120, 580, 152), "madarascans.com")], "pill"),
        (
            "drake",
            [
                ((260, 100, 520, 132), "DRAKESCANS.COM"),
                ((300, 68, 410, 94), "READ AT"),
                ((290, 138, 480, 162), "TO SUPPORT US!"),
            ],
            "lines",
        ),
        ("harimanga", [((300, 100, 520, 132), "harimanga.com"), ((320, 72, 410, 94), "READ AT")], "lines"),
        ("likemanga", [((300, 100, 520, 132), "likemanga.io")], "lines"),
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
def test_all_7_profiles_match_and_respect_icon_side_and_mask_mode(
    tmp_path: Path, profile: str, boxes: list[ocr.TextBox], want_mode: str
):
    """All 7 stamp profiles match anchored lines, join companions (including 2px overlap), and build proper masks."""
    seg = _make_seg(tmp_path, [("001.png", (800, 1200))])
    unit = seg.units[0]
    res = ocr_stamps.find_stamps(seg.cv, unit, boxes, _ctx())
    assert res.refused is None
    assert len(res.matches) == 1
    m = res.matches[0]
    assert m.profile == profile
    assert m.page == 0
    mask = images.mask_of(m.mask, m.box)
    if want_mode == "pill":
        assert bool(mask.all()), "pill mode fills the full padded rectangle"
    else:
        assert bool(mask.any())
        if len(boxes) > 1:
            assert not bool(mask.all()), "multi-line sparse mode keeps gaps between dilated OCR lines"
    if profile == "asura" and boxes[0][0][0] < (boxes[0][0][3] - boxes[0][0][1]):
        # Flush-left icon sits on the RIGHT (pad_r=2.0*bh > pad_l=0.5*bh).
        ax0, _, ax1, _ = boxes[0][0]
        assert (m.box[2] - ax1) > (ax0 - m.box[0])
    elif profile == "asura":
        # Non-flush-left icon sits on the LEFT (pad_l=1.6*bh > pad_r=0.5*bh).
        ax0, _, ax1, _ = boxes[0][0]
        assert (ax0 - m.box[0]) > (m.box[2] - ax1)


@budget(load="fs")
def test_cover_prefixed_chapter_uses_archive_page_index(tmp_path: Path):
    """Archive page index (1) differs from cv.pages position (0) when 000_cover.jpg leads the chapter."""
    seg = _make_seg(tmp_path, [("000_cover.jpg", (800, 1200)), ("001.png", (800, 1200))], layout="pages")
    assert seg.cv.pages[0]["page"] == 1
    unit = next(u for u in seg.units if u["page_index"] == 1)
    res = ocr_stamps.find_stamps(seg.cv, unit, [((400, 200, 580, 232), "asurascans.com")], _ctx())
    assert res.refused is None
    assert len(res.matches) == 1
    assert res.matches[0].page == 1


@budget(load="fs")
def test_refuses_story_overlap_residual_weak_keyword_and_full_promo_sentence(tmp_path: Path):
    """Refuses 4px story-OCR overlap, weak residual keywords on tall panels (height=0), and full promo sentences."""
    seg = _make_seg(tmp_path, [("001.png", (800, 2400))])
    unit = seg.units[0]
    anchor: ocr.TextBox = ((400, 200, 580, 232), "asurascans.com")

    # Story bubble within 4 px of padded pill box.
    touch = ocr_stamps.find_stamps(seg.cv, unit, [anchor, ((598, 200, 720, 230), "hey there!")], _ctx())
    assert touch.matches == ()
    assert touch.refused is not None
    assert "overlaps" in touch.refused

    # Residual weak keyword on tall 2400 px panel (caught because height=0 is passed to ocr.text_hits).
    for weak in ("flamescans.org", "manhwaclan.com"):
        resid = ocr_stamps.find_stamps(seg.cv, unit, [anchor, ((40, 2000, 220, 2030), weak)], _ctx())
        assert resid.matches == ()
        assert resid.refused is not None
        assert "residual" in resid.refused

    # Full promo sentence must NOT match anchor or companion.
    promo = ocr_stamps.find_stamps(
        seg.cv, unit, [((100, 200, 700, 240), "READ AT LUACOMIC.NET TO SUPPORT US!")], _ctx()
    )
    assert promo.matches == ()


@budget(load="fs")
def test_refuses_cross_page_split_sliver_padded_seam_and_oversized_stamp(tmp_path: Path):
    """Refuses 85%/15% split anchors (min_share=0.0), padded pill crossing a seam, and oversized stamp area."""
    seg = _make_seg(tmp_path, [("001.png", (800, 500)), ("002.png", (800, 500))])
    unit = seg.units[0]
    unit["rows"] = (0, 1000)

    # 85% on page 0 (466..500), 15% on page 1 (500..506): min_share=0.0 catches the sliver.
    split = ocr_stamps.find_stamps(seg.cv, unit, [((300, 466, 520, 506), "asurascans.com")], _ctx())
    assert split.matches == ()
    assert split.refused is not None
    assert "multiple pages" in split.refused

    # Box wholly inside page 0 (465..495) whose 0.45*bh pad crosses y=500 onto page 1.
    seam = ocr_stamps.find_stamps(seg.cv, unit, [((300, 465, 520, 495), "madarascans.com")], _ctx())
    assert seam.matches == ()
    assert seam.refused is not None
    assert "page boundary" in seam.refused

    # Oversized anchor exceeding profile width/height/area caps.
    huge = ocr_stamps.find_stamps(seg.cv, unit, [((50, 100, 750, 350), "madarascans.com")], _ctx())
    assert huge.matches == ()
    assert huge.refused is not None
    assert "cap" in huge.refused


@budget(load="fs")
def test_dedups_tile_overlap_and_skips_taken_or_existing_overlays(tmp_path: Path):
    """Tile-overlap duplicates collapse cleanly; boxes inside taken_ranges or existing overlays are ignored."""
    seg = _make_seg(tmp_path, [("001.png", (800, 1200))])
    unit = seg.units[0]
    dups: list[ocr.TextBox] = [
        ((400, 200, 580, 232), "asurascans.com"),
        ((402, 201, 582, 233), "ASURASCANS.COM"),
    ]
    res = ocr_stamps.find_stamps(seg.cv, unit, dups, _ctx())
    assert res.refused is None
    assert len(res.matches) == 1

    taken = ocr_stamps.find_stamps(seg.cv, unit, dups[:1], _ctx(taken_ranges=((190, 240),)))
    assert taken.matches == ()
    assert taken.refused is None

    covered = ocr_stamps.find_stamps(seg.cv, unit, dups[:1], _ctx(existing_overlays={0: [(390, 190, 590, 240)]}))
    assert covered.matches == ()
    assert covered.refused is None
