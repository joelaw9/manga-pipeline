"""Unit tests for `manga_pipeline.junk.segment`."""

import numpy as np
import pytest
from PIL import Image

from manga_pipeline import images
from manga_pipeline.junk import canvas, segment

from tests.timing import budget


def _textured(rng: np.random.Generator, h: int, w: int, seed_offset: int = 0) -> np.ndarray:
    base = np.zeros((h, w, 3), dtype=np.uint8)
    for y in range(0, h, 8):
        for x in range(0, w, 8):
            val = int(rng.integers(20, 235))
            base[y : y + 8, x : x + 8] = (val, (val + seed_offset) % 256, (255 - val))
    return base


def _smooth_art(rng: np.random.Generator, h: int, w: int, base: int = 180) -> np.ndarray:
    """Textured pixels without periodic 8x8 horizontal tile edges."""
    return np.clip(base + rng.integers(-12, 13, size=(h, w, 3), dtype=np.int16), 0, 255).astype(np.uint8)


def _save(path, arr: np.ndarray) -> tuple[int, int]:
    Image.fromarray(arr).save(path, "PNG")
    return arr.shape[1], arr.shape[0]


@budget(load="fs")
def test_segment_chapter_single_page_deduplicates_leaf_and_drops_exact_fill_block(tmp_path):
    rng = np.random.default_rng(1)
    p = tmp_path / "001.png"
    size = _save(p, _textured(rng, 200, 200, seed_offset=30))

    res = segment.segment_chapter([p], [p.name], [size], layout="pages", aspects=[1.0])
    leaves = [u for u in res.units if u["kind"] == "leaf"]
    blocks = [u for u in res.units if u["kind"] == "block"]
    assert len(leaves) == 1, "1-page canvas must emit exactly 1 deduplicated leaf"
    assert blocks == [], "exact-fill block must be dropped in favor of the leaf"
    assert leaves[0]["page_index"] == 0
    assert leaves[0]["zone"] == "first"

    res_strip = segment.segment_chapter([p], [p.name], [size], layout="strip")
    assert [u for u in res_strip.units if u["kind"] == "leaf"] == [], "strip layout emits no leaf units"
    strip_blocks = [u for u in res_strip.units if u["kind"] == "block"]
    assert len(strip_blocks) == 1, "strip layout emits standalone block instead of leaf"
    assert strip_blocks[0]["parent"] is None


@budget(load="fs")
def test_segment_chapter_margined_blocks_become_leaf_members_and_noise_is_dropped(tmp_path):
    rng = np.random.default_rng(2)
    # Page 0: white margins + 2 textured blocks separated by a void (>= 10 px at width 200).
    p0 = tmp_path / "001.png"
    a0 = np.full((200, 200, 3), 255, dtype=np.uint8)
    a0[10:60] = _textured(rng, 50, 200, 10)
    a0[80:160] = _textured(rng, 80, 200, 90)
    s0 = _save(p0, a0)

    # Page 1: uniform solid page (noise -> dropped, no leaf and no block).
    p1 = tmp_path / "002.png"
    s1 = _save(p1, np.full((200, 200, 3), 255, dtype=np.uint8))

    res = segment.segment_chapter([p0, p1], [p0.name, p1.name], [s0, s1], layout="pages", aspects=[1.0])
    leaves = [u for u in res.units if u["kind"] == "leaf"]
    blocks = [u for u in res.units if u["kind"] == "block"]
    assert len(leaves) == 1
    assert leaves[0]["page_index"] == 0
    assert len(blocks) == 2
    assert {b["parent"] for b in blocks} == {leaves[0]["id"]}
    assert sorted(leaves[0]["members"]) == sorted(b["id"] for b in blocks)
    assert all(b["zone"] == "first" for b in blocks)


@budget(load="fs")
def test_segment_chapter_tags_page_end_blocks_in_canvas_rows(tmp_path):
    rng = np.random.default_rng(3)
    # Tall non-stitched page (200x340, shape=1.0 -> page_th=200, excess=140, reach=140 + round(200*0.12)=164)
    # Top block [0, 60) -> page_end="top"
    # Middle block [100, 220) -> neither top nor bottom-most
    # Bottom block [280, 340) -> page_end="bottom"
    p = tmp_path / "001.png"
    arr = np.full((340, 200, 3), 255, dtype=np.uint8)
    arr[0:60] = _smooth_art(rng, 60, 200, 60)
    arr[100:220] = _smooth_art(rng, 120, 200, 120)
    arr[280:340] = _smooth_art(rng, 60, 200, 180)
    size = _save(p, arr)

    res = segment.segment_chapter([p], [p.name], [size], layout="pages", aspects=[1.0])
    assert res.cv.split is None
    blocks = sorted((u for u in res.units if u["kind"] == "block"), key=lambda u: u["rows"])
    assert [b["page_end"] for b in blocks] == ["top", None, "bottom"]


@budget(load="fs")
def test_segment_chapter_respects_short_blocks_and_resegment_range_assigns_new_ids(tmp_path):
    rng = np.random.default_rng(4)
    # 200 px wide -> void_min = 10 px.
    # Include a 6 px block with 2-row texture (aspect 0.030, above MIN_SIGNABLE_ASPECT).
    p = tmp_path / "001.png"
    arr = np.full((220, 200, 3), 255, dtype=np.uint8)
    arr[0:80] = _textured(rng, 80, 200, 15)
    short = np.zeros((6, 200, 3), dtype=np.uint8)
    for y in range(0, 6, 2):
        for x in range(0, 200, 8):
            val = int(rng.integers(20, 235))
            short[y : y + 2, x : x + 8] = (val, (val + 80) % 256, 255 - val)
    arr[100:106] = short
    arr[130:220] = _textured(rng, 90, 200, 150)
    size = _save(p, arr)

    res = segment.segment_chapter([p], [p.name], [size], layout="pages", aspects=[1.1])
    blocks = sorted((u for u in res.units if u["kind"] == "block"), key=lambda u: u["rows"])
    assert len(blocks) == 3
    assert blocks[1]["rows"] == (100, 106), "short signable block must not be dropped"
    assert not images.unsignable(images.sig_from_str(blocks[1]["signature"]))

    # Re-segment [0, 80) after taking [0, 30) -> returns remaining [30, 80) block with next_id >= 100.
    new_units = segment.resegment_range(res, (0, 80), next_id=100, taken=[(0, 30)])
    assert len(new_units) == 1
    assert new_units[0]["id"] == 100
    assert new_units[0]["rows"] == (30, 80)
    assert new_units[0]["parent"] == 0, "re-segmented block inside leaf 0 links to leaf parent"


@budget(load="fs")
def test_segment_and_resegment_drop_thin_slivers(tmp_path):
    rng = np.random.default_rng(404)
    # 200 px wide -> void_min = 10 px, 2 px block has aspect 0.010 (dropped), 3 px has aspect 0.015 (kept).
    p = tmp_path / "001.png"
    arr = np.full((220, 200, 3), 255, dtype=np.uint8)
    arr[0:60] = _textured(rng, 60, 200, 10)
    sliver = np.zeros((2, 200, 3), dtype=np.uint8)
    for x in range(0, 200, 8):
        val = int(rng.integers(20, 235))
        sliver[0, x : x + 8] = (val, (val + 90) % 256, 255 - val)
        sliver[1, x : x + 8] = (255 - val, val, (val + 40) % 256)
    arr[80:82] = sliver
    thin_ok = np.zeros((3, 200, 3), dtype=np.uint8)
    for x in range(0, 200, 8):
        val = int(rng.integers(20, 235))
        thin_ok[0:2, x : x + 8] = (val, (val + 80) % 256, 255 - val)
        thin_ok[2, x : x + 8] = (255 - val, val, (val + 40) % 256)
    arr[110:113] = thin_ok
    arr[140:220] = _textured(rng, 80, 200, 120)
    size = _save(p, arr)

    res = segment.segment_chapter([p], [p.name], [size], layout="pages", aspects=[1.1])
    blocks = sorted((u for u in res.units if u["kind"] == "block"), key=lambda u: u["rows"])
    assert [b["rows"] for b in blocks] == [(0, 60), (110, 113), (140, 220)], (
        "2 px sliver (aspect 0.010) is dropped while 3 px block (aspect 0.015) is kept"
    )
    assert not images.unsignable(images.sig_from_str(blocks[1]["signature"]))

    # Re-segmenting [0, 60) after taking [0, 58) leaves a 2 px remainder (aspect 0.010), which is dropped.
    rem = segment.resegment_range(res, (0, 60), next_id=100, taken=[(0, 58)])
    assert rem == [], "resegment_range must drop a 2 px sliver remainder (aspect 0.010)"


@budget(load="fs")
def test_segment_chapter_uses_single_decode_per_page(tmp_path, monkeypatch):
    rng = np.random.default_rng(5)
    # Page 0: white top margin + textured block spanning into page 1 across a lone junction
    # (cut at offset 92, midway inside an 8x8 tile row [88, 96) so the nearest tile boundary is 4 px > 3 away).
    # Page 1: matching continuation at top + void + trailing block.
    # Page 2: width change -> agreed junction + non-exact-fill margined trailing block.
    block_mid = _textured(rng, 104, 200, 5)
    p0_arr = np.full((100, 200, 3), 255, dtype=np.uint8)
    p0_arr[8:100] = block_mid[:92]
    p1_arr = np.full((120, 200, 3), 255, dtype=np.uint8)
    p1_arr[0:12] = block_mid[92:104]
    p1_arr[40:90] = _textured(rng, 50, 200, 77)
    p2_arr = np.full((100, 160, 3), 255, dtype=np.uint8)
    p2_arr[10:80] = _textured(rng, 70, 160, 55)

    p0 = tmp_path / "001.png"
    p1 = tmp_path / "002.png"
    p2 = tmp_path / "003.png"
    s0 = _save(p0, p0_arr)
    s1 = _save(p1, p1_arr)
    s2 = _save(p2, p2_arr)

    calls: list[str] = []
    real_open = segment.strip.open_page

    def counting_open(path, mode="RGB"):
        calls.append(str(path))
        return real_open(path, mode)

    monkeypatch.setattr(segment.strip, "open_page", counting_open)
    res = segment.segment_chapter([p0, p1, p2], [p0.name, p1.name, p2.name], [s0, s1, s2], layout="strip")
    assert len(calls) == 3, f"expected 1 decode per page, got {len(calls)}"
    blocks = sorted((u for u in res.units if u["kind"] == "block"), key=lambda u: u["rows"])
    assert len(blocks) == 3
    assert blocks[0]["rows"] == (8, 112), "block must span the lone junction at row 100"
    assert blocks[2]["rows"][0] >= 220, "trailing page block must be signed before EOF flush"
    assert any(j["width_change"] for j in res.canvas_seams.junctions)


@budget(load="fs")
def test_segment_chapter_internal_and_cross_page_voids_match_render_rows(tmp_path):
    rng = np.random.default_rng(11)
    # 200 px wide -> void_min = 10 px.
    # Page 0: two blocks separated by an internal 14 px void, plus 6 px trailing blank.
    p0_arr = np.full((120, 200, 3), 255, dtype=np.uint8)
    p0_arr[0:40] = _textured(rng, 40, 200, 12)
    p0_arr[54:114] = _textured(rng, 60, 200, 44)
    # Page 1: 6 px leading blank (completes 12 px cross-page void), then two blocks with internal void.
    p1_arr = np.full((120, 200, 3), 255, dtype=np.uint8)
    p1_arr[6:46] = _textured(rng, 40, 200, 88)
    p1_arr[66:116] = _textured(rng, 50, 200, 120)

    p0 = tmp_path / "001.png"
    p1 = tmp_path / "002.png"
    s0 = _save(p0, p0_arr)
    s1 = _save(p1, p1_arr)

    res = segment.segment_chapter([p0, p1], [p0.name, p1.name], [s0, s1], layout="strip")
    blocks = sorted((u for u in res.units if u["kind"] == "block"), key=lambda u: u["rows"])
    assert [b["rows"] for b in blocks] == [(0, 40), (54, 114), (126, 166), (186, 236)]
    for b in blocks:
        r0, r1 = b["rows"]
        expected = images.sig_to_str(images.signature(canvas.render_rows(res.cv, r0, r1)))
        assert b["signature"] == expected


@budget(load="fs")
def test_segment_chapter_stitched_pages_have_no_leaves_or_page_ends(tmp_path):
    rng = np.random.default_rng(12)
    # Stitched tall pages (height > 2x width -> cv.split is not None under layout="pages").
    p0 = tmp_path / "001.png"
    p1 = tmp_path / "002.png"
    a0 = np.full((600, 200, 3), 255, dtype=np.uint8)
    a0[10:200] = _textured(rng, 190, 200, 10)
    a0[240:580] = _textured(rng, 340, 200, 40)
    a1 = _textured(rng, 600, 200, 90)
    s0 = _save(p0, a0)
    s1 = _save(p1, a1)

    res = segment.segment_chapter([p0, p1], [p0.name, p1.name], [s0, s1], layout="pages", aspects=[1.0])
    assert res.cv.split is not None
    assert [u for u in res.units if u["kind"] == "leaf"] == []
    assert all(u["page_end"] is None for u in res.units)


@budget(load="fs")
def test_segment_unit_interior_seams_sorted_by_strength(tmp_path):
    rng = np.random.default_rng(13)
    # 200 px wide -> void_min = 10 px, gutter is 3..9 px.
    # Build 2 pages joining smoothly across row 100 (lone junction) with a 5 px gutter inside page 0.
    tex = _textured(rng, 160, 200, 25)
    p0_arr = np.full((100, 200, 3), 255, dtype=np.uint8)
    p0_arr[0:40] = tex[0:40]
    p0_arr[45:100] = tex[45:100]  # 5 px gutter at [40, 45)
    p1_arr = tex[100:160].copy()  # continuous texture across row 100 -> lone junction

    p0 = tmp_path / "001.png"
    p1 = tmp_path / "002.png"
    s0 = _save(p0, p0_arr)
    s1 = _save(p1, p1_arr)

    res = segment.segment_chapter([p0, p1], [p0.name, p1.name], [s0, s1], layout="strip")
    blocks = [u for u in res.units if u["kind"] == "block"]
    assert len(blocks) == 1
    interior = blocks[0]["seams"]
    kinds = {k for s in interior for k in s["kinds"]}
    assert "gutter" in kinds
    assert "lone_junction" in kinds
    assert interior[0]["kinds"] == ("gutter",)
    assert interior[-1]["kinds"] == ("lone_junction",)


@budget(load="fs")
def test_segment_chapter_single_decode_on_blank_and_break_agreed_junctions(tmp_path, monkeypatch):
    rng = np.random.default_rng(21)
    # Uniform width 200 (void_min = 10 px):
    # p0 -> p1: 4 px blank gap (< void_min, gutter + has_blank agreed junction, no void!)
    # p1 -> p2: sharp dark-to-bright break (has_break agreed junction, has_blank=False)
    p0_arr = np.full((100, 200, 3), 255, dtype=np.uint8)
    p0_arr[0:98] = _textured(rng, 98, 200, 10)
    p1_arr = np.full((100, 200, 3), 255, dtype=np.uint8)
    p1_arr[2:100] = np.clip(30 + rng.integers(-10, 11, size=(98, 200, 3), dtype=np.int16), 0, 255).astype(np.uint8)
    p2_arr = np.clip(220 + rng.integers(-10, 11, size=(100, 200, 3), dtype=np.int16), 0, 255).astype(np.uint8)
    p2_arr[92:100] = 255

    p0, p1, p2 = tmp_path / "001.png", tmp_path / "002.png", tmp_path / "003.png"
    s0, s1, s2 = _save(p0, p0_arr), _save(p1, p1_arr), _save(p2, p2_arr)

    calls: list[str] = []
    real_open = segment.strip.open_page

    def counting_open(path, mode="RGB"):
        calls.append(str(path))
        return real_open(path, mode)

    monkeypatch.setattr(segment.strip, "open_page", counting_open)
    res = segment.segment_chapter(
        [p0, p1, p2], [p0.name, p1.name, p2.name], [s0, s1, s2], layout="pages", aspects=[0.5]
    )
    assert len(calls) == 3, f"expected 1 decode per page across blank/break agreed junctions, got {len(calls)}"
    by_row = {j["row"]: j for j in res.canvas_seams.junctions}
    assert by_row[100]["has_blank"] is True, "4 px gap at row 100 agrees by blank"
    assert by_row[200]["has_blank"] is False, "bleed-to-edge join at row 200 has no blank"
    assert by_row[200]["has_break"] is True, "dark-to-bright join at row 200 agrees by break"
    blocks = sorted((u for u in res.units if u["kind"] == "block"), key=lambda u: u["rows"])
    assert [b["rows"] for b in blocks] == [(0, 98), (102, 200), (200, 292)], (
        "blocks must split at both agreed junctions"
    )


@budget(load="fs")
def test_resegment_range_page_end_uses_full_page_and_validates_inputs(tmp_path):
    rng = np.random.default_rng(22)
    # Tall non-stitched page (200x340, shape=1.0 -> page_th=200, reach=164)
    p = tmp_path / "001.png"
    arr = np.full((340, 200, 3), 255, dtype=np.uint8)
    arr[0:60] = _smooth_art(rng, 60, 200, 60)
    arr[100:260] = _smooth_art(rng, 160, 200, 130)
    arr[280:340] = _smooth_art(rng, 60, 200, 190)
    size = _save(p, arr)

    res = segment.segment_chapter([p], [p.name], [size], layout="pages", aspects=[1.0])
    leaf_before = [u["members"][:] for u in res.units if u["kind"] == "leaf"]
    # Re-segment middle block after removing [100, 180): [180, 260) still has [280, 340) below it!
    sub = segment.resegment_range(res, (100, 260), next_id=10, taken=[(100, 180)])
    assert len(sub) == 1, "remaining middle half must produce 1 block"
    assert sub[0]["rows"] == (180, 260), "trimmed remainder rows"
    assert sub[0]["page_end"] is None, "interior block must not be tagged page_end when bottom block remains"
    leaf_after = [u["members"][:] for u in res.units if u["kind"] == "leaf"]
    assert leaf_after == leaf_before, "resegment_range must not mutate result.units"

    with pytest.raises(ValueError, match="next_id"):
        segment.resegment_range(res, (100, 260), next_id=1, taken=[(100, 180)])
    with pytest.raises(ValueError, match="taken range"):
        segment.segment_range(res.cv, res.canvas_seams, (0, 100), taken=[(50, 50)])
    with pytest.raises(ValueError, match="taken range"):
        segment.segment_range(res.cv, res.canvas_seams, (0, 100), taken=[(-1, 10)])
    with pytest.raises(ValueError, match="out of bounds"):
        segment.segment_range(res.cv, res.canvas_seams, (0, 999))
    with pytest.raises(ValueError, match="extra split"):
        segment.segment_range(res.cv, res.canvas_seams, (0, 100), extra_splits=[999])
    with pytest.raises(ValueError, match="extra split"):
        segment.segment_range(res.cv, res.canvas_seams, (0, 100), extra_splits=[-1])

    # Overlapping taken ranges merge cleanly.
    merged = segment.segment_range(res.cv, res.canvas_seams, (0, 60), taken=[(10, 30), (20, 40)])
    assert merged == [(0, 10), (40, 60)], "overlapping taken ranges must merge before splitting"

    # Exact-fill leaf dedup inside resegment_range.
    p_full = tmp_path / "full.png"
    s_full = _save(p_full, _textured(rng, 200, 200, 33))
    res_full = segment.segment_chapter([p_full], [p_full.name], [s_full], layout="pages", aspects=[1.0])
    assert segment.resegment_range(res_full, (0, 200), next_id=10) == [], "exact-fill block must stay deduplicated"


@budget(load="fs")
def test_segment_chapter_all_blank_page_void_and_empty_chapter(tmp_path):
    rng = np.random.default_rng(23)
    p0, p1, p2 = tmp_path / "001.png", tmp_path / "002.png", tmp_path / "003.png"
    s0 = _save(p0, _textured(rng, 60, 200, 10))
    s1 = _save(p1, np.full((20, 200, 3), 255, dtype=np.uint8))  # all-blank page >= void_min (10)
    s2 = _save(p2, _textured(rng, 60, 200, 90))
    res = segment.segment_chapter(
        [p0, p1, p2], [p0.name, p1.name, p2.name], [s0, s1, s2], layout="pages", aspects=[0.3]
    )
    leaves = [u for u in res.units if u["kind"] == "leaf"]
    assert [u["page_index"] for u in leaves] == [0, 2], "all-blank noise page must not emit a leaf"
    assert [u for u in res.units if u["kind"] == "block"] == [], "exact-fill end-zone pages deduplicate to leaves"

    empty = segment.segment_chapter([p0], ["cover.png"], [s0], layout="strip")
    assert empty.units == (), "cover-only chapter must emit no units"


@budget(load="fs")
def test_segment_chapter_page_end_boundaries(tmp_path):
    rng = np.random.default_rng(24)
    # Within 1% band_tolerance (200x202 at shape=1.0 -> 202 <= 200 * 1.01) -> no page_end tag.
    p_tol = tmp_path / "tol.png"
    a_tol = np.full((202, 200, 3), 255, dtype=np.uint8)
    a_tol[0:50] = _textured(rng, 50, 200, 11)
    a_tol[80:202] = _textured(rng, 122, 200, 44)
    s_tol = _save(p_tol, a_tol)
    res_tol = segment.segment_chapter([p_tol], [p_tol.name], [s_tol], layout="pages", aspects=[1.0])
    assert all(u["page_end"] is None for u in res_tol.units), "page within 1% band_tolerance must get no page_end"

    # Past reach (200x340, page_th=200, reach=164): top block [0, 170) exceeds reach -> None.
    p_far = tmp_path / "far.png"
    a_far = np.full((340, 200, 3), 255, dtype=np.uint8)
    a_far[0:170] = _smooth_art(rng, 170, 200, 70)
    a_far[200:340] = _smooth_art(rng, 140, 200, 160)
    s_far = _save(p_far, a_far)
    res_far = segment.segment_chapter([p_far], [p_far.name], [s_far], layout="pages", aspects=[1.0])
    blocks = sorted((u for u in res_far.units if u["kind"] == "block"), key=lambda u: u["rows"])
    assert [b["page_end"] for b in blocks] == [None, "bottom"], "block exceeding reach must not be tagged page_end"

    # Single block within both top and bottom reach on page 1 (200x360 alongside a 200x200 page so split is None):
    # page 1 starts at row 200 (page_th=200, excess=160, reach=184, p_end-reach=376);
    # block [378, 382) is 178 px from page top (200) and 178 px from page bottom (560) -> breaks toward "top".
    p_norm = tmp_path / "norm.png"
    s_norm = _save(p_norm, _textured(rng, 200, 200, 15))
    p_tie = tmp_path / "tie.png"
    a_tie = np.full((360, 200, 3), 255, dtype=np.uint8)
    for y in range(178, 182, 2):
        for x in range(0, 200, 8):
            val = int(rng.integers(20, 235))
            a_tie[y : y + 2, x : x + 8] = (val, (val + 55) % 256, 255 - val)
    s_tie = _save(p_tie, a_tie)
    res_tie = segment.segment_chapter(
        [p_norm, p_tie], [p_norm.name, p_tie.name], [s_norm, s_tie], layout="pages", aspects=[1.0]
    )
    assert res_tie.cv.split is None, "companion normal page must keep split None"
    tie_blocks = [u for u in res_tie.units if u["kind"] == "block" and u["rows"][0] >= 200]
    assert len(tie_blocks) == 1, "tie-break page must contain 1 block"
    assert tie_blocks[0]["page_end"] == "top", "equal distance from both ends breaks toward top"


@budget(load="fs")
def test_segment_range_validates_bounds(tmp_path):
    p = tmp_path / "001.png"
    size = _save(p, np.full((100, 100, 3), 255, dtype=np.uint8))
    res = segment.segment_chapter([p], [p.name], [size], layout="strip")
    assert segment.segment_range(res.cv, res.canvas_seams, (10, 10)) == [], "empty range returns empty list"
    with pytest.raises(ValueError, match="out of bounds"):
        segment.segment_range(res.cv, res.canvas_seams, (-1, 10))


def _band_break_page(rng: np.random.Generator, h: int, w: int, *, top_cut: int | None, bot_cut: int | None):
    """Build a textured page with sharp dark/bright breaks at `top_cut` and/or `bot_cut` (no blank void)."""
    arr = np.clip(180 + rng.integers(-12, 13, size=(h, w, 3), dtype=np.int16), 0, 255).astype(np.uint8)
    if top_cut is not None:
        arr[:top_cut] = np.clip(25 + rng.integers(-10, 11, size=(top_cut, w, 3), dtype=np.int16), 0, 255).astype(
            np.uint8
        )
    if bot_cut is not None:
        arr[bot_cut:] = np.clip(25 + rng.integers(-10, 11, size=(h - bot_cut, w, 3), dtype=np.int16), 0, 255).astype(
            np.uint8
        )
    return arr


@budget(load="fs")
def test_segment_tall_page_splits_glued_top_and_both_ends_and_resegment_honors(tmp_path):
    rng = np.random.default_rng(31)
    # Companion normal page (200x200) keeps split None.
    p_norm = tmp_path / "001.png"
    s_norm = _save(p_norm, _textured(rng, 200, 200, 11))

    # Tall page (200x260, shape=1.0 -> page_th=200, excess=60, +-3% window = +-6 px):
    # Sharp break at local row 60 (glued top band, no void).
    p_top = tmp_path / "002.png"
    s_top = _save(p_top, _band_break_page(rng, 260, 200, top_cut=60, bot_cut=None))
    res_top = segment.segment_chapter(
        [p_norm, p_top], [p_norm.name, p_top.name], [s_norm, s_top], layout="pages", aspects=[1.0]
    )
    assert res_top.cv.split is None, "companion normal page must keep split None"
    assert res_top.extra_splits == (260,), "glued top band break at excess must be recorded in extra_splits"
    p1_blocks = sorted(
        (u for u in res_top.units if u["kind"] == "block" and u["rows"][0] >= 200), key=lambda u: u["rows"]
    )
    assert [(b["rows"], b["page_end"]) for b in p1_blocks] == [((200, 260), "top"), ((260, 460), None)], (
        "top glued band splits into its own page_end='top' block"
    )

    # Verify resegment_range honors Result.extra_splits (taking top 10 px leaves (210, 260) and (260, 460)).
    resub = segment.resegment_range(res_top, (200, 460), next_id=20, taken=[(200, 210)])
    assert [u["rows"] for u in resub] == [(210, 260), (260, 460)], "resegment_range must preserve extra_splits"

    # Both top and bottom glued breaks within +-3% of excess (local rows 60 and 200).
    p_both = tmp_path / "003.png"
    s_both = _save(p_both, _band_break_page(rng, 260, 200, top_cut=60, bot_cut=200))
    res_both = segment.segment_chapter(
        [p_norm, p_both], [p_norm.name, p_both.name], [s_norm, s_both], layout="pages", aspects=[1.0]
    )
    assert res_both.extra_splits == (260, 400), "non-overlapping top and bottom glued breaks both split"
    b_both = sorted(
        (u for u in res_both.units if u["kind"] == "block" and u["rows"][0] >= 200), key=lambda u: u["rows"]
    )
    assert [(b["rows"], b["page_end"]) for b in b_both] == [
        ((200, 260), "top"),
        ((260, 400), None),
        ((400, 460), "bottom"),
    ], "both glued bands tagged independently"


@budget(load="fs")
def test_segment_tall_body_page_splits_without_end_zone_filter(tmp_path):
    rng = np.random.default_rng(32)
    # 7-page chapter (pages 0..2 first zone, page 3 BODY, pages 4..6 last zone).
    paths: list = []
    sizes: list[tuple[int, int]] = []
    for i in range(7):
        p = tmp_path / f"{i + 1:03d}.png"
        if i == 3:
            sizes.append(_save(p, _band_break_page(rng, 260, 200, top_cut=None, bot_cut=200)))
        else:
            sizes.append(_save(p, _textured(rng, 200, 200, i * 17)))
        paths.append(p)
    res = segment.segment_chapter(paths, [p.name for p in paths], sizes, layout="pages", aspects=[1.0])
    assert res.cv.split is None, "7-page chapter with 1 tall body page must not be split"
    assert res.extra_splits == (800,), "body tall page break at local row 200 (canvas 800) must split"
    body_blocks = sorted(
        (u for u in res.units if u["kind"] == "block" and 600 <= u["rows"][0] < 860),
        key=lambda u: u["rows"],
    )
    assert [(b["rows"], b["zone"], b["page_end"]) for b in body_blocks] == [
        ((600, 800), "body", None),
        ((800, 860), "body", "bottom"),
    ], "body tall-page band splits and carries geometric page_end='bottom' with zone='body'"


@budget(load="fs")
def test_segment_tall_page_skips_far_seam_and_existing_void(tmp_path):
    rng = np.random.default_rng(33)
    p_norm = tmp_path / "001.png"
    s_norm = _save(p_norm, _textured(rng, 200, 200, 21))

    # Seam at local row 90 vs excess=60 (+-3% window = [54, 66]) -> must NOT split.
    p_far = tmp_path / "002.png"
    s_far = _save(p_far, _band_break_page(rng, 260, 200, top_cut=90, bot_cut=None))
    res_far = segment.segment_chapter(
        [p_norm, p_far], [p_norm.name, p_far.name], [s_norm, s_far], layout="pages", aspects=[1.0]
    )
    assert res_far.extra_splits == (), "seam outside +-3% of excess must not produce an extra split"

    # Existing void [56, 70) covers excess=60 -> already split by voids, extra_splits must stay empty.
    p_void = tmp_path / "003.png"
    a_void = _smooth_art(rng, 260, 200, 150)
    a_void[56:70] = 255
    s_void = _save(p_void, a_void)
    res_void = segment.segment_chapter(
        [p_norm, p_void], [p_norm.name, p_void.name], [s_norm, s_void], layout="pages", aspects=[1.0]
    )
    assert res_void.extra_splits == (), "existing void inside +-3% must suppress redundant extra split"
    v_blocks = sorted(
        (u for u in res_void.units if u["kind"] == "block" and u["rows"][0] >= 200), key=lambda u: u["rows"]
    )
    assert [b["page_end"] for b in v_blocks] == ["top", None], "void-separated top block still tagged page_end='top'"


@budget(load="fs")
def test_segment_tall_page_void_precedence_margin_clamp_and_gutter_edges(tmp_path):
    rng = np.random.default_rng(34)
    p_norm = tmp_path / "001.png"
    s_norm = _save(p_norm, _textured(rng, 200, 200, 29))

    # 1) Wide void [96, 160) on [0, 300) (excess=100, reach=124, win=6): band-facing edge start=96 is in reach,
    #    far edge end=160 is past reach; closer break at 94 must be suppressed.
    p_wide = tmp_path / "002.png"
    a_wide = _band_break_page(rng, 300, 200, top_cut=94, bot_cut=None)
    a_wide[96:160] = 255
    s_wide = _save(p_wide, a_wide)
    res_wide = segment.segment_chapter(
        [p_norm, p_wide], [p_norm.name, p_wide.name], [s_norm, s_wide], layout="pages", aspects=[1.0]
    )
    assert res_wide.extra_splits == (), "wide void whose band-facing edge is in reach must suppress closer break"

    # 2) Blank top-margin void [0, 62) touching p_top with break at 64 (dist=4 <= win=6 for excess=60).
    p_marg = tmp_path / "003.png"
    a_marg = _band_break_page(rng, 260, 200, top_cut=64, bot_cut=None)
    a_marg[:62] = 255
    s_marg = _save(p_marg, a_marg)
    res_marg = segment.segment_chapter(
        [p_norm, p_marg], [p_norm.name, p_marg.name], [s_norm, s_marg], layout="pages", aspects=[1.0]
    )
    assert res_marg.extra_splits == (), "top-margin void touching p_top must clamp and suppress panel break"

    # 3) Interior gutter (6 px < void_min=10 px) at local [57, 63) -> top cuts at inner end edge (canvas 263).
    p_gut = tmp_path / "004.png"
    a_gut = _smooth_art(rng, 260, 200, 150)
    a_gut[57:63] = 255
    s_gut = _save(p_gut, a_gut)
    res_gut = segment.segment_chapter(
        [p_norm, p_gut], [p_norm.name, p_gut.name], [s_norm, s_gut], layout="pages", aspects=[1.0]
    )
    assert res_gut.extra_splits == (263,), "top gutter cuts at its inner end edge (canvas 263)"

    # 4) Off-target void [42, 54) (dist=6 vs closer break at 60 dist=0) -> void still wins.
    p_off = tmp_path / "005.png"
    a_off = _band_break_page(rng, 260, 200, top_cut=60, bot_cut=None)
    a_off[42:54] = 255
    s_off = _save(p_off, a_off)
    res_off = segment.segment_chapter(
        [p_norm, p_off], [p_norm.name, p_off.name], [s_norm, s_off], layout="pages", aspects=[1.0]
    )
    assert res_off.extra_splits == (), "off-target void within window must beat closer non-void break"

    # 5) Strip layout always reports extra_splits == ().
    res_strip = segment.segment_chapter([p_norm, p_gut], [p_norm.name, p_gut.name], [s_norm, s_gut], layout="strip")
    assert res_strip.extra_splits == (), "strip layout produces no tall-page extra_splits"


@budget(load="fs")
def test_segment_tall_page_overlap_tie_break_and_body_resegment(tmp_path):
    rng = np.random.default_rng(35)
    paths: list = []
    sizes: list[tuple[int, int]] = []
    for i in range(7):
        p = tmp_path / f"{i + 1:03d}.png"
        if i == 3:
            sizes.append(_save(p, _band_break_page(rng, 260, 200, top_cut=None, bot_cut=200)))
        else:
            sizes.append(_save(p, _textured(rng, 200, 200, i * 13)))
        paths.append(p)
    res = segment.segment_chapter(paths, [p.name for p in paths], sizes, layout="pages", aspects=[1.0])
    assert res.extra_splits == (800,), "body tall page break splits at canvas 800"
    resub = segment.resegment_range(res, (600, 860), next_id=50, taken=[(800, 810)])
    assert [(u["rows"], u["page_end"]) for u in resub] == [((600, 800), None), ((810, 860), "bottom")], (
        "resegment_range keeps body page_end tag when taken starts at extra_split"
    )

    p_norm = tmp_path / "norm.png"
    s_norm = _save(p_norm, _textured(rng, 200, 200, 3))
    p_ov = tmp_path / "ov.png"
    s_ov = _save(p_ov, _band_break_page(rng, 396, 200, top_cut=198, bot_cut=None))
    res_ov = segment.segment_chapter(
        [p_norm, p_ov], [p_norm.name, p_ov.name], [s_norm, s_ov], layout="pages", aspects=[1.0]
    )
    assert res_ov.cv.split is None, "companion normal page keeps split None for 1.98x page"
    assert res_ov.extra_splits == (398,), "overlapping break at canvas 398 emitted once"


@budget(load="fs")
def test_segment_round_trip_strip_pages_split_and_empty(tmp_path, monkeypatch):
    """serialize_segment/deserialize_segment round-trips every field and resegment_range without decoding pages."""
    rng = np.random.default_rng(42)
    # 1. Strip layout with non-multiple-of-8 blank length (100 + 103 = 203 rows), void, gutter, lone junction.
    p0 = tmp_path / "s0.png"
    p1 = tmp_path / "s1.png"
    a0 = np.full((100, 200, 3), 255, dtype=np.uint8)
    a0[10:40] = _textured(rng, 30, 200, 5)
    a0[46:95] = _textured(rng, 49, 200, 20)
    a1 = np.full((103, 200, 3), 255, dtype=np.uint8)
    a1[0:60] = _textured(rng, 60, 200, 40)
    s0, s1 = _save(p0, a0), _save(p1, a1)
    seg_strip = segment.segment_chapter([p0, p1], ["001.png", "002.png"], [s0, s1], layout="strip")
    assert seg_strip.cv.height % 8 != 0

    # 2. Pages layout unsplit with tall page extra_splits and page_end tags.
    pt = tmp_path / "tall.png"
    st = _save(pt, _band_break_page(rng, 260, 200, top_cut=None, bot_cut=200))
    seg_pages = segment.segment_chapter([p0, pt], ["001.png", "002.png"], [s0, st], layout="pages", aspects=[1.0])
    assert seg_pages.extra_splits == (300,)

    # 3. Pages layout stitched (Split("stitched")) and synthetic resliced (Split("resliced", 2)).
    ps = tmp_path / "stitched.png"
    ss = _save(ps, _textured(rng, 600, 200, 90))
    seg_stitched = segment.segment_chapter([ps], ["001.png"], [ss], layout="pages", aspects=[1.0])
    assert seg_stitched.cv.split == canvas.Split("stitched")
    seg_resliced = segment.SegmentResult(
        version=seg_stitched.version,
        cv=canvas.build_canvas_spec(
            [ps], ["001.png"], [ss], canvas.CanvasSpec("pages", [1.0], canvas.Split("resliced", 2))
        ),
        canvas_seams=seg_stitched.canvas_seams,
        units=seg_stitched.units,
        extra_splits=seg_stitched.extra_splits,
    )

    # 4. Empty canvas (blank_len == 0).
    seg_empty = segment.segment_chapter([p0], ["cover.png"], [s0], layout="strip")
    assert seg_empty.canvas_seams.blank.size == 0

    cases = [
        (seg_strip, [p0, p1], ["001.png", "002.png"], [s0, s1], canvas.CanvasSpec("strip")),
        (seg_pages, [p0, pt], ["001.png", "002.png"], [s0, st], canvas.CanvasSpec("pages", [1.0])),
        (seg_stitched, [ps], ["001.png"], [ss], canvas.CanvasSpec("pages", [1.0])),
        (seg_resliced, [ps], ["001.png"], [ss], canvas.CanvasSpec("pages", [1.0])),
        (seg_empty, [p0], ["cover.png"], [s0], canvas.CanvasSpec("strip")),
    ]
    real_open = segment.strip.open_page

    def fail_open(p):
        msg = f"unexpected open_page during deserialize: {p}"
        raise AssertionError(msg)

    for orig, paths, names, sizes, spec in cases:
        raw = segment.serialize_segment(orig)
        monkeypatch.setattr(segment.strip, "open_page", fail_open)
        rebuilt = segment.deserialize_segment(raw, paths, names, sizes, spec)
        monkeypatch.setattr(segment.strip, "open_page", real_open)
        assert rebuilt.version == segment.SEGMENT_VERSION
        assert rebuilt.cv == orig.cv
        assert np.array_equal(rebuilt.canvas_seams.blank, orig.canvas_seams.blank)
        assert rebuilt.canvas_seams.void_min == orig.canvas_seams.void_min
        assert rebuilt.canvas_seams.voids == orig.canvas_seams.voids
        assert rebuilt.canvas_seams.gutters == orig.canvas_seams.gutters
        assert rebuilt.canvas_seams.junctions == orig.canvas_seams.junctions
        assert rebuilt.canvas_seams.agreed_junctions == orig.canvas_seams.agreed_junctions
        assert rebuilt.units == orig.units
        assert rebuilt.extra_splits == orig.extra_splits

    # resegment_range parity on deserialized tall pages segment.
    raw_pages = segment.serialize_segment(seg_pages)
    rebuilt_pages = segment.deserialize_segment(
        raw_pages, [p0, pt], ["001.png", "002.png"], [s0, st], canvas.CanvasSpec("pages", [1.0])
    )
    assert segment.resegment_range(
        rebuilt_pages, (100, 360), next_id=99, taken=[(300, 310)]
    ) == segment.resegment_range(seg_pages, (100, 360), next_id=99, taken=[(300, 310)])


@budget(load="fs")
def test_deserialize_segment_rejects_corrupt_inputs(tmp_path):
    rng = np.random.default_rng(7)
    p = tmp_path / "p.png"
    s = _save(p, _textured(rng, 40, 40, 1))
    seg = segment.segment_chapter([p], ["001.png"], [s], layout="pages", aspects=[1.0])
    base = segment.serialize_segment(seg)
    spec = canvas.CanvasSpec("pages", [1.0])

    for bad in (None, [], "bad"):
        with pytest.raises(ValueError, match="JSON object"):
            segment.deserialize_segment(bad, [p], ["001.png"], [s], spec)

    missing = dict(base)
    del missing["units"]
    with pytest.raises(ValueError, match="missing field"):
        segment.deserialize_segment(missing, [p], ["001.png"], [s], spec)

    wrong_ver = {**base, "version": 3}
    with pytest.raises(ValueError, match="version"):
        segment.deserialize_segment(wrong_ver, [p], ["001.png"], [s], spec)

    bool_len = {**base, "blank_len": True}
    with pytest.raises(ValueError, match="must be int"):
        segment.deserialize_segment(bool_len, [p], ["001.png"], [s], spec)

    bad_len = {**base, "blank_len": 12}
    with pytest.raises(ValueError, match="blank_len"):
        segment.deserialize_segment(bad_len, [p], ["001.png"], [s], spec)

    bad_b64 = {**base, "blank_b64": "!!!not-base64!!!"}
    with pytest.raises(ValueError, match="corrupt"):
        segment.deserialize_segment(bad_b64, [p], ["001.png"], [s], spec)

    bad_unit_rows = {**base, "units": [[0, "leaf", [0, 999], "sig", None, [], 0, None]]}
    with pytest.raises(ValueError, match="out of bounds"):
        segment.deserialize_segment(bad_unit_rows, [p], ["001.png"], [s], spec)

    bad_leaf_page = {**base, "units": [[0, "leaf", [0, 40], "sig", None, [], 99, None]]}
    with pytest.raises(ValueError, match="not in canvas"):
        segment.deserialize_segment(bad_leaf_page, [p], ["001.png"], [s], spec)

    empty_seg = segment.segment_chapter([p], ["cover.png"], [s], layout="strip")
    empty_bad = {**segment.serialize_segment(empty_seg), "blank_b64": "AA=="}
    with pytest.raises(ValueError, match="must be empty"):
        segment.deserialize_segment(empty_bad, [p], ["cover.png"], [s], canvas.CanvasSpec("strip"))


@budget(load="fs")
def test_resegment_range_unions_explicit_extra_splits(tmp_path):
    """Explicit `extra_splits` splits blocks and childless `pages` leaves without dropping `result.extra_splits`."""
    rng = np.random.default_rng(11)
    p0 = tmp_path / "001.png"
    pt = tmp_path / "002.png"
    s0 = _save(p0, _textured(rng, 200, 200, 1))
    # Tall page (260x200 vs page_th=200 -> unsplit) with a bottom band break at local row 200 (canvas 400).
    st = _save(pt, _band_break_page(rng, 260, 200, top_cut=None, bot_cut=200))
    seg = segment.segment_chapter([p0, pt], ["001.png", "002.png"], [s0, st], layout="pages", aspects=[1.0])
    assert seg.cv.split is None
    assert seg.extra_splits == (400,)
    before_extra = seg.extra_splits
    before_units = tuple((u["id"], tuple(u["members"])) for u in seg.units)

    # Split childless leaf p0 at row 100 while keeping tall-page splits on pt.
    split_leaf = segment.resegment_range(segment.with_extra_splits(seg, [100]), (0, 200), next_id=100)
    assert [u["rows"] for u in split_leaf] == [(0, 100), (100, 200)]
    leaf_pages = {u["page_index"]: u["id"] for u in seg.units if u["kind"] == "leaf"}
    assert all(u["parent"] == leaf_pages.get(0) for u in split_leaf)

    # Explicit extra_splits on pt unions with result.extra_splits (does not drop existing tall-page split 400).
    orig_pt = segment.resegment_range(seg, (200, 460), next_id=200)
    unioned_pt = segment.resegment_range(segment.with_extra_splits(seg, [300]), (200, 460), next_id=200)
    orig_bounds = [u["rows"] for u in orig_pt]
    union_bounds = [u["rows"] for u in unioned_pt]
    assert len(union_bounds) > len(orig_bounds)
    assert [r for r in union_bounds if r[1] == 300]
    assert [r for r in union_bounds if r[0] == 300]
    assert any(r[1] == 400 for r in union_bounds)
    assert any(r[0] == 400 for r in union_bounds)
    assert seg.extra_splits == before_extra
    assert tuple((u["id"], tuple(u["members"])) for u in seg.units) == before_units
