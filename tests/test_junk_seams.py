"""Unit tests for `manga_pipeline.junk.seams` (Phase 1: Segment)."""

import itertools

import numpy as np
from PIL import Image

from manga_pipeline import strip
from manga_pipeline.junk import canvas, seams

from tests.timing import budget


def _save_arr(path, arr: np.ndarray) -> tuple[int, int]:
    Image.fromarray(arr).save(path, "PNG")
    return arr.shape[1], arr.shape[0]


def _textured_block(rng: np.random.Generator, h: int, w: int, base: int) -> np.ndarray:
    noise = rng.integers(-15, 16, size=(h, w, 3), dtype=np.int16)
    return np.clip(base + noise, 0, 255).astype(np.uint8)


@budget(load="pure")
def test_break_scores_local_window_matches_full_canvas_hard_joins_exactly():
    rng = np.random.default_rng(7)
    # Build a 160-row strip with sharp horizontal breaks near MIN_EDGE_BLOCK_PX (40), middle (80), and H-40 (120).
    h, w = 160, 120
    parts = [
        _textured_block(rng, 40, w, 30),
        _textured_block(rng, 40, w, 210),
        _textured_block(rng, 40, w, 40),
        _textured_block(rng, 40, w, 220),
    ]
    full_rgb = np.concatenate(parts, axis=0)
    full_im = Image.fromarray(full_rgb)
    full_gray = np.asarray(full_im.convert("L"), np.float32)
    expected = [40, 80, 120]

    # Verify exact match using 31-row slices centered on each break with global bounds [40, 121).
    found: list[int] = []
    for sm in (40, 80, 120, 39, 121):
        slo = max(0, sm - seams.JUNCTION_PAD)
        shi = min(h, sm + seams.JUNCTION_TAIL_AFTER)
        bounds = seams.BreakBounds(
            lo=max(0, sm - seams.JUNCTION_BREAK_REACH),
            hi=min(h, sm + seams.JUNCTION_BREAK_REACH + 1),
            offset=slo,
            global_lo=strip.MIN_EDGE_BLOCK_PX,
            global_hi=h - strip.MIN_EDGE_BLOCK_PX + 1,
        )
        hits = seams.break_scores(full_gray[slo:shi], bounds, seams.MAX_SEAM)
        found.extend(r for r, _ in hits)
    assert sorted(set(found)) == expected


@budget(load="fs")
def test_find_seams_single_pass_classifies_voids_gutters_and_junctions(tmp_path):
    rng = np.random.default_rng(11)
    # Width 200 -> void_min = round(50 * 200 / 1000) = 10
    p0 = tmp_path / "001.png"
    p1 = tmp_path / "002.png"
    p2 = tmp_path / "003.png"
    p3 = tmp_path / "004.png"
    p4 = tmp_path / "005.png"

    # p0: 50 dark textured rows (ends at 50) -> sharp break into p1 (light textured) at row 50
    s0 = _save_arr(p0, _textured_block(rng, 50, 200, 30))
    # p1: 5 light rows (tiny sliver < 15 rows!) + 5 light rows
    s1 = _save_arr(p1, _textured_block(rng, 10, 200, 210))
    # p2: 10 light rows (continuous with p1 -> lone junction at row 60) + 12 white void rows + 20 textured
    a2 = np.concatenate(
        [
            _textured_block(rng, 10, 200, 210),
            np.full((12, 200, 3), 255, dtype=np.uint8),
            _textured_block(rng, 20, 200, 90),
        ],
        axis=0,
    )
    s2 = _save_arr(p2, a2)
    # p3: different width (width_change junction at row 102) with a 6-row gutter (6 < void_min=10)
    a3 = np.concatenate(
        [
            _textured_block(rng, 15, 160, 90),
            np.full((6, 160, 3), 255, dtype=np.uint8),
            _textured_block(rng, 15, 160, 90),
        ],
        axis=0,
    )
    s3 = _save_arr(p3, a3)
    # p4: 20 rows back at width 200 (width_change junction)
    s4 = _save_arr(p4, _textured_block(rng, 20, 200, 120))

    cv = canvas.build_canvas(
        [p0, p1, p2, p3, p4],
        [p.name for p in (p0, p1, p2, p3, p4)],
        [s0, s1, s2, s3, s4],
        layout="strip",
    )
    seen_pages: list[int] = []
    cs = seams.find_seams(cv, on_page=lambda k, _nat, _sc, _bl: seen_pages.append(k))
    assert seen_pages == [0, 1, 2, 3, 4], "every page decoded once in streaming order"
    assert cs.void_min == 10
    assert len(cs.voids) == 1
    assert cs.voids[0][1] - cs.voids[0][0] >= 10
    assert len(cs.gutters) == 1
    assert cs.gutters[0][1] - cs.gutters[0][0] < 10

    by_row = {j["row"]: j for j in cs.junctions}
    assert by_row[50]["has_break"] is True
    assert by_row[50]["agreed"] is True
    assert by_row[60]["agreed"] is False, "tiny sliver page keeps lone junction unagreed"
    assert by_row[102]["width_change"] is True
    assert by_row[102]["agreed"] is True


@budget(load="fs")
def test_interior_seams_detects_break_within_40px_edge_and_ranks_strength(tmp_path):
    rng = np.random.default_rng(19)
    p = tmp_path / "001.png"
    # 10 px dark promo glued straight onto 100 px bright story panel: break at row 10 (< old 40 px blind zone)
    arr = np.concatenate(
        [
            np.full((10, 200, 3), 20, dtype=np.uint8),
            _textured_block(rng, 40, 200, 230),
            np.full((5, 200, 3), 255, dtype=np.uint8),
            _textured_block(rng, 45, 200, 180),
        ],
        axis=0,
    )
    size = _save_arr(p, arr)
    cv = canvas.build_canvas([p], [p.name], [size], layout="strip")
    cs = seams.find_seams(cv)
    found = seams.interior_seams(cv, 0, cv.height, canvas_seams=cs)
    assert found, "interior seams must find gutter and near-edge break"
    assert found[0]["kinds"] == ("gutter",), "gutter ranks strongest"
    assert any(s["row"] == 10 and "break" in s["kinds"] for s in found), "break at row 10 must not be blinded"
    assert all(seams.strength(a) >= seams.strength(b) for a, b in itertools.pairwise(found))


@budget(load="pure")
def test_strength_orders_distinct_tiers():
    ordered: list[seams.Seam] = [
        {"row": 1, "start": 0, "end": 8, "kinds": ("gutter",), "score": 8.0},
        {"row": 2, "start": 2, "end": 2, "kinds": ("break", "border"), "score": 4.0},
        {"row": 3, "start": 3, "end": 3, "kinds": ("break",), "score": 12.0},
        {"row": 4, "start": 4, "end": 4, "kinds": ("border",), "score": 0.9},
        {"row": 5, "start": 5, "end": 5, "kinds": ("lone_junction",), "score": 0.0},
    ]
    keys = [seams.strength(s) for s in ordered]
    assert keys == sorted(keys, reverse=True)
    assert len({k[0] for k in keys}) == 5


@budget(load="fs")
def test_find_seams_streaming_matches_full_canvas_hard_joins_and_reports_has_blank(tmp_path):
    rng = np.random.default_rng(23)
    # Multi-page canvas with consecutive tiny pages (<15 px), junction near MIN_EDGE_BLOCK_PX (40),
    # and a blank-bordered width-change junction (has_blank must still be True).
    blocks = [
        _textured_block(rng, 40, 200, 25),
        _textured_block(rng, 5, 200, 220),
        _textured_block(rng, 5, 200, 220),
        _textured_block(rng, 5, 200, 220),
        _textured_block(rng, 40, 200, 220),
        np.full((8, 200, 3), 255, dtype=np.uint8),
        _textured_block(rng, 30, 180, 90),
        _textured_block(rng, 45, 200, 15),
    ]
    paths, names, sizes = [], [], []
    scaled_parts = []
    for i, arr in enumerate(blocks):
        p = tmp_path / f"{i:03d}.png"
        s = _save_arr(p, arr)
        paths.append(p)
        names.append(p.name)
        sizes.append(s)
        im = Image.fromarray(arr)
        th = round(s[1] * 200 / s[0])
        scaled_parts.append(np.asarray(im if s[0] == 200 else im.resize((200, th), Image.Resampling.LANCZOS)))
    full_im = Image.fromarray(np.concatenate(scaled_parts, axis=0))
    full_gray = np.asarray(full_im.convert("L"), np.float32)
    bounds = seams.BreakBounds(
        lo=strip.MIN_EDGE_BLOCK_PX,
        hi=full_gray.shape[0] - strip.MIN_EDGE_BLOCK_PX + 1,
        offset=0,
        global_lo=strip.MIN_EDGE_BLOCK_PX,
        global_hi=full_gray.shape[0] - strip.MIN_EDGE_BLOCK_PX + 1,
    )
    expected_joins = [r for r, _ in seams.break_scores(full_gray, bounds, seams.MAX_SEAM)]

    cv = canvas.build_canvas(paths, names, sizes, layout="strip")
    cs = seams.find_seams(cv)
    for j in cs.junctions:
        if not j["width_change"] and not j["has_blank"]:
            want = any(abs(r - j["row"]) <= seams.JUNCTION_BREAK_REACH for r in expected_joins)
            assert j["has_break"] is want, f"junction {j['row']} mismatch"
    wc_blank = next(j for j in cs.junctions if j["width_change"])
    assert wc_blank["has_blank"] is True, "has_blank must be measured even on width_change junctions"

    # Empty canvas
    cv_empty = canvas.build_canvas([], [], [], layout="strip")
    cs_empty = seams.find_seams(cv_empty)
    assert cs_empty.voids == ()
    assert cs_empty.junctions == ()


@budget(load="fs")
def test_interior_seams_subwindow_border_suppression_symmetric_end_break_and_merge(tmp_path):
    # Outer canvas 200 px tall:
    # - Disjoint-column step at row 50 (unit start, 60% width) and row 56 (interior, 40% width):
    #   tests that row 50 cannot suppress row 56 via edges.SEP (8 px).
    # - Separate symmetric 6 px dark bar at [144, 150) inside unit [50, 150): tests break at end - 6.
    arr = np.full((200, 200, 3), 220, dtype=np.uint8)
    arr[50:56, :120] = 20
    arr[56:144, 120:] = 20
    arr[144:150] = 20
    p = tmp_path / "001.png"
    size = _save_arr(p, arr)
    cv = canvas.build_canvas([p], [p.name], [size], layout="strip")
    cs = seams.find_seams(cv)

    found = seams.interior_seams(cv, 50, 150, canvas_seams=cs)
    by_row = {s["row"]: s for s in found}
    assert 56 in by_row, "unit start step at 50 must not suppress interior border at 56"
    assert by_row[56]["kinds"] == ("break", "border")
    assert by_row[56]["score"] >= seams.MAX_SEAM, "merged break+border keeps break score"
    assert 144 in by_row, "symmetric break at end - 6 (144) must be detected"
    assert "break" in by_row[144]["kinds"]
    assert 50 not in by_row
    assert 150 not in by_row
