"""Unit tests for `manga_pipeline.junk.canvas` (Phase 1: Segment)."""

import numpy as np
import pytest
from PIL import Image

from manga_pipeline.junk import canvas

from tests.timing import budget


def _save_solid(path, size, color):
    Image.new("RGB", size, color).save(path, "PNG")


@budget(load="fs")
def test_build_canvas_filters_covers_and_clamps_extreme_slivers(tmp_path):
    p_cov = tmp_path / "cover.png"
    p1 = tmp_path / "001.png"
    p2 = tmp_path / "002.png"
    p3 = tmp_path / "003.png"
    _save_solid(p_cov, (800, 1200), (10, 10, 10))
    _save_solid(p1, (800, 1000), (20, 20, 20))
    _save_solid(p2, (2000, 1), (30, 30, 30))  # 1 * 800 / 2000 = 0.4 -> rounds to 0, clamped to 1
    _save_solid(p3, (800, 1000), (40, 40, 40))

    cv = canvas.build_canvas(
        [p_cov, p1, p2, p3],
        ["cover.png", "001.png", "002.png", "003.png"],
        [(800, 1200), (800, 1000), (2000, 1), (800, 1000)],
        layout="strip",
    )
    assert cv.width == 800
    assert [p["page"] for p in cv.pages] == [1, 2, 3]
    # Keeps strip.strip_layout exact row offsets, including th == 0 for extreme slivers.
    assert [p["th"] for p in cv.pages] == [1000, 0, 1000]
    assert [p["top"] for p in cv.pages] == [0, 1000, 1000]
    assert cv.height == 2000
    assert [s["page"] for s in canvas.to_page_spans(cv, 990, 1010)] == [1, 3]
    with pytest.raises(ValueError, match="zero canvas height"):
        canvas.from_page_span(cv, 2, 0, 1)
    assert cv.split is None
    assert cv.page_shape is None


@budget(load="fs")
@pytest.mark.parametrize(
    ("n", "first_pages", "last_pages"),
    [
        (0, (), ()),
        (1, (0,), (0,)),
        (2, (0,), (1,)),
        (5, (0, 1), (2, 3, 4)),
        (6, (0, 1, 2), (3, 4, 5)),
        (7, (0, 1, 2), (4, 5, 6)),
        (10, (0, 1, 2), (7, 8, 9)),
    ],
)
def test_end_zones_by_content_page_count(tmp_path, n, first_pages, last_pages):
    paths, names, sizes = [], [], []
    for i in range(n):
        p = tmp_path / f"{i:03d}.png"
        _save_solid(p, (100, 200), (i * 10, 0, 0))
        paths.append(p)
        names.append(p.name)
        sizes.append((100, 200))

    cv = canvas.build_canvas(paths, names, sizes, layout="pages", aspects=[2.0])
    assert cv.end_zones.first_pages == first_pages
    assert cv.end_zones.last_pages == last_pages
    if n == 1:
        assert (cv.end_zones.first_end, cv.end_zones.last_start) == (100, 100)
    elif n > 1:
        assert cv.end_zones.first_end == (len(first_pages)) * 200
        assert cv.end_zones.last_start == last_pages[0] * 200


@budget(load="fs")
def test_strip_end_zones_pixel_bounded_and_capped_at_midpoint(tmp_path):
    p = tmp_path / "slice.png"
    _save_solid(p, (800, 100), (0, 0, 0))
    # 10 pages of 800x4000 -> total height 40,000; STRIP_END_ZONE_PX=8000 scales to 6,400 px at width 800.
    cv = canvas.build_canvas([p] * 10, [f"{i:03d}.png" for i in range(10)], [(800, 4000)] * 10, layout="strip")
    assert cv.end_zones.first_end == 6400
    assert cv.end_zones.last_start == 33600
    assert cv.end_zones.first_pages == (0, 1)
    assert cv.end_zones.last_pages == (8, 9)

    # Short strip (2 * 6400 >= 10000) caps both zones at midpoint (height + 1) // 2.
    cv_short = canvas.build_canvas([p] * 5, [f"{i:03d}.png" for i in range(5)], [(800, 2000)] * 5, layout="strip")
    assert cv_short.end_zones.first_end == 5000
    assert cv_short.end_zones.last_start == 5000
    assert cv_short.end_zones.first_pages == (0, 1, 2)
    assert cv_short.end_zones.last_pages == (2, 3, 4)

    # Odd height 10001 -> midpoint 5001 (extra row in first).
    cv_odd = canvas.build_canvas([p], ["001.png"], [(800, 10001)], layout="strip")
    assert cv_odd.end_zones.first_end == 5001
    assert cv_odd.end_zones.last_start == 5001

    # Exact width 1000 and 2 * ez_px == height (16000): seamless boundary at 8000.
    cv_eq = canvas.build_canvas([p] * 2, ["001.png", "002.png"], [(1000, 8000), (1000, 8000)], layout="strip")
    assert (cv_eq.end_zones.first_end, cv_eq.end_zones.last_start) == (8000, 8000)
    assert cv_eq.end_zones.first_pages == (0,)
    assert cv_eq.end_zones.last_pages == (1,)

    # 1-row strip: midpoint 1, zone_of reports 'first'.
    cv_one = canvas.build_canvas([p], ["001.png"], [(1000, 1)], layout="strip")
    assert (cv_one.end_zones.first_end, cv_one.end_zones.last_start) == (1, 1)
    assert canvas.zone_of(cv_one, 0, 1) == "first"

    # Sliver page with th == 0 is excluded from first_pages/last_pages.
    cv_sliver = canvas.build_canvas(
        [p] * 3,
        ["001.png", "002.png", "003.png"],
        [(1000, 4000), (2000, 1), (1000, 16000)],
        layout="strip",
    )
    assert cv_sliver.pages[1]["th"] == 0
    assert 1 not in cv_sliver.end_zones.first_pages
    assert 1 not in cv_sliver.end_zones.last_pages


@budget(load="fs")
def test_to_page_spans_and_from_page_span_handle_scaling_and_upscaled_slice(tmp_path):
    p1 = tmp_path / "001.png"
    p2 = tmp_path / "002.png"
    _save_solid(p1, (1000, 500), (255, 0, 0))
    _save_solid(p2, (500, 100), (0, 255, 0))  # upscaled 2x on canvas -> th = 200

    cv = canvas.build_canvas([p1, p2], ["001.png", "002.png"], [(1000, 500), (500, 100)], layout="strip")
    assert cv.width == 1000
    assert cv.height == 700

    # Cross-junction projection
    spans = canvas.to_page_spans(cv, 400, 550)
    assert spans == [{"page": 0, "y0": 400, "y1": 500}, {"page": 1, "y0": 0, "y1": 25}]

    # Single-row slice on 2x upscaled page still yields y0 < y1
    tiny = canvas.to_page_spans(cv, 500, 501)
    assert len(tiny) == 1
    assert tiny[0]["page"] == 1
    assert 0 <= tiny[0]["y0"] < tiny[0]["y1"] <= 100

    assert canvas.from_page_span(cv, 1, 20, 40) == (540, 580)
    assert canvas.from_page_span(cv, 0, 0, 500) == (0, 500)


@budget(load="fs")
def test_zone_of_handles_overlap_and_midpoint_tie_break(tmp_path):
    paths, names, sizes = [], [], []
    for i in range(8):
        p = tmp_path / f"{i:03d}.png"
        _save_solid(p, (100, 100), (0, 0, 0))
        paths.append(p)
        names.append(p.name)
        sizes.append((100, 100))
    cv = canvas.build_canvas(paths, names, sizes, layout="pages", aspects=[1.0])
    assert canvas.zone_of(cv, 250, 350) == "first"  # straddles first/body
    assert canvas.zone_of(cv, 300, 500) == "body"
    assert canvas.zone_of(cv, 450, 550) == "last"  # straddles body/last
    # Spanning first + body + last: midpoint compared to midpoint of body (400), not first_end (300)
    assert canvas.zone_of(cv, 0, 501) == "first"
    assert canvas.zone_of(cv, 200, 650) == "last"

    # 1-page canvas (even, odd, and 1-row): midpoint tie-break -> first
    cv1 = canvas.build_canvas(paths[:1], names[:1], sizes[:1], layout="pages", aspects=[1.0])
    assert canvas.zone_of(cv1, 0, 100) == "first"
    assert canvas.zone_of(cv1, 0, 50) == "first"
    assert canvas.zone_of(cv1, 50, 100) == "last"

    p_odd = tmp_path / "odd.png"
    _save_solid(p_odd, (100, 101), (0, 0, 0))
    cv_odd = canvas.build_canvas([p_odd], ["odd.png"], [(100, 101)], layout="pages", aspects=[1.01])
    assert canvas.zone_of(cv_odd, 0, 101) == "first"

    p_one = tmp_path / "one.png"
    _save_solid(p_one, (100, 1), (0, 0, 0))
    cv_one = canvas.build_canvas([p_one], ["one.png"], [(100, 1)], layout="pages", aspects=[0.01])
    assert canvas.zone_of(cv_one, 0, 1) == "first"


@budget(load="fs")
def test_pages_layout_records_fallback_page_shape_and_validates_inputs(tmp_path):
    p = tmp_path / "001.png"
    _save_solid(p, (100, 140), (200, 200, 200))
    cv = canvas.build_canvas([p], ["001.png"], [(100, 140)], layout="pages", aspects=None)
    assert cv.page_shape == pytest.approx(1.42)
    assert cv.split is None

    rendered = canvas.render_rows(cv, 10, 30)
    assert rendered.size == (100, 20)
    assert np.asarray(rendered).mean() == pytest.approx(200.0)

    with pytest.raises(ValueError, match="equal length"):
        canvas.build_canvas([p], [], [(100, 140)], layout="strip")
    with pytest.raises(ValueError, match="non-positive"):
        canvas.build_canvas([p], ["001.png"], [(0, 140)], layout="strip")
    with pytest.raises(ValueError, match="out of bounds"):
        canvas.to_page_spans(cv, 0, 141)
    with pytest.raises(ValueError, match="not a content page"):
        canvas.from_page_span(cv, 9, 0, 10)
