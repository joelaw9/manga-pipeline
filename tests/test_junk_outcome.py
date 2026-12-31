"""Unit tests for `manga_pipeline.junk.outcome` and remembered-cut geometry in `decision_store` / `propose_lookup`."""

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from manga_pipeline import images
from manga_pipeline.junk import badges, canvas, decision_store, outcome, propose_lookup, segment

from tests.timing import budget


def _make_badge(size: tuple[int, int] = (20, 12), width: int = 200) -> badges.Badge:
    w, h = size
    luma = np.full((h, w), 255, dtype=np.uint8)
    mask = np.zeros((h, w), dtype=bool)
    luma[2 : h - 2, 2 : w - 2] = 20
    mask[2 : h - 2, 2 : w - 2] = True
    return badges.Badge(luma=luma, mask=mask, width=width, fill=None, shape=False)


def _search_row(
    dec_id: int,
    *,
    determiner: str = "human",
    geometry: dict[str, object] | None = None,
    resolves: int | None = None,
) -> decision_store.DecisionRow:
    return decision_store.DecisionRow(
        id=dec_id,
        series_key="s",
        nature="junk",
        determiner=determiner,
        subject=None,
        origin=None,
        tags=(),
        command=None,
        found_by="search",
        resolves=resolves,
        images=None,
        decided_at="2026-01-01T00:00:00Z",
        retired_by=None,
        superseded_by=None,
        active=True,
        geometry=None if geometry is None else json.dumps(geometry),
    )


def _save_page(tmp_path: Path, name: str, arr: np.ndarray) -> tuple[str, str, tuple[int, int]]:
    p = tmp_path / name
    Image.fromarray(arr, "RGB").save(p, "PNG")
    return str(p), name, (arr.shape[1], arr.shape[0])


def _dummy_leaf(uid: int, page: int, rows: tuple[int, int]) -> segment.Unit:
    return {
        "id": uid,
        "kind": "leaf",
        "rows": rows,
        "box": (0, rows[0], 200, rows[1]),
        "pages": [{"page": page, "y0": rows[0], "y1": rows[1]}],
        "zone": "last",
        "ground": "own",
        "signature": f"sig-{uid}",
        "parent": None,
        "members": [],
        "page_index": page,
        "page_end": None,
        "seams": [],
    }


def _decisions_with(tpls: list[tuple[decision_store.DecisionRow, str]]) -> decision_store.Decisions:
    idx = decision_store.Index(
        [r for r, _ in tpls],
        [(r.id, "template", kv, None) for r, kv in tpls],
    )
    return decision_store.Decisions.of_index(idx, "s")


@budget(load="pure")
def test_parse_search_template_cut_and_validation():
    badge = _make_badge()
    raw_kv = "|".join(badge.key_text().split("|")[:2])
    row = _search_row(1, geometry={"kind": "cut", "pad_top": 6, "pad_bottom": 10})
    tpl = decision_store.parse_search_template(row, raw_kv)
    assert tpl.kind == "cut"
    assert tpl.pad_top == 6
    assert tpl.pad_bottom == 10
    assert not tpl.infill

    bad_row = _search_row(2, geometry={"kind": "cut", "pad_top": -1, "pad_bottom": 0})
    with pytest.raises(ValueError, match="pad_top"):
        decision_store.parse_search_template(bad_row, raw_kv)

    bad_kind = _search_row(3, geometry={"kind": "bogus"})
    with pytest.raises(ValueError, match="paint"):
        decision_store.parse_search_template(bad_kind, raw_kv)

    bad_shape_cut = _search_row(4, geometry={"kind": "cut", "shape": True, "pad_top": 2, "pad_bottom": 2})
    with pytest.raises(ValueError, match="shape"):
        decision_store.parse_search_template(bad_shape_cut, raw_kv)


@budget(load="pure")
def test_badges_find_bypasses_mark_paint_for_cut_indices():
    badge = _make_badge(size=(20, 12), width=200)
    page = np.full((100, 200, 3), 255, dtype=np.uint8)
    page[42:50, 82:98] = 20
    finds = badges.find(page, [badge], 200, cut_indices={0})
    assert len(finds.matches) == 1, "expected cut badge match"
    # Template has a 2-px white border, so the matched dark rectangle lies strictly inside tight box.
    tx0, ty0, tx1, ty1 = finds.matches[0].tight
    assert tx0 <= 80
    assert ty0 <= 40
    assert tx1 >= 96
    assert ty1 >= 48


@budget(load="pure")
def test_paint_mask_covers_search_and_infill_safety():
    badge = _make_badge((10, 10), 200)
    full_box = (40, 40, 54, 54)
    full_mask = images.mask_text(np.ones((14, 14), dtype=bool))
    assert outcome.paint_mask_covers_search(full_mask, full_box, badge.mask, (42, 42, 52, 52))

    small_mask = images.mask_text(np.zeros((14, 14), dtype=bool))
    assert not outcome.paint_mask_covers_search(small_mask, full_box, badge.mask, (42, 42, 52, 52))

    # Complex textured art within the LaMa caps passes.
    busy_rgb = np.full((100, 100, 3), 240, dtype=np.uint8)
    for x in (41, 44, 47, 50):
        busy_rgb[30:70, x] = 0
    assert outcome.infill_safety(busy_rgb, full_box, full_mask) == (True, None)

    # Rejects tiny page (< 32 px), out-of-bounds box, empty mask, full-page mask, oversized width/height/area.
    tiny_mask = images.mask_text(np.ones((10, 10), dtype=bool))
    assert not outcome.infill_safety(np.zeros((20, 40, 3), dtype=np.uint8), (0, 0, 10, 10), tiny_mask)[0]
    assert not outcome.infill_safety(busy_rgb, (90, 90, 110, 110), images.mask_text(np.ones((20, 20), dtype=bool)))[0]
    assert not outcome.infill_safety(busy_rgb, full_box, small_mask)[0]
    whole = images.mask_text(np.ones((100, 100), dtype=bool))
    assert not outcome.infill_safety(busy_rgb, (0, 0, 100, 100), whole)[0]
    wide_mask = images.mask_text(np.ones((10, 65), dtype=bool))
    ok_w, why_w = outcome.infill_safety(busy_rgb, (10, 10, 75, 20), wide_mask)
    assert not ok_w
    assert why_w is not None
    assert "width" in why_w
    tall_mask = images.mask_text(np.ones((40, 10), dtype=bool))
    ok_t, why_t = outcome.infill_safety(busy_rgb, (10, 10, 20, 50), tall_mask)
    assert not ok_t
    assert why_t is not None
    assert "height" in why_t
    # Width-normalized height cap clamps against short wide slices too.
    short_slice = np.full((40, 400, 3), 240, dtype=np.uint8)
    big_mask = images.mask_text(np.ones((35, 120), dtype=bool))
    ok_a, why_a = outcome.infill_safety(short_slice, (10, 2, 130, 37), big_mask)
    assert not ok_a
    assert why_a is not None
    assert "area" in why_a


@budget(load="pure")
def test_mask_edge_ink_detects_plain_crossing_and_ignores_clean_art_and_empty_ring():
    """`outcome.mask_edge_ink` detects ink crossing plain edges and returns False on clean ground, art, or empty."""
    box = (40, 40, 80, 70)
    mask = images.mask_text(np.ones((30, 40), dtype=bool))
    clean = np.full((120, 120, 3), 250, dtype=np.uint8)
    crossing = clean.copy()
    crossing[50:56, 34:40] = 0  # black ink bar crossing the left mask edge on plain ground
    art_rgb = np.random.default_rng(3).integers(0, 256, (120, 120, 3), dtype=np.uint8)

    assert not outcome.mask_edge_ink(clean, box, mask)
    assert outcome.mask_edge_ink(crossing, box, mask)
    assert not outcome.mask_edge_ink(art_rgb, box, mask)
    whole = images.mask_text(np.ones((120, 120), dtype=bool))
    assert not outcome.mask_edge_ink(crossing, (0, 0, 120, 120), whole)
    with pytest.raises(ValueError, match="out of bounds"):
        outcome.mask_edge_ink(clean, (100, 100, 140, 140), mask)


@budget(load="pure")
def test_exact_limits_are_wider_in_width_and_area_only():
    w, h = 1000, 3000
    assert outcome.infill_limits(w, h) == (600, 350, 120_000)
    assert outcome.infill_limits(w, h, exact=True) == (900, 350, 250_000)

    def safe(bw: int, bh: int, *, exact: bool) -> tuple[bool, str | None]:
        return outcome.infill_safety_for_size(
            w, h, (10, 10, 10 + bw, 10 + bh), images.mask_text(np.ones((bh, bw), bool)), exact=exact
        )

    assert safe(900, 200, exact=True) == (True, None)
    assert not safe(900, 200, exact=False)[0]
    ok, why = safe(901, 200, exact=True)
    assert not ok
    assert why is not None
    assert "90%" in why, "the refusal names the limit used"
    assert not safe(900, 300, exact=True)[0], "over the area"
    assert not safe(300, 351, exact=True)[0], "over the height"


@budget(load="pure")
def test_infill_limits_matches_infill_safety_for_size_boundaries():
    """`infill_limits` returns None under 32 px and exact floor boundaries matching `infill_safety_for_size`."""
    assert outcome.infill_limits(31, 100) is None
    assert outcome.infill_limits(100, 31) is None
    limits = outcome.infill_limits(101, 40)
    assert limits is not None
    mw, mh, area = limits
    assert (mw, mh, area) == (60, 35, 484)
    assert outcome.infill_safety_for_size(101, 40, (1, 1, 1 + mw, 9), images.mask_text(np.ones((8, mw), bool))) == (
        True,
        None,
    )
    assert not outcome.infill_safety_for_size(101, 40, (1, 1, 2 + mw, 9), images.mask_text(np.ones((8, mw + 1), bool)))[
        0
    ]
    assert outcome.infill_safety_for_size(101, 40, (1, 1, 11, 1 + mh), images.mask_text(np.ones((mh, 10), bool))) == (
        True,
        None,
    )
    assert not outcome.infill_safety_for_size(
        101, 40, (1, 1, 11, 2 + mh), images.mask_text(np.ones((mh + 1, 10), bool))
    )[0]
    area_ok = np.zeros((20, 25), bool)
    area_ok.flat[:area] = True
    area_over = np.zeros((20, 25), bool)
    area_over.flat[: area + 1] = True
    assert outcome.infill_safety_for_size(101, 40, (1, 1, 26, 21), images.mask_text(area_ok)) == (True, None)
    assert not outcome.infill_safety_for_size(101, 40, (1, 1, 26, 21), images.mask_text(area_over))[0]


@budget(load="fs")
def test_outcome_cut_blank_check_and_ml_infill_gate(tmp_path: Path):
    arr = np.full((120, 200, 3), 255, dtype=np.uint8)
    arr[40:52, 80:100] = 20
    path, name, sz = _save_page(tmp_path, "001.png", arr)
    cv = canvas.build_canvas([path], [name], [sz], layout="pages")
    badge = _make_badge((20, 12), 200)
    raw_kv = "|".join(badge.key_text().split("|")[:2])

    cut_row = _search_row(10, geometry={"kind": "cut", "pad_top": 4, "pad_bottom": 4})
    decisions = _decisions_with([(cut_row, raw_kv)])
    tpl = next(iter(decisions.search_templates().values()))
    p_cut: propose_lookup.Placement = {
        "id": 100,
        "kind": "placement",
        "template_id": tpl.template_id,
        "decision_id": 10,
        "key_value": raw_kv,
        "page": 0,
        "tight": (80, 40, 100, 52),
        "box": (80, 40, 100, 52),
        "rows": (36, 56),
        "fill": (255, 255, 255),
        "ring_frac": 1.0,
        "ground": "own",
        "tpl_kind": "cut",
        "pad_top": 4,
        "pad_bottom": 4,
        "shape": False,
        "mask": "",
        "flat": True,
        "infill": False,
        "parent": None,
    }
    extras = propose_lookup.PageScanExtras((p_cut,), (), (), {})
    j = propose_lookup.Judgement("junk", "human", 10, "template", "own")
    res = outcome.resolve(cv, [], extras, {100: j}, outcome.ResolveOptions(decisions=decisions))
    assert res.resolutions[100].resolution == "removed"
    assert res.non_repeating_taken == [(36, 56)]

    arr_dirty = arr.copy()
    arr_dirty[37:55, 10:40] = 0
    path2, name2, sz2 = _save_page(tmp_path, "002.png", arr_dirty)
    cv_dirty = canvas.build_canvas([path2], [name2], [sz2], layout="pages")
    res_dirty = outcome.resolve(cv_dirty, [], extras, {100: j}, outcome.ResolveOptions(decisions=decisions))
    assert res_dirty.resolutions[100].resolution == "kept"
    assert res_dirty.kept_notes

    ml_row = _search_row(11, determiner="ml", geometry={"fill": None, "shape": False, "infill": True})
    ml_dec = _decisions_with([(ml_row, raw_kv)])
    ml_tpl = next(iter(ml_dec.search_templates().values()))
    p_box = (78, 38, 102, 54)
    p_mask = images.mask_text(np.ones((16, 24), dtype=bool))
    p_infill: propose_lookup.Placement = {
        **p_cut,
        "id": 101,
        "decision_id": 11,
        "template_id": ml_tpl.template_id,
        "box": p_box,
        "ground": "art",
        "tpl_kind": "paint",
        "mask": p_mask,
        "infill": True,
    }
    j_ml = propose_lookup.Judgement("junk", "ml", 11, "template", "own")
    res_ml = outcome.resolve(
        cv,
        [],
        propose_lookup.PageScanExtras((p_infill,), (), (), {}),
        {101: j_ml},
        outcome.ResolveOptions(decisions=ml_dec),
    )
    assert res_ml.resolutions[101].resolution == "kept"
    assert "ML" in (res_ml.resolutions[101].note or "")


@budget(load="fs")
def test_outcome_contains_junk_cleared_only_by_matching_resolves(tmp_path: Path):
    arr = np.full((120, 200, 3), 255, dtype=np.uint8)
    arr[40:52, 80:100] = 20
    path, name, sz = _save_page(tmp_path, "001.png", arr)
    cv = canvas.build_canvas([path], [name], [sz], layout="pages")
    badge = _make_badge((20, 12), 200)
    raw_kv = "|".join(badge.key_text().split("|")[:2])

    u = _dummy_leaf(1, 0, (20, 80))
    j_u = propose_lookup.Judgement("contains junk", "human", 50, "signature", "own")

    other_row = _search_row(20, geometry={"kind": "cut", "pad_top": 2, "pad_bottom": 2}, resolves=99)
    dec_other = _decisions_with([(other_row, raw_kv)])
    tpl_other = next(iter(dec_other.search_templates().values()))
    p: propose_lookup.Placement = {
        "id": 100,
        "kind": "placement",
        "template_id": tpl_other.template_id,
        "decision_id": 20,
        "key_value": raw_kv,
        "page": 0,
        "tight": (80, 40, 100, 52),
        "box": (80, 40, 100, 52),
        "rows": (38, 54),
        "fill": (255, 255, 255),
        "ring_frac": 1.0,
        "ground": "own",
        "tpl_kind": "cut",
        "pad_top": 2,
        "pad_bottom": 2,
        "shape": False,
        "mask": "",
        "flat": True,
        "infill": False,
        "parent": 1,
    }
    j_p = propose_lookup.Judgement("junk", "human", 20, "template", "own")
    res_other = outcome.resolve(
        cv,
        [u],
        propose_lookup.PageScanExtras((p,), (), (), {}),
        {1: j_u, 100: j_p},
        outcome.ResolveOptions(decisions=dec_other),
    )
    assert res_other.resolutions[1].resolution == "kept"

    match_row = _search_row(21, geometry={"kind": "cut", "pad_top": 2, "pad_bottom": 2}, resolves=50)
    dec_match = _decisions_with([(match_row, raw_kv)])
    tpl_match = next(iter(dec_match.search_templates().values()))
    p_match: propose_lookup.Placement = {**p, "decision_id": 21, "template_id": tpl_match.template_id}
    j_pm = propose_lookup.Judgement("junk", "human", 21, "template", "own")
    res_match = outcome.resolve(
        cv,
        [u],
        propose_lookup.PageScanExtras((p_match,), (), (), {}),
        {1: j_u, 100: j_pm},
        outcome.ResolveOptions(decisions=dec_match),
    )
    assert res_match.resolutions[1].resolution is None
    assert res_match.kept_notes == []

    # A straddling placement (rows start before u's rows[0]=20) must NOT clear contains junk.
    p_straddle: propose_lookup.Placement = {**p_match, "rows": (10, 54)}
    res_straddle = outcome.resolve(
        cv,
        [u],
        propose_lookup.PageScanExtras((p_straddle,), (), (), {}),
        {1: j_u, 100: j_pm},
        outcome.ResolveOptions(decisions=dec_match),
    )
    assert res_straddle.resolutions[1].resolution == "kept"


@budget(load="fs")
def test_paint_mask_coverage_skipped_for_plain_enforced_for_art(tmp_path: Path):
    arr = np.full((120, 200, 3), 255, dtype=np.uint8)
    arr[40:52, 80:100] = 20
    path, name, sz = _save_page(tmp_path, "001.png", arr)
    cv = canvas.build_canvas([path], [name], [sz], layout="pages")
    badge = _make_badge((20, 12), 200)
    raw_kv = "|".join(badge.key_text().split("|")[:2])

    # Partial paint mask missing interior badge.mask pixels.
    partial_box = (78, 38, 102, 54)
    partial_arr = np.ones((16, 24), dtype=bool)
    partial_arr[5:9, 5:10] = False
    partial_mask = images.mask_text(partial_arr)
    assert not outcome.paint_mask_covers_search(partial_mask, partial_box, badge.mask, (80, 40, 100, 52))

    plain_row = _search_row(30, geometry={"fill": None, "shape": False, "infill": False})
    art_row = _search_row(31, geometry={"fill": None, "shape": False, "infill": True})
    dec_plain = _decisions_with([(plain_row, raw_kv)])
    dec_art = _decisions_with([(art_row, raw_kv)])
    tpl_plain = next(iter(dec_plain.search_templates().values()))
    tpl_art = next(iter(dec_art.search_templates().values()))

    p_plain: propose_lookup.Placement = {
        "id": 200,
        "kind": "placement",
        "template_id": tpl_plain.template_id,
        "decision_id": 30,
        "key_value": raw_kv,
        "page": 0,
        "tight": (80, 40, 100, 52),
        "box": partial_box,
        "rows": (40, 52),
        "fill": (255, 255, 255),
        "ring_frac": 1.0,
        "ground": "plain",
        "tpl_kind": "paint",
        "pad_top": 0,
        "pad_bottom": 0,
        "shape": False,
        "mask": partial_mask,
        "flat": True,
        "infill": False,
        "parent": None,
    }
    p_art: propose_lookup.Placement = {
        **p_plain,
        "id": 201,
        "template_id": tpl_art.template_id,
        "decision_id": 31,
        "ring_frac": 0.5,
        "ground": "art",
        "infill": True,
    }
    j_plain = propose_lookup.Judgement("junk", "human", 30, "template", "own")
    j_art = propose_lookup.Judgement("junk", "human", 31, "template", "own")

    res_plain = outcome.resolve(
        cv,
        [],
        propose_lookup.PageScanExtras((p_plain,), (), (), {}),
        {200: j_plain},
        outcome.ResolveOptions(decisions=dec_plain),
    )
    res_art = outcome.resolve(
        cv,
        [],
        propose_lookup.PageScanExtras((p_art,), (), (), {}),
        {201: j_art},
        outcome.ResolveOptions(decisions=dec_art),
    )
    assert res_plain.resolutions[200].resolution == "blanked"
    assert res_art.resolutions[201].resolution == "kept"
    assert res_art.resolutions[201].note == "paint mask does not cover search mask"

    p_art_no_infill: propose_lookup.Placement = {
        **p_plain,
        "id": 202,
        "ring_frac": 0.5,
        "ground": "art",
        "infill": False,
    }
    res_no_infill = outcome.resolve(
        cv,
        [],
        propose_lookup.PageScanExtras((p_art_no_infill,), (), (), {}),
        {202: j_plain},
        outcome.ResolveOptions(decisions=dec_plain),
    )
    assert res_no_infill.resolutions[202].resolution == "kept"
    assert res_no_infill.resolutions[202].note == "on art with infill disabled"


@budget(load="fs")
def test_decision_4_10_mask_source_gates_stored_plain_masks(tmp_path: Path):
    arr = np.full((120, 200, 3), 255, dtype=np.uint8)
    arr[40:52, 80:100] = 20
    path, name, sz = _save_page(tmp_path, "001.png", arr)
    cv = canvas.build_canvas([path], [name], [sz], layout="pages")
    badge = _make_badge((20, 12), 200)
    raw_kv = "|".join(badge.key_text().split("|")[:2])

    partial_box = (78, 38, 102, 54)
    partial_arr = np.ones((16, 24), dtype=bool)
    partial_arr[5:9, 5:10] = False
    partial_mask = images.mask_text(partial_arr)
    full_mask = images.mask_text(np.ones((16, 24), dtype=bool))

    plain_row = _search_row(32, geometry={"fill": None, "shape": False, "infill": False})
    dec_plain = _decisions_with([(plain_row, raw_kv)])
    tpl_plain = next(iter(dec_plain.search_templates().values()))

    base_p: propose_lookup.Placement = {
        "id": 300,
        "kind": "placement",
        "template_id": tpl_plain.template_id,
        "decision_id": 32,
        "key_value": raw_kv,
        "page": 0,
        "tight": (80, 40, 100, 52),
        "box": partial_box,
        "rows": (40, 52),
        "fill": (255, 255, 255),
        "ring_frac": 1.0,
        "ground": "plain",
        "tpl_kind": "paint",
        "pad_top": 0,
        "pad_bottom": 0,
        "shape": False,
        "mask": partial_mask,
        "flat": True,
        "infill": False,
        "parent": None,
    }
    j = propose_lookup.Judgement("junk", "human", 32, "template", "own")

    # Omitted mask_source defaults to "adaptive" (exempt).
    r_omitted = outcome.resolve(
        cv,
        [],
        propose_lookup.PageScanExtras((base_p,), (), (), {}),
        {300: j},
        outcome.ResolveOptions(decisions=dec_plain),
    )
    assert r_omitted.resolutions[300].resolution == "blanked"

    # Explicit "adaptive" stays exempt.
    p_adaptive: propose_lookup.Placement = {**base_p, "mask_source": "adaptive"}
    r_adaptive = outcome.resolve(
        cv,
        [],
        propose_lookup.PageScanExtras((p_adaptive,), (), (), {}),
        {300: j},
        outcome.ResolveOptions(decisions=dec_plain),
    )
    assert r_adaptive.resolutions[300].resolution == "blanked"

    # Explicit "stored" with non-covering mask is kept.
    p_stored_bad: propose_lookup.Placement = {**base_p, "mask_source": "stored"}
    r_bad = outcome.resolve(
        cv,
        [],
        propose_lookup.PageScanExtras((p_stored_bad,), (), (), {}),
        {300: j},
        outcome.ResolveOptions(decisions=dec_plain),
    )
    assert r_bad.resolutions[300].resolution == "kept"
    assert r_bad.resolutions[300].note == "paint mask does not cover search mask"

    # Explicit "stored" with covering mask is blanked.
    p_stored_ok: propose_lookup.Placement = {**base_p, "mask": full_mask, "mask_source": "stored"}
    r_ok = outcome.resolve(
        cv,
        [],
        propose_lookup.PageScanExtras((p_stored_ok,), (), (), {}),
        {300: j},
        outcome.ResolveOptions(decisions=dec_plain),
    )
    assert r_ok.resolutions[300].resolution == "blanked"


@budget(load="fs")
def test_plain_ground_allows_ml_and_oversized_paint_placements(tmp_path: Path):
    """Plain-ground paint placements bypass both ML and LaMa infill_safety size caps."""
    arr = np.full((120, 200, 3), 255, dtype=np.uint8)
    arr[20:100, 20:180] = 20
    path, name, sz = _save_page(tmp_path, "001.png", arr)
    cv = canvas.build_canvas([path], [name], [sz], layout="pages")
    badge = _make_badge((160, 80), 200)
    raw_kv = "|".join(badge.key_text().split("|")[:2])
    big_box = (20, 20, 180, 100)  # 80% w, 66% h, 53% area: far above LaMa infill caps
    big_mask = images.mask_text(np.ones((80, 160), dtype=bool))

    row = _search_row(40, determiner="ml", geometry={"fill": None, "shape": False, "infill": False})
    dec = _decisions_with([(row, raw_kv)])
    tpl = next(iter(dec.search_templates().values()))
    p: propose_lookup.Placement = {
        "id": 400,
        "kind": "placement",
        "template_id": tpl.template_id,
        "decision_id": 40,
        "key_value": raw_kv,
        "page": 0,
        "tight": big_box,
        "box": big_box,
        "rows": (20, 100),
        "fill": (255, 255, 255),
        "ring_frac": 1.0,
        "ground": "plain",
        "tpl_kind": "paint",
        "pad_top": 0,
        "pad_bottom": 0,
        "shape": False,
        "mask": big_mask,
        "flat": True,
        "infill": False,
        "parent": None,
        "mask_source": "adaptive",
    }
    j = propose_lookup.Judgement("junk", "ml", 40, "template", "own")
    res = outcome.resolve(
        cv,
        [],
        propose_lookup.PageScanExtras((p,), (), (), {}),
        {400: j},
        outcome.ResolveOptions(decisions=dec),
    )
    assert res.resolutions[400].resolution == "blanked"
    assert outcome.placement_coverage(arr, p, tpl) is not None


@budget(load="pure")
def test_placement_coverage_returns_none_on_malformed_mask():
    """Malformed mask text raises ValueError inside images.mask_of; placement_coverage returns None cleanly."""
    arr = np.full((120, 200, 3), 255, dtype=np.uint8)
    badge = _make_badge((20, 12), 200)
    raw_kv = "|".join(badge.key_text().split("|")[:2])
    row = _search_row(41, geometry={"fill": None, "shape": False, "infill": False})
    dec = _decisions_with([(row, raw_kv)])
    tpl = next(iter(dec.search_templates().values()))
    p: propose_lookup.Placement = {
        "id": 401,
        "kind": "placement",
        "template_id": tpl.template_id,
        "decision_id": 41,
        "key_value": raw_kv,
        "page": 0,
        "tight": (80, 40, 100, 52),
        "box": (78, 38, 102, 54),
        "rows": (40, 52),
        "fill": (255, 255, 255),
        "ring_frac": 1.0,
        "ground": "plain",
        "tpl_kind": "paint",
        "pad_top": 0,
        "pad_bottom": 0,
        "shape": False,
        "mask": "not-valid-mask-data",
        "flat": True,
        "infill": False,
        "parent": None,
        "mask_source": "adaptive",
    }
    assert outcome.placement_coverage(arr, p, tpl) is None


@budget(load="fs")
@pytest.mark.parametrize(("exact", "resolution"), [(True, "infilled"), (False, "kept")])
def test_a_wide_paint_on_art_is_applied_only_from_an_exact_template(tmp_path: Path, exact, resolution):
    tight, box = (60, 400, 340, 440), (52, 392, 348, 448)  # 74% of the page's width with its margin
    page = np.random.default_rng(1).integers(0, 256, (1000, 400, 3), dtype=np.uint8)
    cv = canvas.build_canvas([_save_page(tmp_path, "001.png", page)[0]], ["001.png"], [(400, 1000)], layout="pages")
    badge = _make_badge((280, 40), 400)
    key = "|".join(badge.key_text().split("|")[:2])
    geometry: dict[str, object] = {"fill": None, "shape": True, "solid": True, "infill": True}
    row = _search_row(40, geometry={**geometry, "exact": True} if exact else geometry)
    decisions = _decisions_with([(row, key)])
    (tpl,) = decisions.search_templates().values()
    placement: propose_lookup.Placement = {
        "id": 200,
        "kind": "placement",
        "template_id": tpl.template_id,
        "decision_id": 40,
        "key_value": key,
        "page": 0,
        "tight": tight,
        "box": box,
        "rows": (400, 440),
        "fill": (255, 255, 255),
        "ring_frac": 0.2,
        "ground": "art",
        "tpl_kind": "paint",
        "pad_top": 0,
        "pad_bottom": 0,
        "shape": True,
        "mask": images.mask_text(np.ones((box[3] - box[1], box[2] - box[0]), dtype=bool)),
        "flat": False,
        "infill": True,
        "parent": None,
    }
    result = outcome.resolve(
        cv,
        [],
        propose_lookup.PageScanExtras((placement,), (), (), {}),
        {200: propose_lookup.Judgement("junk", "human", 40, "template", "own")},
        outcome.ResolveOptions(decisions=decisions),
    )
    assert result.resolutions[200].resolution == resolution, result.resolutions[200].note
