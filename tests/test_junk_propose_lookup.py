"""Tests for `manga_pipeline.junk.propose_lookup` (Phase 3.3)."""

import json

import numpy as np
from PIL import Image

from manga_pipeline import images, strip
from manga_pipeline.junk import badges, canvas, decision_store, marks, propose_lookup, scan_store, segment
from manga_pipeline.junk.decision_store import DecisionRow

from tests.timing import budget


def _sig(word: int, *, aspect: float = 0.7) -> str:
    return images.sig_to_str(((word,), aspect))


def _flip_bits(word: int, count: int) -> int:
    return word ^ ((1 << count) - 1)


def _unit(
    uid: int,
    kind: segment.UnitKind,
    rows: tuple[int, int],
    sig: str,
    **extra: object,
) -> segment.Unit:
    page = int(extra["page"]) if "page" in extra and isinstance(extra["page"], int) else 0
    zone: canvas.Zone = "last"
    raw_zone = extra.get("zone")
    if raw_zone in ("first", "last", "body"):
        zone = raw_zone
    parent = extra.get("parent")
    members = extra.get("members")
    page_end = extra.get("page_end")
    pe: segment.PageEnd | None = page_end if page_end in ("top", "bottom") else None
    return {
        "id": uid,
        "kind": kind,
        "rows": rows,
        "box": (0, rows[0], 400, rows[1]),
        "pages": [{"page": page, "y0": 0, "y1": rows[1] - rows[0]}],
        "zone": zone,
        "ground": "own",
        "signature": sig,
        "parent": parent if isinstance(parent, int) else None,
        "members": [int(m) for m in members] if isinstance(members, list) else [],
        "page_index": page if kind == "leaf" else None,
        "page_end": pe,
        "seams": [],
    }


def _drow(did: int, series_key: str, nature: str, **extra: object) -> DecisionRow:
    found_by = extra.get("found_by")
    geometry = extra.get("geometry")
    determiner = extra.get("determiner")
    return DecisionRow(
        id=did,
        series_key=series_key,
        nature=nature,
        determiner=determiner if isinstance(determiner, str) else "claude",
        subject=None,
        origin=None,
        tags=(),
        command=None,
        found_by=found_by if isinstance(found_by, str) else None,
        resolves=None,
        images=None,
        decided_at="2026-12-20T00:00:00Z",
        retired_by=None,
        superseded_by=None,
        active=True,
        geometry=geometry if isinstance(geometry, str) else None,
    )


@budget(load="pure")
def test_margined_leaves_and_d19_d63_propagation():
    sig_leaf = _sig(0xAAAA_5555_1234_5678)
    sig_b1 = _sig(0x1111_2222_3333_4444)
    sig_b2 = _sig(0x5555_6666_7777_8888)
    sig_leaf2 = _sig(0x9999_AAAA_BBBB_CCCC)
    sig_b3 = _sig(0xCCCC_DDDD_EEEE_FFFF)
    sig_pe = _sig(0x0F0F_1234_5678_9ABC)
    wording = "official copyright notice story block"

    # Leaf 0: 1 margined block 1 (page_end=None) -> Option A margined leaf.
    # Leaf 2: 2 blocks (3, 4); block 3 has own content wording -> leaf 2 becomes 'contains junk', block 4 takes junk.
    # Leaf 5: 1 page_end block 6 -> NOT an Option A margined leaf.
    units = [
        _unit(0, "leaf", (0, 500), sig_leaf, page=0, members=[1]),
        _unit(1, "block", (20, 480), sig_b1, page=0, parent=0),
        _unit(2, "leaf", (500, 1000), sig_leaf2, page=1, members=[3, 4]),
        _unit(3, "block", (500, 700), sig_b2, page=1, parent=2),
        _unit(4, "block", (700, 1000), sig_b3, page=1, parent=2),
        _unit(5, "leaf", (1000, 1500), _sig(0x2468_1357_9BDF_0246), page=2, members=[6]),
        _unit(6, "block", (1000, 1100), sig_pe, page=2, parent=5, page_end="top"),
    ]
    assert propose_lookup.find_margined_leaves(units) == {0: 1}

    # s2 agrees junk on leaf 2; s1 has own content wording on block 3, own content on leaf 0.
    d_rows = [_drow(1, "s1", "content"), _drow(2, "s2", "junk"), _drow(3, "s1", "content")]
    k_rows = [
        (1, "signature", sig_leaf, None),
        (2, "signature", sig_leaf2, None),
        (3, "signature", _sig(0x7777_1111_2222_3333), None),
        (3, "wording", wording, 200),
    ]
    idx = decision_store.index_of(d_rows, k_rows)
    dec = decision_store.Decisions.of_index(idx, "s1")
    empty_extras = propose_lookup.PageScanExtras((), (), (), {})
    judgements = propose_lookup.lookup_units(units, empty_extras, dec, wordings={3: (wording, 200)})

    assert judgements[0].nature == "content"
    assert judgements[1].nature == "content"
    assert judgements[1].from_parent == 0
    assert judgements[2].nature == "contains junk"
    assert judgements[3].nature == "content"
    assert judgements[4].nature == "junk"
    assert judgements[4].matched_by == "agreement"
    assert judgements[4].from_parent == 2


@budget(load="pure")
def test_repeating_and_credit_start_rules():
    sig_wm = _sig(0xFF00_0000_0000_00FF)
    sig_top = _sig(0x00FF_0000_00FF_0000)
    sig_credit = _sig(0x0F0F_F0F0_0F0F_F0F0)
    sig_body = _sig(0xF0F0_0F0F_F0F0_0F0F)
    sig_ml = _sig(0xAAAA_5555_AAAA_5555)
    sig_leaf = _sig(0x3333_CCCC_3333_CCCC)
    sig_c1 = _sig(0x5555_AAAA_5555_AAAA)
    sig_c2 = _sig(0x1234_5678_9ABC_DEF0)
    units = [
        _unit(0, "block", (1000, 1200), sig_body, zone="body"),
        _unit(1, "block", (2000, 2100), sig_wm, zone="last"),
        _unit(2, "block", (2200, 2300), sig_top, zone="last", page_end="top"),
        _unit(3, "block", (2400, 2600), sig_credit, zone="last"),
        _unit(4, "block", (2700, 2800), sig_ml, zone="last"),
        # 1 junk leaf + 2 inherited child blocks must NOT double-count as a repeating watermark.
        _unit(5, "leaf", (2900, 3200), sig_leaf, zone="last", page=1, members=[6, 7]),
        _unit(6, "block", (2900, 3050), sig_c1, zone="last", page=1, parent=5),
        _unit(7, "block", (3050, 3200), sig_c2, zone="last", page=1, parent=5),
    ]
    judgements = {
        1: propose_lookup.Judgement("junk", "claude", 10, "signature", "own"),
        2: propose_lookup.Judgement("junk", "claude", 20, "signature", "own"),
        3: propose_lookup.Judgement("junk", "agreement", None, "signature", "agreement"),
        4: propose_lookup.Judgement("junk", "ml", 40, "signature", "own"),
        5: propose_lookup.Judgement("junk", "claude", 50, "signature", "own"),
        6: propose_lookup.Judgement("junk", "claude", 50, "signature", "own", from_parent=5),
        7: propose_lookup.Judgement("junk", "claude", 50, "signature", "own", from_parent=5),
    }
    rep = propose_lookup.compute_repeating_and_credit_start(
        units, judgements, known_repeating=[scan_store.Sighting("signature", sig_wm)]
    )
    assert rep.watermark_unit_ids == frozenset({1})
    assert rep.repeating_keys == (scan_store.Sighting("signature", sig_wm),)
    assert rep.credit_start == 2400

    units_body_match = [
        _unit(0, "block", (1000, 1200), _sig(_flip_bits(0xFF00_0000_0000_00FF, 2)), zone="body"),
        units[1],
    ]
    rep2 = propose_lookup.compute_repeating_and_credit_start(units_body_match, judgements)
    assert rep2.watermark_unit_ids == frozenset({1})


@budget(load="fs")
def test_scan_page_extras_single_decode_and_split_guards(tmp_path):
    arr = np.full((1800, 1200, 3), 255, dtype=np.uint8)
    # Compact red badge on a large white page (area >= 5000, frac < 0.01 -> GRAY_MARK).
    arr[1600:1640, 900:1100, 0] = 240
    arr[1600:1640, 900:1100, 1] = 20
    arr[1600:1640, 900:1100, 2] = 20
    page_path = tmp_path / "p0.png"
    Image.fromarray(arr, "RGB").save(page_path)

    luma = np.full((12, 12), 255, dtype=np.uint8)
    luma[2:10, 2:10] = 20
    mask = np.zeros((12, 12), dtype=bool)
    mask[2:10, 2:10] = True
    badge = badges.Badge(luma, mask, 1200, (255, 255, 255), shape=False)
    png_b64 = badge.key_text().split("|", 1)[0]
    geom = json.dumps({"kind": "paint", "fill": [255, 255, 255], "shape": False, "infill": False})
    tpl = decision_store.parse_search_template(
        _drow(99, "s1", "junk", found_by="search", geometry=geom), f"{png_b64}|1200"
    )

    lp: canvas.CanvasPage = {"page": 0, "w": 1200, "h": 1800, "top": 0, "th": 1800, "path": str(page_path)}
    ez = canvas.EndZones(1800, 0, (0,), (0,))
    cv_unsplit = canvas.Canvas(1200, 1800, (lp,), ez, None, "pages", 1.5)
    cv_split = canvas.Canvas(1200, 1800, (lp,), ez, canvas.Split(None), "pages", 1.5)
    # Leaf 0 + inner block 1 enclosing the red spot -> 3-level innermost nesting picks block 1.
    units = [
        _unit(0, "leaf", (0, 1800), _sig(0x1111_2222_3333_4444), page=0, members=[1]),
        _unit(1, "block", (1550, 1700), _sig(0xAAAA_5555_1111_2222), page=0, parent=0),
    ]

    extras_unsplit = propose_lookup.scan_page_extras(cv_unsplit, units, [tpl])
    assert len(extras_unsplit.spots) == 1
    assert extras_unsplit.spots[0]["parent"] == 1
    assert 0 in extras_unsplit.text_features

    # Art-skipped placement does NOT suppress spot; split chapter skips spots and text features.
    extras_split = propose_lookup.scan_page_extras(cv_split, units, [tpl])
    assert extras_split.spots == ()
    assert 0 not in extras_split.text_features


@budget(load="pure")
def test_d19_d34_d63_edge_overrides():
    # Leaf 0: own non-ml content leaf overrides ml junk child 1.
    # Leaf 2: own junk leaf upgraded to 'contains junk' by own 'contains junk' child 3.
    # Leaf 4: own junk leaf overrides agreement content child 5 (D34).
    # Leaf 6: own ml content leaf does NOT override own/agreement child 7.
    # Leaf 8: own claude junk leaf is NOT upgraded by own ml content child 9; leaf stays junk and overrides child 9.
    sig_l0 = _sig(0x1111_2222_3333_0001)
    sig_b1 = _sig(0x2222_3333_4444_0002)
    sig_l2 = _sig(0x3333_4444_5555_0003)
    sig_b3 = _sig(0x4444_5555_6666_0004)
    sig_l4 = _sig(0x5555_6666_7777_0005)
    sig_b5 = _sig(0x6666_7777_8888_0006)
    sig_l6 = _sig(0x7777_8888_9999_0007)
    sig_b7 = _sig(0x8888_9999_AAAA_0008)
    sig_l8 = _sig(0x9999_AAAA_BBBB_0009)
    sig_b9 = _sig(0xAAAA_BBBB_CCCC_000A)
    units = [
        _unit(0, "leaf", (0, 500), sig_l0, page=0, members=[1]),
        _unit(1, "block", (10, 490), sig_b1, page=0, parent=0),
        _unit(2, "leaf", (500, 1000), sig_l2, page=1, members=[3]),
        _unit(3, "block", (510, 990), sig_b3, page=1, parent=2),
        _unit(4, "leaf", (1000, 1500), sig_l4, page=2, members=[5]),
        _unit(5, "block", (1010, 1490), sig_b5, page=2, parent=4),
        _unit(6, "leaf", (1500, 2000), sig_l6, page=3, members=[7]),
        _unit(7, "block", (1510, 1990), sig_b7, page=3, parent=6),
        _unit(8, "leaf", (2000, 2500), sig_l8, page=4, members=[9]),
        _unit(9, "block", (2010, 2490), sig_b9, page=4, parent=8),
    ]
    d_rows = [
        _drow(1, "s1", "content"),
        _drow(2, "s1", "junk", determiner="ml"),
        _drow(3, "s1", "junk"),
        _drow(4, "s1", "contains junk"),
        _drow(5, "s1", "junk"),
        _drow(6, "s2", "content"),
        _drow(7, "s3", "content"),
        _drow(8, "s1", "content", determiner="ml"),
        _drow(9, "s2", "junk"),
        _drow(10, "s1", "junk"),
        _drow(11, "s1", "content", determiner="ml"),
        _drow(12, "s3", "junk"),
    ]
    k_rows = [
        (1, "signature", sig_l0, None),
        (2, "signature", sig_b1, None),
        (3, "signature", sig_l2, None),
        (4, "signature", sig_b3, None),
        (5, "signature", sig_l4, None),
        (6, "signature", sig_b5, None),
        (7, "signature", sig_b5, None),
        (8, "signature", sig_l6, None),
        (9, "signature", sig_b7, None),
        (10, "signature", sig_l8, None),
        (11, "signature", sig_b9, None),
        (12, "signature", sig_b7, None),
    ]
    dec = decision_store.Decisions.of_index(decision_store.index_of(d_rows, k_rows), "s1")
    empty = propose_lookup.PageScanExtras((), (), (), {})
    judgements = propose_lookup.lookup_units(units, empty, dec)

    assert judgements[0].nature == "content"
    assert judgements[1].nature == "content"
    assert judgements[1].from_parent == 0
    assert judgements[2].nature == "contains junk"
    assert judgements[2].note == "member content"
    assert judgements[3].nature == "contains junk"
    assert judgements[4].nature == "junk"
    assert judgements[5].nature == "junk"
    assert judgements[5].from_parent == 4
    assert judgements[6].nature == "content"
    assert judgements[7].nature == "junk"
    assert judgements[7].from_parent is None
    assert judgements[8].nature == "junk"
    assert judgements[9].nature == "junk"
    assert judgements[9].from_parent == 8


@budget(load="pure")
def test_ml_junk_leaf_propagates_to_undecided_and_upgrades_on_agreement_content():
    sig_leaf = _sig(0x1234_2222_3333_4444)
    sig_undec = _sig(0x5678_3333_4444_5555)
    sig_agree = _sig(0x9ABC_4444_5555_6666)
    units = [
        _unit(0, "leaf", (0, 500), sig_leaf, page=0, members=[1, 2]),
        _unit(1, "block", (10, 250), sig_undec, page=0, parent=0),
        _unit(2, "block", (250, 490), sig_agree, page=0, parent=0),
    ]
    d_rows = [
        _drow(1, "s1", "junk", determiner="ml"),
        _drow(2, "s2", "content"),
        _drow(3, "s3", "content"),
    ]
    k_rows = [
        (1, "signature", sig_leaf, None),
        (2, "signature", sig_agree, None),
        (3, "signature", sig_agree, None),
    ]
    dec = decision_store.Decisions.of_index(decision_store.index_of(d_rows, k_rows), "s1")
    empty = propose_lookup.PageScanExtras((), (), (), {})
    judgements = propose_lookup.lookup_units(units, empty, dec)

    assert judgements[0].nature == "contains junk"
    assert judgements[0].note == "member content"
    assert judgements[1].nature == "junk"
    assert judgements[1].determiner == "ml"
    assert judgements[1].from_parent == 0
    assert judgements[2].nature == "content"
    assert judgements[2].matched_by == "agreement"


@budget(load="pure")
def test_option_a_child_body_watermark_and_diff_decision_children_repeat():
    # Option A leaf (sig_leaf, last zone) whose sole block (sig_block) matches a body block:
    # both block and leaf become watermarks and credit_start is None (leaf sig not added to repeating_keys).
    sig_leaf = _sig(0xAAAA_1111_2222_3333)
    sig_block = _sig(0xBBBB_4444_5555_6666)
    units_opt_a = [
        _unit(0, "block", (0, 200), sig_block, zone="body", page=0),
        _unit(1, "leaf", (2000, 2400), sig_leaf, zone="last", page=1, members=[2]),
        _unit(2, "block", (2020, 2380), sig_block, zone="last", page=1, parent=1),
    ]
    j_opt_a = {
        1: propose_lookup.Judgement("junk", "claude", 10, "signature", "own"),
        2: propose_lookup.Judgement("junk", "claude", 11, "signature", "own"),
    }
    rep_opt_a = propose_lookup.compute_repeating_and_credit_start(units_opt_a, j_opt_a)
    assert rep_opt_a.watermark_unit_ids == frozenset({1, 2})
    assert rep_opt_a.repeating_keys == (scan_store.Sighting("signature", sig_block),)
    assert rep_opt_a.credit_start is None

    # Last-zone junk leaf (decision 200) holding 2 child blocks both directly matching decision 100:
    # decision 100 counts >= 2 and reaches repeating_keys.
    sig_p = _sig(0xCCCC_1111_2222_3333)
    sig_c1 = _sig(0xDDDD_4444_5555_6666)
    sig_c2 = _sig(0xEEEE_7777_8888_9999)
    units_diff = [
        _unit(10, "leaf", (1000, 1400), sig_p, zone="last", page=0, members=[11, 12]),
        _unit(11, "block", (1000, 1200), sig_c1, zone="last", page=0, parent=10),
        _unit(12, "block", (1200, 1400), sig_c2, zone="last", page=0, parent=10),
    ]
    j_diff = {
        10: propose_lookup.Judgement("junk", "claude", 200, "signature", "own"),
        11: propose_lookup.Judgement("junk", "claude", 100, "signature", "own"),
        12: propose_lookup.Judgement("junk", "claude", 100, "signature", "own"),
    }
    rep_diff = propose_lookup.compute_repeating_and_credit_start(units_diff, j_diff)
    assert rep_diff.watermark_unit_ids == frozenset({11, 12})
    assert set(rep_diff.repeating_keys) == {
        scan_store.Sighting("signature", sig_c1),
        scan_store.Sighting("signature", sig_c2),
    }


@budget(load="pure")
def test_repeating_option_a_ml_and_parent_watermark_guard():
    sig_opt_a_leaf = _sig(0xAAAA_0000_0000_1111)
    sig_opt_a_blk = _sig(0xBBBB_0000_0000_2222)
    sig_ml_a = _sig(0xCCCC_0000_0000_3333)
    sig_ml_b = _sig(0xDDDD_0000_0000_4444)
    sig_rep_a = _sig(0xEEEE_0000_0000_5555)
    sig_rep_b = _sig(0xFFFF_0000_0000_6666)
    sig_wm_leaf = _sig(0x1212_3434_5656_7878)
    sig_wm_child = _sig(0x9898_7676_5454_3232)

    # Option A margined leaf + sole block directly matching decision_id 100 (from_parent=None on both)
    # must NOT double-count as a repeating watermark, and anchors credit_start at 1000.
    units_opt_a = [
        _unit(1, "leaf", (1000, 1400), sig_opt_a_leaf, zone="last", page=0, members=[2]),
        _unit(2, "block", (1020, 1380), sig_opt_a_blk, zone="last", page=0, parent=1),
    ]
    j_opt_a = {
        1: propose_lookup.Judgement("junk", "claude", 100, "signature", "own"),
        2: propose_lookup.Judgement("junk", "claude", 100, "signature", "own"),
    }
    rep_opt_a = propose_lookup.compute_repeating_and_credit_start(units_opt_a, j_opt_a)
    assert rep_opt_a.watermark_unit_ids == frozenset()
    assert rep_opt_a.credit_start == 1000

    # Child block whose parent is a watermark (by body match) must NOT anchor credit_start even if from_parent is None.
    units_parent_wm = [
        _unit(10, "block", (100, 300), sig_wm_leaf, zone="body", page=0),
        _unit(11, "leaf", (2000, 2400), sig_wm_leaf, zone="last", page=1, members=[12]),
        _unit(12, "block", (2020, 2380), sig_wm_child, zone="last", page=1, parent=11),
    ]
    j_parent_wm = {
        11: propose_lookup.Judgement("junk", "claude", 200, "signature", "own"),
        12: propose_lookup.Judgement("junk", "claude", 201, "signature", "own"),
    }
    rep_parent_wm = propose_lookup.compute_repeating_and_credit_start(units_parent_wm, j_parent_wm)
    assert 11 in rep_parent_wm.watermark_unit_ids
    assert rep_parent_wm.credit_start is None

    # 2 last-zone units sharing an ml decision_id -> NOT a watermark.
    units_ml = [
        _unit(20, "block", (3000, 3100), sig_ml_a, zone="last", page=2),
        _unit(21, "block", (3200, 3300), sig_ml_b, zone="last", page=3),
    ]
    j_ml = {
        20: propose_lookup.Judgement("junk", "ml", 300, "signature", "own"),
        21: propose_lookup.Judgement("junk", "ml", 300, "signature", "own"),
    }
    rep_ml = propose_lookup.compute_repeating_and_credit_start(units_ml, j_ml)
    assert rep_ml.watermark_unit_ids == frozenset()
    assert rep_ml.repeating_keys == ()
    assert rep_ml.credit_start == 3000

    # 2 last-zone units sharing a non-ML decision_id -> IS a watermark.
    units_non_ml = [
        _unit(30, "block", (3000, 3100), sig_rep_a, zone="last", page=2),
        _unit(31, "block", (3200, 3300), sig_rep_b, zone="last", page=3),
    ]
    j_non_ml = {
        30: propose_lookup.Judgement("junk", "claude", 400, "signature", "own"),
        31: propose_lookup.Judgement("junk", "claude", 400, "signature", "own"),
    }
    rep_non_ml = propose_lookup.compute_repeating_and_credit_start(units_non_ml, j_non_ml)
    assert rep_non_ml.watermark_unit_ids == frozenset({30, 31})
    assert len(rep_non_ml.repeating_keys) == 2
    assert rep_non_ml.credit_start is None


@budget(load="pure")
def test_spot_lookup_content_wins_and_no_cross_series_agreement():
    units = [
        _unit(0, "leaf", (0, 1000), _sig(0x1010_2020_3030_4040), page=0, members=[1]),
        _unit(1, "block", (200, 600), _sig(0x5050_6060_7070_8080), page=0, parent=0),
    ]

    # _lookup_spots: content variant wins over junk; other-series spot does NOT agree.
    def _tpl_key(fill_val: int) -> str:
        rgb = np.full((12, 12, 3), 255, dtype=np.uint8)
        rgb[2:10, 2:10] = fill_val
        mask = np.zeros((12, 12), dtype=bool)
        mask[2:10, 2:10] = True
        return propose_lookup.marks.Template(rgb, mask).key_text()

    key_junk = _tpl_key(10)
    key_keep = _tpl_key(120)
    key_other = _tpl_key(200)
    spot_mix: propose_lookup.Spot = {
        "id": 90,
        "kind": "spot",
        "variant": 0,
        "reps": (key_junk, key_keep),
        "page": 0,
        "tight": (0, 100, 20, 120),
        "box": (0, 100, 20, 120),
        "rows": (100, 120),
        "fill": (255, 255, 255),
        "ring_frac": 0.9,
        "template": key_junk,
        "ground": "plain",
        "parent": 0,
    }
    spot_other: propose_lookup.Spot = {
        "id": 91,
        "kind": "spot",
        "variant": 1,
        "reps": (key_other,),
        "page": 0,
        "tight": (0, 200, 20, 220),
        "box": (0, 200, 20, 220),
        "rows": (200, 220),
        "fill": (255, 255, 255),
        "ring_frac": 0.9,
        "template": key_other,
        "ground": "plain",
        "parent": 0,
    }
    extras = propose_lookup.PageScanExtras((), (spot_mix, spot_other), ((90,), (91,)), {})
    d_rows = [
        _drow(1, "s1", "junk", found_by="spot"),
        _drow(2, "s1", "content", found_by="spot"),
        _drow(3, "s2", "junk", found_by="spot"),
    ]
    k_rows = [(1, "template", key_junk, None), (2, "template", key_keep, None), (3, "template", key_other, None)]
    dec = decision_store.Decisions.of_index(decision_store.index_of(d_rows, k_rows), "s1")
    judgements = propose_lookup.lookup_units(units, extras, dec)
    assert judgements[90].nature == "content"
    assert judgements[90].decision_id == 2
    assert 91 not in judgements


def _badge_fixture(tmp_path):
    plain_arr = np.full((1800, 1200, 3), 255, dtype=np.uint8)
    plain_arr[1600:1640, 900:1100] = (240, 20, 20)
    plain_arr[1608:1632, 920:960] = (30, 30, 200)
    plain_arr[1608:1632, 980:1040] = (20, 180, 20)
    plain_arr[1614:1626, 1050:1090] = (20, 20, 20)
    plain_path = tmp_path / "plain.png"
    Image.fromarray(plain_arr, "RGB").save(plain_path)

    logo_plain = propose_lookup.marks.measure_logo(0, Image.fromarray(plain_arr, "RGB"))
    assert logo_plain is not None
    png_b64 = logo_plain["template"].split("|", 1)[0]
    geom = json.dumps({"kind": "paint", "fill": [255, 255, 255], "shape": False, "infill": False})
    key_val = f"{png_b64}|1200"
    tpl = decision_store.parse_search_template(_drow(77, "s1", "junk", found_by="search", geometry=geom), key_val)
    lp_plain: canvas.CanvasPage = {"page": 0, "w": 1200, "h": 1800, "top": 0, "th": 1800, "path": str(plain_path)}
    ez = canvas.EndZones(1800, 0, (0,), (0,))
    cv_plain = canvas.Canvas(1200, 1800, (lp_plain,), ez, None, "pages", 1.5)
    units_plain = [
        _unit(0, "leaf", (0, 1800), _sig(0x1111_2222_3333_4444), page=0, members=[1]),
        _unit(1, "block", (1550, 1700), _sig(0xAAAA_5555_1111_2222), page=0, parent=0),
    ]
    return cv_plain, units_plain, tpl, geom, key_val


@budget(load="fs")
def test_plain_placement_suppresses_spot_and_art_does_not(tmp_path, monkeypatch):
    cv_plain, units_plain, tpl, _geom, _key_val = _badge_fixture(tmp_path)
    extras_plain = propose_lookup.scan_page_extras(cv_plain, units_plain, [tpl])
    assert any(p["ground"] == "plain" for p in extras_plain.placements)
    assert extras_plain.spots == ()

    # Split chapter still emits placements while skipping spots and text features.
    cv_split = canvas.Canvas(1200, 1800, cv_plain.pages, cv_plain.end_zones, canvas.Split(None), "pages", 1.5)
    extras_split = propose_lookup.scan_page_extras(cv_split, units_plain, [tpl])
    assert any(p["ground"] == "plain" for p in extras_split.placements)
    assert extras_split.spots == ()
    assert extras_split.text_features == {}

    # Art-skipped placement (ground="art") does NOT suppress the spot.
    real_find = badges.find

    def _find_as_art(rgb: np.ndarray, tpl_list: list[badges.Badge], modal_width: int) -> badges.Finds:
        found = real_find(rgb, tpl_list, modal_width)
        return badges.Finds(matches=[], skipped=[*found.matches, *found.skipped])

    monkeypatch.setattr(badges, "find", _find_as_art)
    extras_art = propose_lookup.scan_page_extras(cv_plain, units_plain, [tpl])
    monkeypatch.setattr(badges, "find", real_find)
    assert any(p["ground"] == "art" for p in extras_art.placements)
    assert len(extras_art.spots) == 1

    # Straddling unit (rows end before spot ends) yields parent=None (strict containment).
    units_straddle = [_unit(0, "leaf", (0, 1620), _sig(0x1111_2222_3333_4444), page=0, members=[])]
    extras_straddle = propose_lookup.scan_page_extras(cv_plain, units_straddle, [tpl])
    assert len(extras_straddle.placements) == 1
    assert extras_straddle.placements[0]["parent"] is None


@budget(load="fs")
def test_run_end_to_end(tmp_path):
    cv_plain, units_plain, _tpl, geom, key_val = _badge_fixture(tmp_path)
    d_rows = [_drow(77, "s1", "junk", found_by="search", geometry=geom)]
    k_rows = [(77, "template", key_val, None)]
    dec = decision_store.Decisions.of_index(decision_store.index_of(d_rows, k_rows), "s1")
    res = propose_lookup.run(cv_plain, units_plain, dec, propose_lookup.RunOptions(modal_width=1200))
    assert res.margined_leaves == {0: 1}
    assert len(res.extras.placements) == 1
    pid = res.extras.placements[0]["id"]
    assert res.judgements[pid].decision_id == 77
    assert res.parent_of[pid] == 1
    assert pid in res.members_of[1]


@budget(load="fs")
def test_collector_streaming_parity_single_decode_and_gray_mark_filter(tmp_path, monkeypatch):
    """Streaming PageExtrasCollector matches scan_page_extras, decodes each page once, and skips non-gray-mark."""
    cv_plain, _units_plain, tpl, _geom, _key_val = _badge_fixture(tmp_path)
    plain_p0 = tmp_path / "plain_001.png"
    Image.fromarray(np.full((1800, 1200, 3), 240, dtype=np.uint8), "RGB").save(plain_p0)
    paths = [str(plain_p0), cv_plain.pages[0]["path"]]
    names = ["000.png", "001.png"]
    sizes = [(1200, 1800), (1200, 1800)]

    for layout in ("pages", "strip"):
        open_calls = 0
        real_open = strip.open_page

        def count_open(p, _real=real_open):
            nonlocal open_calls
            open_calls += 1
            return _real(p)

        logo_pages: list[int] = []
        real_measure = marks.measure_logo

        def count_logo(page_idx, im, _pages=logo_pages, _real=real_measure):
            _pages.append(page_idx)
            return _real(page_idx, im)

        monkeypatch.setattr(strip, "open_page", count_open)
        monkeypatch.setattr(marks, "measure_logo", count_logo)

        collector = propose_lookup.PageExtrasCollector([tpl], gray_mark_pages=frozenset({1}))
        aspects = [1.5] if layout == "pages" else None
        cv = canvas.build_canvas(paths, names, sizes, layout=layout, aspects=aspects)
        open_calls = 0
        seg = segment.segment_canvas(cv, on_page=collector.on_page)
        streamed = collector.finish(seg.cv, seg.units, next_id=1_000_000)

        assert open_calls == 2, f"{layout}: expected 1 open_page per page, got {open_calls}"
        assert logo_pages == [1], f"{layout}: measure_logo must skip non-gray-mark page 0, got {logo_pages}"

        monkeypatch.setattr(strip, "open_page", real_open)
        monkeypatch.setattr(marks, "measure_logo", real_measure)
        standalone = propose_lookup.scan_page_extras(
            seg.cv, seg.units, [tpl], propose_lookup.ScanExtrasOptions(next_id=1_000_000)
        )
        assert streamed == standalone

        # Cached logos + text_features with no templates skips decode completely.
        decode_calls = 0

        def fail_open(p, _real=real_open):
            nonlocal decode_calls
            decode_calls += 1
            return _real(p)

        monkeypatch.setattr(strip, "open_page", fail_open)
        cached_extras = propose_lookup.scan_page_extras(
            seg.cv,
            seg.units,
            [],
            propose_lookup.ScanExtrasOptions(
                next_id=1_000_000,
                cached_logos=collector.logos,
                cached_text_features=collector.text_features,
            ),
        )
        assert decode_calls == 0
        assert cached_extras.text_features == standalone.text_features
        monkeypatch.setattr(strip, "open_page", real_open)
