"""Tests for `manga_pipeline.junk.propose_lookup` (Phase 3.3)."""

import json

import numpy as np
from PIL import Image

from manga_pipeline import images
from manga_pipeline.junk import badges, canvas, decision_store, propose_lookup, scan_store, segment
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
    return DecisionRow(
        id=did,
        series_key=series_key,
        nature=nature,
        determiner="claude",
        subject=None,
        origin=None,
        tags=(),
        command=None,
        found_by=found_by if isinstance(found_by, str) else None,
        resolves=None,
        images=None,
        decided_at="2026-12-20T00:00:00Z",
        written_by=None,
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
