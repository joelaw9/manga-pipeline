"""Unit tests for `manga_pipeline.junk.keys` (Phase 1.3: wording keys and lookup)."""

import pytest

from manga_pipeline.junk import keys

from tests.timing import budget


@budget(load="pure")
def test_normalize_wording_and_min_length_key():
    assert keys.normalize_wording("  Hello\t\nWORLD  ") == "hello world", "normalizes whitespace and case"
    assert keys.wording_key("  12345 78901 ") is None, "11 normalized chars is below WORDING_MIN_CHARS"
    assert keys.wording_key("  12345 789012 ") == "12345 789012", "12 normalized chars produces a key"


@budget(load="pure")
def test_normalize_height_scales_and_validates():
    assert keys.normalize_height(300, 1000) == 300, "1000 px canvas width is identity"
    assert keys.normalize_height(150, 500) == 300, "500 px canvas scales up 2x to 1000 px width"
    assert keys.normalize_height(1, 5000) == 1, "positive height clamps at minimum 1 row"
    with pytest.raises(ValueError, match="rows"):
        keys.normalize_height(0, 1000)
    with pytest.raises(ValueError, match="canvas_width"):
        keys.normalize_height(100, 0)


@budget(load="pure")
def test_exact_integer_length_bound_12_18_and_12_19():
    w12 = "abcdefghijkl"
    w18 = "abcdefghijkl123456"
    w19 = "abcdefghijkl1234567"
    assert keys.wording_ratio(w12, w18) == pytest.approx(0.8), "(12, 18) with full LCS is exactly 0.80"
    assert keys.wording_matches(w12, w18) is True, "(12, 18) must match at exact 0.80 boundary"
    assert keys.wording_matches(w12, w19) is False, "(12, 19) cannot reach 0.80"
    assert keys.wording_matches(w12, "short") is False, "strings shorter than 12 chars never match"


@budget(load="pure")
def test_height_within_share_and_validation():
    assert keys.height_within_share(200, 120) is True, "shorter unit always matches (missing line)"
    assert keys.height_within_share(200, 230) is True, "exactly +15% matches WORDING_HEIGHT_SHARE"
    assert keys.height_within_share(200, 231) is False, "over +15% fails height gate"
    with pytest.raises(ValueError, match="stored_height"):
        keys.height_within_share(0, 100)
    with pytest.raises(ValueError, match="unit_height"):
        keys.height_within_share(100, -1)
    with pytest.raises(ValueError, match="height share"):
        keys.height_within_share(100, 100, share=-0.01)
    with pytest.raises(ValueError, match="height share"):
        keys.height_within_share(100, 100, share=float("nan"))


@budget(load="pure")
def test_wording_matches_height_arg_pairing_and_gating():
    w = "join our discord server"
    with pytest.raises(ValueError, match="both be provided"):
        keys.wording_matches(w, w, stored_height=200)
    with pytest.raises(ValueError, match="both be provided"):
        keys.wording_matches(w, w, unit_height=200)
    assert keys.wording_matches(w, w, stored_height=200, unit_height=230) is True, "+15% passes"
    assert keys.wording_matches(w, w, stored_height=200, unit_height=231) is False, "+15.5% blocked"


@budget(load="pure")
def test_wording_index_matches_exhaustive_scan_and_tags_height():
    entries = [
        keys.WordingEntry(10, "abcdefghijkl", 200),  # len 12, exact match with 18-char query
        keys.WordingEntry(20, "abcdefghijkl123456", 100),  # len 18, exact match, height too short for 120 (+20%)
        keys.WordingEntry(30, "abcdefghijkl123456", 200),  # len 18, exact match, within height
        keys.WordingEntry(40, "abcdefghijkl1234567", 200),  # len 19, 18/19 -> 36/37 = 0.973
        keys.WordingEntry(50, "abcdefghijkl12345678901234567", 200),  # len 29 > floor(3*18/2)=27 -> miss
        keys.WordingEntry(60, "zzzzzzzzzzzzzzzzzz", 200),  # len 18, disjoint -> miss
        keys.WordingEntry(70, "abcdefghijkl123456789012345", 200),  # len 27 == max_len(18), 36/45 = 0.80
    ]
    index = keys.WordingIndex(entries)
    assert index.lookup("too short", 120) == [], "queries below min length return empty"

    queries = [
        ("abcdefghijkl", 120),
        ("abcdefghijkl123456", 120),
        ("abcdefghijkl1234567", 120),
        ("abcdefghijkl123456789012345", 220),
    ]
    for q, qh in queries:
        got = index.lookup(q, qh)
        expected = [
            keys.WordingMatch(
                e.decision_id,
                keys.wording_ratio(q, e.wording),
                keys.height_within_share(e.unit_height, qh),
            )
            for e in entries
            if keys.wording_matches(e.wording, q)
        ]
        expected.sort(key=lambda m: (-m.ratio, m.decision_id))
        assert got == expected, f"index must match exhaustive scan for query len {len(q)}"

    hits = index.lookup("abcdefghijkl123456", 120)
    by_id = {m.decision_id: m for m in hits}
    assert by_id[20].within_height is False, "entry 20 (stored 100 vs unit 120) flagged outside height share"
    assert by_id[30].within_height is True, "entry 30 (stored 200 vs unit 120) flagged within height share"
    assert by_id[10].within_height is True, "entry 10 (len 12 boundary) included"
    assert by_id[70].within_height is True, "entry 70 (len 27 boundary) included"
    assert 50 not in by_id, "entry 50 (len 29 > 27) excluded"

    with pytest.raises(ValueError, match="at least 12"):
        index.add(keys.WordingEntry(99, "short", 100))
    with pytest.raises(ValueError, match="unit_height"):
        index.add(keys.WordingEntry(99, "long enough wording", 0))
    with pytest.raises(ValueError, match="unit_height"):
        index.lookup("long enough wording", 0)
