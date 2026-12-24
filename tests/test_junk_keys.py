"""Unit tests for `manga_pipeline.junk.keys` (Phase 1.3: wording keys and lookup)."""

import pytest
from rapidfuzz.distance import Indel

from manga_pipeline.junk import keys

from tests.timing import budget


@budget(load="pure")
def test_wording_key_min_length_and_normalization():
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
    bool_rows = True
    with pytest.raises(ValueError, match="rows"):
        keys.normalize_height(bool_rows, 1000)
    with pytest.raises(ValueError, match="canvas_width"):
        keys.normalize_height(100, 0)


@budget(load="pure")
def test_exact_length_and_interior_edit_boundaries():
    w12 = "abcdefghijkl"
    w18 = "abcdefghijkl123456"
    w19 = "abcdefghijkl1234567"
    assert Indel.normalized_similarity(w12, w18) == pytest.approx(0.8), "(12, 18) with full LCS is exactly 0.80"
    assert keys.wording_matches(w12, w18) is True, "(12, 18) must match at exact 0.80 boundary"
    assert keys.wording_matches(w12, w19) is False, "(12, 19) cannot reach 0.80"
    assert keys.wording_matches(w12, "short") is False, "strings shorter than 12 chars never match"
    assert keys.wording_matches("short", w12) is False, "stored string shorter than 12 chars never matches"

    # Interior-edit boundaries: 15-char strings (total=30, max_dist=6): 3 subs (d=6 -> 0.80) vs 4 subs (d=8 -> 0.733).
    base15 = "abcdefghijklmno"
    sub3 = "abcXefgYijkZmno"
    sub4 = "aXcdefgYijkZmWo"
    assert keys.wording_matches(base15, sub3) is True, "3 substitutions on len 15 gives exact 0.80"
    assert keys.wording_matches(base15, sub4) is False, "4 substitutions on len 15 gives 0.733 < 0.80"
    # (12, 13) total=25, max_dist=5: 2 subs + 1 ins (d=5 -> 0.80).
    assert keys.wording_matches("abcdefghijkl", "abcXefgYijklZ") is True, "(12, 13) at d=5 gives exact 0.80"


@budget(load="pure")
def test_height_within_share_and_validation():
    assert keys.height_within_share(200, 174) is True, "200 <= 174 * 1.15 (200.1) passes symmetrically"
    assert keys.height_within_share(200, 173) is False, "200 > 173 * 1.15 (198.95) fails symmetrically"
    assert keys.height_within_share(3091, 68) is False, "3091 px mixed keep never matches 68 px banner"
    assert keys.height_within_share(200, 230) is True, "exactly +15% matches WORDING_HEIGHT_SHARE"
    assert keys.height_within_share(200, 231) is False, "over +15% fails height gate"
    assert keys.height_within_share(200, 200, share=0.0) is True, "zero share allows equal height"
    assert keys.height_within_share(200, 201, share=0.0) is False, "zero share rejects taller height"
    for bad in (-0.01, float("nan"), float("inf"), False):
        with pytest.raises(ValueError, match="height share"):
            keys.height_within_share(100, 100, share=bad)
    with pytest.raises(ValueError, match="stored_height"):
        keys.height_within_share(0, 100)
    with pytest.raises(ValueError, match="unit_height"):
        keys.height_within_share(100, -1)


@budget(load="pure")
def test_wording_matches_height_arg_pairing_and_custom_share():
    w = "join our discord server"
    with pytest.raises(ValueError, match="both be provided"):
        keys.wording_matches(w, w, stored_height=200)
    with pytest.raises(ValueError, match="both be provided"):
        keys.wording_matches(w, w, unit_height=200)
    with pytest.raises(ValueError, match="height share"):
        keys.wording_matches(w, w, height_share=-0.1)
    assert keys.wording_matches(w, w, stored_height=200, unit_height=230) is True, "+15% passes default share"
    assert keys.wording_matches(w, w, stored_height=200, unit_height=231) is False, "+15.5% blocked by default share"
    assert keys.wording_matches(w, w, stored_height=200, unit_height=240, height_share=0.2) is True, (
        "custom +20% passes"
    )


@budget(load="pure")
def test_wording_index_matches_independent_oracle_and_validates():
    # Insert decision 30 before 20 to verify (-ratio, decision_id) tie-breaking.
    entries = [
        keys.WordingEntry(10, "abcdefghijkl", 200),  # len 12, exact match with 18-char query
        keys.WordingEntry(30, "abcdefghijkl123456", 200),  # len 18, exact match, stored taller than 120 (+67%)
        keys.WordingEntry(20, "abcdefghijkl123456", 100),  # len 18, exact match, height too short for 120 (+20%)
        keys.WordingEntry(40, "abcdefghijkl1234567", 200),  # len 19, below min_len=20 for query len 30
        keys.WordingEntry(50, "abcdefghijkl12345678901234567", 200),  # len 29 > floor(3*18/2)=27 -> miss for 18
        keys.WordingEntry(60, "zzzzzzzzzzzzzzzzzz", 200),  # len 18, disjoint -> miss
        keys.WordingEntry(70, "abcdefghijkl123456789012345", 200),  # len 27 == max_len(18), 36/45 = 0.80
    ]
    index = keys.WordingIndex(entries)
    assert keys.WordingIndex().lookup("abcdefghijkl", 100) == [], "empty index returns no matches"
    assert index.lookup("too short", 120) == [], "queries below min length return empty"

    queries = [
        ("abcdefghijkl", 120),
        ("abcdefghijkl123456", 120),
        ("abcdefghijkl1234567", 120),
        ("abcdefghijkl123456789012345678", 220),  # len 30 -> min_len = 20 (excludes len 19 entry 40)
    ]
    for q, qh in queries:
        got = index.lookup(q, qh)
        # Independent oracle (does not call keys.wording_matches).
        expected = [
            keys.WordingMatch(
                e.decision_id,
                1.0 - Indel.distance(q, e.wording) / (len(q) + len(e.wording)),
                max(qh, e.unit_height) * 100 <= min(qh, e.unit_height) * 115,
            )
            for e in entries
            if 5 * Indel.distance(q, e.wording) <= len(q) + len(e.wording)
        ]
        expected.sort(key=lambda m: (-m.ratio, m.decision_id))
        assert got == expected, f"index must match independent oracle for query len {len(q)}"

    hits = index.lookup("abcdefghijkl123456", 120)
    assert [m.decision_id for m in hits[:2]] == [20, 30], "tied ratio must sort ascending by decision_id"
    by_id = {m.decision_id: m for m in hits}
    assert by_id[20].within_height is False, "entry 20 (stored 100 vs unit 120) flagged outside height share"
    assert by_id[30].within_height is False, "entry 30 (stored 200 vs unit 120) flagged outside height share"
    assert by_id[10].within_height is False, "entry 10 (len 12 boundary, stored 200 vs unit 120) included"
    assert by_id[70].within_height is False, "entry 70 (len 27 boundary, stored 200 vs unit 120) included"
    assert 50 not in by_id, "entry 50 (len 29 > 27) excluded"

    custom = keys.WordingIndex([keys.WordingEntry(1, "abcdefghijkl", 100)], height_share=0.25)
    assert custom.lookup("abcdefghijkl", 125)[0].within_height is True, "custom +25% share passes"
    assert custom.lookup("abcdefghijkl", 126)[0].within_height is False, "custom +26% share fails"
    assert custom.lookup("abcdefghijkl", 80)[0].within_height is True, "custom symmetric lower 80*1.25==100 passes"
    assert custom.lookup("abcdefghijkl", 79)[0].within_height is False, "custom symmetric lower 79*1.25<100 fails"

    for bad in (-0.1, float("nan"), float("inf"), False):
        with pytest.raises(ValueError, match="height share"):
            keys.WordingIndex(height_share=bad)
    with pytest.raises(ValueError, match="pre-normalized"):
        index.add(keys.WordingEntry(99, "Join  Our Server", 100))
    with pytest.raises(ValueError, match="pre-normalized"):
        index.lookup("Join  Our Server", 100)
    with pytest.raises(ValueError, match="at least 12"):
        index.add(keys.WordingEntry(99, "short", 100))
    with pytest.raises(ValueError, match="unit_height"):
        index.add(keys.WordingEntry(99, "long enough wording", 0))
    with pytest.raises(ValueError, match="unit_height"):
        index.lookup("long enough wording", 0)
