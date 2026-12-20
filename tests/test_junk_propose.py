"""Tests for `manga_pipeline.junk.propose` (Phase 3.4)."""

import json

import numpy as np
from PIL import Image

from manga_pipeline import images
from manga_pipeline.junk import (
    auto_rules,
    canvas,
    decision_store,
    logo_units,
    ml_scorer,
    ocr,
    propose,
    scan_store,
    segment,
)
from manga_pipeline.junk.decision_store import DecisionRow

from tests.timing import budget

WORDS: ocr.WordLists = {
    "keywords": ["discord", "credit", "read at"],
    "weak": ["credit"],
    "paired": [],
    "suppress": ["official release"],
}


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
    raw_page = extra.get("page")
    page = raw_page if isinstance(raw_page, int) else 0
    zone: canvas.Zone = "last"
    raw_zone = extra.get("zone")
    if raw_zone in ("first", "last", "body"):
        zone = raw_zone
    parent = extra.get("parent")
    members = extra.get("members")
    page_end = extra.get("page_end")
    pe: segment.PageEnd | None = page_end if page_end in ("top", "bottom") else None
    raw_y0 = extra.get("y0")
    y0 = raw_y0 if isinstance(raw_y0, int) else 0
    raw_y1 = extra.get("y1")
    y1 = raw_y1 if isinstance(raw_y1, int) else rows[1] - rows[0]
    seams = extra.get("seams")
    return {
        "id": uid,
        "kind": kind,
        "rows": rows,
        "box": (0, rows[0], 1000, rows[1]),
        "pages": [{"page": page, "y0": y0, "y1": y1}],
        "zone": zone,
        "ground": "own",
        "signature": sig,
        "parent": parent if isinstance(parent, int) else None,
        "members": [int(m) for m in members] if isinstance(members, list) else [],
        "page_index": page if kind == "leaf" else None,
        "page_end": pe,
        "seams": list(seams) if isinstance(seams, list) else [],
    }


def _drow(did: int, series_key: str, nature: str, **extra: object) -> DecisionRow:
    determiner = extra.get("determiner")
    found_by = extra.get("found_by")
    geometry = extra.get("geometry")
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
        written_by=None,
        retired_by=None,
        superseded_by=None,
        active=True,
        geometry=geometry if isinstance(geometry, str) else None,
    )


def _blank_page(tmp_path, name: str, w: int = 1000, h: int = 1000, colour=(255, 255, 255)) -> str:
    arr = np.full((h, w, 3), colour, dtype=np.uint8)
    path = tmp_path / name
    Image.fromarray(arr, "RGB").save(path)
    return str(path)


def _canvas_from(path: str, w: int = 1000, h: int = 1000, *, layout: canvas.Layout = "strip") -> canvas.Canvas:
    lp: canvas.CanvasPage = {"page": 0, "w": w, "h": h, "top": 0, "th": h, "path": path}
    ez = canvas.EndZones(0, 0, (0,), (0,))
    return canvas.Canvas(w, h, (lp,), ez, None, layout, 1.0)


@budget(load="pure")
def test_auto_rules_public_helpers():
    assert auto_rules.matches_junk_domain("visit scans.example.com", ("example.com",))
    assert not auto_rules.matches_junk_domain("plain dialogue here", ("example.com",))
    assert auto_rules.qr_is_junk(["https://discord.gg/xyz"], ())
    assert not auto_rules.qr_is_junk(["https://example.org"], ("example.com",))


@budget(load="fs")
def test_cheap_reasons_near_recurring_credit_beside_and_parent_suppression(tmp_path):
    p = _blank_page(tmp_path, "c.png", 1000, 3000)
    cv = _canvas_from(p, 1000, 3000)

    sig_junk = _sig(0x1111_2222_3333_4444)
    sig_near = _sig(_flip_bits(0x1111_2222_3333_4444, 7))  # Hamming 7 <= own NEAR_THRESHOLD (8)
    sig_recur = _sig(0xAAAA_5555_1111_2222)
    sig_credit = _sig(0xBBBB_6666_2222_3333)
    sig_beside = _sig(0xCCCC_7777_3333_4444)
    sig_leaf = _sig(0xDDDD_8888_4444_5555)
    sig_child_undec = _sig(0xEEEE_9999_5555_6666)

    units = [
        _unit(0, "block", (100, 300), sig_junk, zone="last"),  # decided junk -> anchors credit_start=100
        _unit(1, "block", (320, 420), sig_beside, zone="last"),  # norm_h=100 < 200, gap=20 <= 80 -> beside_taken
        _unit(2, "block", (500, 700), sig_near, zone="body"),  # near + body
        _unit(3, "block", (800, 1000), sig_recur, zone="body"),  # recurring (>= 3 chapters)
        _unit(4, "block", (1100, 1300), sig_credit, zone="last"),  # after_credit_start
        # Multi-block leaf 5 has undecided proposed child 6 -> leaf 5 is suppressed.
        _unit(5, "leaf", (1400, 1900), sig_leaf, zone="last", members=[6, 7]),
        _unit(6, "block", (1450, 1650), sig_child_undec, zone="last", parent=5),
        _unit(7, "block", (1650, 1850), _sig(0xF1F1_2323_4545_6767), zone="last", parent=5),
    ]
    d_rows = [_drow(1, "s1", "junk")]
    k_rows = [(1, "signature", sig_junk, None)]
    dec = decision_store.Decisions.of_index(decision_store.index_of(d_rows, k_rows), "s1")
    s_idx = scan_store.SightingIndex(
        [("c1", "signature", sig_recur), ("c2", "signature", sig_recur), ("c3", "signature", sig_recur)]
    )
    opts = propose.ProposeOptions(
        words=WORDS,
        sightings=s_idx,
        taken_ranges=((100, 300),),
    )
    res = propose.run(cv, units, dec, opts)

    assert propose.REASON_BESIDE_TAKEN in res.proposals[1].reasons
    assert propose.REASON_NEAR in res.proposals[2].reasons
    assert propose.REASON_RECURRING in res.proposals[3].reasons
    assert propose.REASON_AFTER_CREDIT in res.proposals[4].reasons
    assert 6 in res.proposals
    assert 5 in res.suppressed_parents
    assert 5 not in res.proposals


@budget(load="fs")
def test_decision_3_4_a_ocr_skip_and_non_skip(tmp_path):
    p = _blank_page(tmp_path, "skip.png", 1000, 2000)
    cv = _canvas_from(p, 1000, 2000)

    sig_own_content = _sig(0x1212_3434_5656_7878)
    sig_own_junk = _sig(0x2323_4545_6767_8989)
    sig_ml_content = _sig(0x3434_5656_7878_9A9A)
    sig_agree_content = _sig(0x4545_6767_8989_ABAB)
    sig_body_pe = _sig(0x5656_7878_9A9A_BCBC)

    units = [
        _unit(0, "block", (0, 200), sig_own_content, zone="last"),  # SKIP (own non-ml content)
        _unit(1, "block", (200, 400), sig_own_junk, zone="last"),  # DO NOT skip (junk)
        _unit(2, "block", (400, 600), sig_ml_content, zone="last"),  # DO NOT skip (ml)
        _unit(3, "block", (600, 800), sig_agree_content, zone="last"),  # DO NOT skip (agreement)
        _unit(4, "block", (900, 1100), sig_body_pe, zone="body", page_end="bottom", y0=900, y1=1100),  # OCR body pe
    ]
    d_rows = [
        _drow(1, "s1", "content"),
        _drow(2, "s1", "junk"),
        _drow(3, "s1", "content", determiner="ml"),
        _drow(4, "s2", "content"),
        _drow(5, "s3", "content"),
    ]
    k_rows = [
        (1, "signature", sig_own_content, None),
        (2, "signature", sig_own_junk, None),
        (3, "signature", sig_ml_content, None),
        (4, "signature", sig_agree_content, None),
        (5, "signature", sig_agree_content, None),
    ]
    dec = decision_store.Decisions.of_index(decision_store.index_of(d_rows, k_rows), "s1")
    calls = 0

    def _ocr(_im: Image.Image) -> str:
        nonlocal calls
        calls += 1
        return "clean dialogue text"

    res = propose.run(cv, units, dec, propose.ProposeOptions(words=WORDS, ocr_fn=_ocr))
    assert res.skipped_ocr_ids == frozenset({0})
    assert calls == 4
    assert 4 in res.evidence
    assert res.evidence[4].band_metrics is not None


@budget(load="fs")
def test_recursive_masking_and_untrimmed_band_metrics(tmp_path):
    # Top 100 px dark band (junk child), bottom 200 px bright art, plus 1 junk corner placement.
    arr = np.full((1000, 1000, 3), 255, dtype=np.uint8)
    arr[0:100, :] = (255, 0, 0)  # junk child rows to be masked out
    arr[800:1000, :] = (20, 40, 200)  # bottom art rows for untrimmed page_end band_metrics
    arr[900:940, 800:960] = (240, 20, 20)
    arr[908:932, 820:860] = (30, 30, 200)
    arr[908:932, 880:940] = (20, 180, 20)
    arr[914:926, 945:955] = (20, 20, 20)
    path = tmp_path / "mask.png"
    Image.fromarray(arr, "RGB").save(path)
    cv = _canvas_from(str(path), 1000, 1000)

    logo = logo_units.measure(0, Image.fromarray(arr, "RGB"))
    png_b64 = ""
    tpl_geom = json.dumps({"kind": "paint", "fill": [255, 255, 255], "shape": False, "infill": False})
    if logo is not None:
        png_b64 = logo["template"].split("|", 1)[0]

    sig_leaf = _sig(0x1111_AAAA_2222_BBBB)
    sig_junk_child = _sig(0x3333_CCCC_4444_DDDD)
    sig_pe = _sig(0x5555_EEEE_6666_FFFF)
    units = [
        _unit(0, "leaf", (0, 500), sig_leaf, zone="last", members=[1]),
        _unit(1, "block", (0, 100), sig_junk_child, zone="last", parent=0),
        _unit(2, "block", (800, 950), sig_pe, zone="last", page_end="bottom", y0=800, y1=950),
    ]
    d_rows = [_drow(1, "s1", "junk")]
    k_rows = [(1, "signature", sig_junk_child, None)]
    if png_b64:
        d_rows.append(_drow(2, "s1", "junk", found_by="search", geometry=tpl_geom))
        k_rows.append((2, "template", f"{png_b64}|1000", None))
    dec = decision_store.Decisions.of_index(decision_store.index_of(d_rows, k_rows), "s1")

    seen_red: list[float] = []

    def _ocr(im: Image.Image) -> str:
        a = np.asarray(im)
        seen_red.append(float((a[..., 0] > 200).mean() - (a[..., 1] > 200).mean()))
        return "some credit line"

    res = propose.run(cv, units, dec, propose.ProposeOptions(words=WORDS, ocr_fn=_ocr))
    # First OCR call is leaf 0: red child rows [0, 100) must be masked to border fill (white -> diff ~0.0).
    assert abs(seen_red[0]) < 0.01
    # page_end block 2 carries untrimmed [800, 1000) band_metrics (includes bottom rows 950..1000).
    bm = res.evidence[2].band_metrics
    assert bm is not None
    assert 0.0 <= bm["plain_frac"] <= 1.0


@budget(load="fs")
def test_rapidocr_nul_raises_needs_human_and_clip_height_cap(tmp_path):
    p = _blank_page(tmp_path, "clip.png", 1000, 2000)
    cv = _canvas_from(p, 1000, 2000)

    # NUL byte raises NeedsHuman naming the unit.
    units_nul = [_unit(42, "block", (0, 200), _sig(0x1111_2222_3333_4444), zone="last")]
    dec_empty = decision_store.Decisions.of_index(decision_store.index_of([], []), "s1")
    try:
        propose.run(cv, units_nul, dec_empty, propose.ProposeOptions(words=WORDS, ocr_fn=lambda _im: "bad\x00text"))
        raised = False
    except propose.NeedsHumanError as exc:
        raised = "42" in str(exc)
    assert raised

    # CLIP eligibility boundary: block norm_h=1600 -> embedded; block norm_h=1601 -> skipped.
    units_clip = [
        _unit(10, "block", (0, 1600), _sig(0x2222_3333_4444_5555), zone="last"),
        _unit(11, "block", (0, 1601), _sig(0x3333_4444_5555_6666), zone="last"),
    ]
    embed_calls = 0

    def _embed(_im: Image.Image) -> np.ndarray:
        nonlocal embed_calls
        embed_calls += 1
        return np.ones(4, dtype=np.float32)

    def _sem(_emb: np.ndarray, _kind: str) -> ml_scorer.SemanticHit:
        return ml_scorer.SemanticHit(["knn"], [1], own_series=True)

    res = propose.run(
        cv,
        units_clip,
        dec_empty,
        propose.ProposeOptions(words=WORDS, embed_fn=_embed, semantic_fn=_sem),
    )
    assert embed_calls == 1
    assert res.evidence[10].semantic_hit is True
    assert propose.REASON_SEMANTIC in res.proposals[10].reasons
    assert res.evidence[11].clip_b64 is None


@budget(load="fs")
def test_wording_relookup_size_mismatch_and_sightings_exclusion(tmp_path):
    p = _blank_page(tmp_path, "word.png", 1000, 1000)
    cv = _canvas_from(p, 1000, 1000)
    wording = "translated by example scans team"
    sig_u0 = _sig(0xAAAA_BBBB_CCCC_DDDD)
    sig_u1 = _sig(0xBBBB_CCCC_DDDD_EEEE)
    sig_unsig = images.sig_to_str(((0,), 0.7))

    units = [
        _unit(0, "block", (0, 100), sig_u0, zone="last"),  # height 100 <= stored 100 * 1.15 -> wording lookup decides!
        _unit(1, "block", (100, 400), sig_u1, zone="last"),  # height 300 > 115 -> wording_size_mismatch reason!
        _unit(2, "block", (400, 500), sig_unsig, zone="last"),  # unsignable sig excluded from sightings
    ]
    d_rows = [_drow(1, "s1", "junk")]
    k_rows = [(1, "wording", wording, 100)]
    dec = decision_store.Decisions.of_index(decision_store.index_of(d_rows, k_rows), "s1")

    res = propose.run(
        cv,
        units,
        dec,
        propose.ProposeOptions(
            words=WORDS,
            ocr_fn=lambda _im: wording,
            unit_is_reserve=lambda u: u["id"] == 1,
        ),
    )
    assert res.lookup.judgements[0].nature == "junk"
    assert res.lookup.judgements[0].key_kind == "wording"
    assert 0 not in res.proposals
    assert propose.REASON_WORDING_SIZE in res.proposals[1].reasons
    emitted_sigs = {s.key_value for s in res.sightings if s.key_kind == "signature"}
    assert sig_u0 in emitted_sigs
    assert sig_u1 not in emitted_sigs  # reserve excluded
    assert sig_unsig not in emitted_sigs  # unsignable excluded


@budget(load="fs")
def test_art_page_end_filter_and_margined_leaf_lift(tmp_path):
    # High-contrast alternating rows produce seam_ink > 0.25 at both cut edges.
    arr = np.full((1800, 1200, 3), 255, dtype=np.uint8)
    arr[0:200, ::2] = (10, 10, 10)  # top page_end art band (seam_ink ~0.5)
    arr[1600:1800, ::2] = (10, 10, 10)  # bottom page_end art band (seam_ink ~0.5)
    path = tmp_path / "art_pe.png"
    Image.fromarray(arr, "RGB").save(path)
    cv = _canvas_from(str(path), 1200, 1800, layout="pages")

    sig_top = _sig(0x1111_AAAA_3333_CCCC)
    sig_bot = _sig(0x2222_BBBB_4444_DDDD)
    sig_near_ref = _sig(_flip_bits(0x1111_AAAA_3333_CCCC, 4))
    sig_m_leaf = _sig(0x3333_CCCC_5555_EEEE)
    sig_m_block = _sig(0x4444_DDDD_6666_FFFF)
    sig_multi_leaf = _sig(0x5555_EEEE_7777_0001)
    sig_multi_b1 = _sig(0x6666_FFFF_8888_0002)
    sig_multi_b2 = _sig(0x7777_0001_9999_0003)

    units = [
        # top page_end has near hit ONLY + art seam_ink > 0.25 -> filtered out
        _unit(0, "block", (0, 200), sig_top, zone="last", page_end="top", y0=0, y1=200),
        # bottom page_end has recurring >= 3 + art seam_ink > 0.25 -> kept with recurring only
        _unit(1, "block", (1600, 1800), sig_bot, zone="last", page_end="bottom", y0=1600, y1=1800),
        # Option A 1-block margined leaf (page_end=None): sole block reason lifts onto leaf (not suppressed)
        _unit(2, "leaf", (200, 700), sig_m_leaf, zone="last", page=0, members=[3]),
        _unit(3, "block", (220, 680), sig_m_block, zone="last", page=0, parent=2),
        # Multi-block leaf with 1 proposed undecided child -> leaf IS suppressed
        _unit(4, "leaf", (700, 1200), sig_multi_leaf, zone="last", page=0, members=[5, 6]),
        _unit(5, "block", (720, 950), sig_multi_b1, zone="last", page=0, parent=4),
        _unit(6, "block", (950, 1180), sig_multi_b2, zone="last", page=0, parent=4),
    ]
    d_rows = [_drow(1, "s1", "junk")]
    k_rows = [(1, "signature", sig_near_ref, None)]
    dec = decision_store.Decisions.of_index(decision_store.index_of(d_rows, k_rows), "s1")
    s_idx = scan_store.SightingIndex(
        [
            ("c1", "signature", sig_bot),
            ("c2", "signature", sig_bot),
            ("c3", "signature", sig_bot),
            ("c1", "signature", sig_m_block),
            ("c2", "signature", sig_m_block),
            ("c3", "signature", sig_m_block),
            ("c1", "signature", sig_multi_leaf),
            ("c2", "signature", sig_multi_leaf),
            ("c3", "signature", sig_multi_leaf),
            ("c1", "signature", sig_multi_b1),
            ("c2", "signature", sig_multi_b1),
            ("c3", "signature", sig_multi_b1),
        ]
    )
    res = propose.run(cv, units, dec, propose.ProposeOptions(words=WORDS, sightings=s_idx))
    assert 0 not in res.proposals
    assert res.proposals[1].reasons == (propose.REASON_RECURRING,)
    assert 2 in res.proposals
    assert 3 not in res.proposals
    assert 2 not in res.suppressed_parents
    assert 4 in res.suppressed_parents
    assert 4 not in res.proposals
    assert 5 in res.proposals


@budget(load="fs")
def test_default_taken_ranges_excludes_watermarks_and_sightings_scope(tmp_path):
    p = _blank_page(tmp_path, "scope.png", 1000, 3000)
    cv = _canvas_from(p, 1000, 3000)

    sig_wm = _sig(0x1111_2222_4444_8888)
    sig_near_wm = _sig(0x2222_4444_8888_1111)
    sig_end_unprop = _sig(0x3333_6666_CCCC_9999)
    sig_body_pe = _sig(0x4444_8888_1111_2222)
    sig_body_plain = _sig(0x5555_AAAA_3333_CCCC)

    units = [
        _unit(0, "block", (0, 200), sig_wm, zone="body"),
        _unit(1, "block", (1000, 1200), sig_wm, zone="last"),  # watermark (matches body block 0)
        _unit(2, "block", (1220, 1320), sig_near_wm, zone="last"),  # beside watermark -> NOT beside_taken
        _unit(3, "block", (2000, 2200), sig_end_unprop, zone="last"),  # undecided unproposed end-zone -> sighted
        _unit(4, "block", (400, 600), sig_body_pe, zone="body", page_end="top", y0=400, y1=600),  # body pe -> sighted
        _unit(5, "block", (600, 800), sig_body_plain, zone="body"),  # undecided unproposed body -> NOT sighted
    ]
    d_rows = [_drow(1, "s1", "junk")]
    k_rows = [(1, "signature", sig_wm, None)]
    dec = decision_store.Decisions.of_index(decision_store.index_of(d_rows, k_rows), "s1")
    res = propose.run(cv, units, dec, propose.ProposeOptions(words=WORDS))
    assert (1000, 1200) not in propose.default_taken_ranges(units, res.lookup)
    assert 2 not in res.proposals
    emitted_sigs = {s.key_value for s in res.sightings if s.key_kind == "signature"}
    assert sig_end_unprop in emitted_sigs
    assert sig_body_pe in emitted_sigs
    assert sig_body_plain not in emitted_sigs


@budget(load="fs")
def test_decided_junk_spot_is_masked_before_ocr(tmp_path):
    arr = np.full((1800, 1200, 3), 255, dtype=np.uint8)
    arr[1600:1640, 900:1100] = (240, 20, 20)
    arr[1608:1632, 920:960] = (30, 30, 200)
    arr[1608:1632, 980:1040] = (20, 180, 20)
    arr[1614:1626, 1050:1090] = (20, 20, 20)
    path = tmp_path / "spot_mask.png"
    Image.fromarray(arr, "RGB").save(path)
    cv = _canvas_from(str(path), 1200, 1800, layout="pages")

    logo = logo_units.measure(0, Image.fromarray(arr, "RGB"))
    assert logo is not None
    d_rows = [_drow(1, "s1", "junk", found_by="spot")]
    k_rows = [(1, "template", logo["template"], None)]
    dec = decision_store.Decisions.of_index(decision_store.index_of(d_rows, k_rows), "s1")
    units = [_unit(0, "leaf", (0, 1800), _sig(0x1234_ABCD_5678_EF01), zone="last", page=0)]

    red_seen: list[float] = []

    def _ocr(im: Image.Image) -> str:
        a = np.asarray(im)
        red_seen.append(float((a[..., 0] > 200).mean() - (a[..., 1] > 200).mean()))
        return "clean"

    propose.run(cv, units, dec, propose.ProposeOptions(words=WORDS, ocr_fn=_ocr))
    assert red_seen
    assert abs(red_seen[0]) < 0.001
