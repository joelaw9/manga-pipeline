"""Tests for `manga_pipeline.junk.propose`."""

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from manga_pipeline import images, strip
from manga_pipeline.junk import (
    auto_rules,
    canvas,
    decision_store,
    marks,
    ml_scorer,
    ocr,
    propose,
    propose_lookup,
    scan_store,
    segment,
)
from manga_pipeline.junk.decision_store import DecisionRow

from tests import pages as fx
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

    def _ocr(ims: Sequence[Image.Image]) -> Sequence[str]:
        nonlocal calls
        calls += len(ims)
        return ["clean dialogue text" for _ in ims]

    res = propose.run(cv, units, dec, propose.ProposeOptions(words=WORDS, ocr_fn=_ocr))
    assert res.skipped_ocr_ids == frozenset({0})
    assert calls == 4
    assert 4 in res.evidence
    assert res.evidence[4].band_metrics is not None


@budget(load="fs")
def test_recursive_masking_and_untrimmed_band_metrics(tmp_path):
    # White 1800x1200 page with a dark grayscale junk-child band and a compact bottom badge (GRAY_MARK).
    arr = np.full((1800, 1200, 3), 255, dtype=np.uint8)
    arr[0:100, :] = (20, 20, 20)  # grayscale junk child rows to be masked out
    arr[1600:1640, 900:1100] = (240, 20, 20)
    arr[1608:1632, 920:960] = (30, 30, 200)
    arr[1608:1632, 980:1040] = (20, 180, 20)
    arr[1614:1626, 1050:1090] = (20, 20, 20)
    path = tmp_path / "mask.png"
    Image.fromarray(arr, "RGB").save(path)
    cv = _canvas_from(str(path), 1200, 1800)

    logo = marks.measure_logo(0, Image.fromarray(arr, "RGB"))
    assert logo is not None, "patterned red badge must be detected by marks.measure_logo"
    png_b64 = logo["template"].split("|", 1)[0]
    tpl_geom = json.dumps({"kind": "paint", "fill": [255, 255, 255], "shape": False, "infill": False})

    sig_leaf = _sig(0x1111_AAAA_2222_BBBB)
    sig_junk_child = _sig(0x3333_CCCC_4444_DDDD)
    sig_pe = _sig(0x5555_EEEE_6666_FFFF)
    units = [
        _unit(0, "leaf", (0, 500), sig_leaf, zone="last", members=[1]),
        _unit(1, "block", (0, 100), sig_junk_child, zone="last", parent=0),
        _unit(2, "block", (1500, 1590), sig_pe, zone="last", page_end="bottom", y0=1500, y1=1590),
    ]
    d_rows = [_drow(1, "s1", "junk"), _drow(2, "s1", "junk", found_by="search", geometry=tpl_geom)]
    k_rows = [(1, "signature", sig_junk_child, None), (2, "template", f"{png_b64}|1200", None)]
    dec = decision_store.Decisions.of_index(decision_store.index_of(d_rows, k_rows), "s1")

    seen_dark: list[float] = []

    def _ocr(ims: Sequence[Image.Image]) -> Sequence[str]:
        for im in ims:
            a = np.asarray(im)
            seen_dark.append(float((a[:100].mean(axis=2) < 80).mean()))
        return ["some credit line" for _ in ims]

    res = propose.run(cv, units, dec, propose.ProposeOptions(words=WORDS, ocr_fn=_ocr))
    assert seen_dark[0] < 0.01, "junk child rows [0, 100) must be masked to border fill (white)"
    # Untrimmed [1500, 1800) includes the bottom patterned red badge (unlike trimmed [1500, 1590)).
    bm = res.evidence[2].band_metrics
    trimmed_bm = auto_rules.band_metrics(arr[1500:1590])
    assert bm is not None, "page_end block must record band_metrics"
    assert bm != trimmed_bm, "band_metrics must reflect untrimmed [1500, 1800) slice, not trimmed [1500, 1590)"
    # Search placement sighting must emit 32-hex template_id so SightingIndex accepts it.
    idx = scan_store.SightingIndex([("ch1", s.key_kind, s.key_value) for s in res.sightings])
    assert any(s.key_kind == "template" and len(s.key_value) == 32 for s in res.sightings)
    assert idx.count_template(res.lookup.extras.placements[0]["template_id"]) == 1


@budget(load="fs")
def test_rapidocr_nul_raises_needs_human_and_clip_height_cap(tmp_path):
    p = _blank_page(tmp_path, "clip.png", 1000, 2000)
    cv = _canvas_from(p, 1000, 2000)

    # NUL byte raises NeedsHuman naming the unit.
    units_nul = [_unit(42, "block", (0, 200), _sig(0x1111_2222_3333_4444), zone="last")]
    dec_empty = decision_store.Decisions.of_index(decision_store.index_of([], []), "s1")
    with pytest.raises(propose.NeedsHumanError, match="42"):
        propose.run(
            cv,
            units_nul,
            dec_empty,
            propose.ProposeOptions(words=WORDS, ocr_fn=lambda ims: ["bad\x00text" for _ in ims]),
        )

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
            ocr_fn=lambda ims: [wording for _ in ims],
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
@pytest.mark.parametrize(("rows_h", "read"), [(28, False), (30, True), (400, True), (402, False)])
def test_a_mid_chapter_block_is_read_from_15_to_200_px_at_1000_px_width(tmp_path, rows_h, read):
    cv = _canvas_from(_blank_page(tmp_path, "body.png", 2000, 1000), 2000, 1000)  # 2 rows are 1 px at ocr.WIDTH
    unit = _unit(0, "block", (100, 100 + rows_h), _sig(0xAAAA_BBBB_CCCC_DDDD), zone="body")
    dec = decision_store.Decisions.of_index(decision_store.index_of([], []), "s1")
    seen: list[int] = []

    def ocr_fn(ims: Sequence[Image.Image]) -> list[str]:
        seen.extend(im.height for im in ims)
        return ["a quiet day" for _ in ims]

    res = propose.run(cv, [unit], dec, propose.ProposeOptions(words=WORDS, ocr_fn=ocr_fn))
    assert bool(seen) is read, f"{rows_h // 2} px at 1000 px width: read={bool(seen)}"
    assert res.proposals == {}, "plain dialogue is read, never proposed"


@budget(load="fs")
def test_tall_content_wording_does_not_override_short_junk_banner(tmp_path):
    # A tall keep's mixed wording (h=3091) holds the text of a 68 px violetscans junk banner.
    p = _blank_page(tmp_path, "tall_keep.png", 1000, 1000)
    cv = _canvas_from(p, 1000, 1000)
    banner_text = "read at violetscans.org to support us"
    sig_banner = _sig(0x1111_AAAA_BBBB_CCCC)
    sig_undec = _sig(0x2222_BBBB_CCCC_DDDD)
    units = [
        _unit(0, "block", (0, 68), sig_banner, zone="last"),
        _unit(1, "block", (100, 168), sig_undec, zone="last"),
    ]
    d_rows = [_drow(85072, "s1", "content"), _drow(16838, "s1", "junk")]
    k_rows = [(85072, "wording", banner_text, 3091), (16838, "signature", sig_banner, None)]
    dec = decision_store.Decisions.of_index(decision_store.index_of(d_rows, k_rows), "s1")

    res = propose.run(
        cv, units, dec, propose.ProposeOptions(words=WORDS, ocr_fn=lambda ims: [banner_text for _ in ims])
    )
    assert res.lookup.judgements[0].nature == "junk", "3091 px content wording must not override 68 px junk banner"
    assert res.lookup.judgements[0].decision_id == 16838
    assert 1 in res.proposals
    assert propose.REASON_WORDING_SIZE in res.proposals[1].reasons, "undecided 68 px banner flags wording_size_mismatch"


@budget(load="fs")
def test_wording_size_mismatch_respects_agreement_and_unsure_rules(tmp_path):
    p = _blank_page(tmp_path, "wsm_agree.png", 1000, 1000)
    cv = _canvas_from(p, 1000, 1000)
    text_long = "support our translation group today"
    text_short = "to support team"  # 15 chars < WORDING_AGREE_MIN_LEN (16)
    u = _unit(0, "block", (0, 200), _sig(0x3333_CCCC_DDDD_EEEE), zone="last")
    opts_long = propose.ProposeOptions(words=WORDS, ocr_fn=lambda ims: [text_long for _ in ims])
    opts_short = propose.ProposeOptions(words=WORDS, ocr_fn=lambda ims: [text_short for _ in ims])

    # 1 other-series content at exact same height -> must NOT fire wording_size_mismatch
    dec_one_content = decision_store.Decisions.of_index(
        decision_store.index_of([_drow(1, "s2", "content")], [(1, "wording", text_long, 200)]), "s1"
    )
    assert 0 not in propose.run(cv, [u], dec_one_content, opts_long).proposals

    # 1 other-series junk at mismatched height -> must NOT fire wording_size_mismatch
    dec_one_junk = decision_store.Decisions.of_index(
        decision_store.index_of([_drow(2, "s2", "junk")], [(2, "wording", text_long, 600)]), "s1"
    )
    assert 0 not in propose.run(cv, [u], dec_one_junk, opts_long).proposals

    # 2 other-series disagreeing (junk + content) -> must NOT fire wording_size_mismatch
    dec_disagree = decision_store.Decisions.of_index(
        decision_store.index_of(
            [_drow(3, "s2", "junk"), _drow(4, "s3", "content")],
            [(3, "wording", text_long, 600), (4, "wording", text_long, 600)],
        ),
        "s1",
    )
    assert 0 not in propose.run(cv, [u], dec_disagree, opts_long).proposals

    # 2 other-series unanimous junk < 16 chars -> must NOT fire wording_size_mismatch
    dec_short = decision_store.Decisions.of_index(
        decision_store.index_of(
            [_drow(5, "s2", "junk"), _drow(6, "s3", "junk")],
            [(5, "wording", text_short, 600), (6, "wording", text_short, 600)],
        ),
        "s1",
    )
    assert 0 not in propose.run(cv, [u], dec_short, opts_short).proposals

    # 2 other-series unanimous junk >= 16 chars at mismatched height -> MUST fire wording_size_mismatch
    dec_agree = decision_store.Decisions.of_index(
        decision_store.index_of(
            [_drow(7, "s2", "junk"), _drow(8, "s3", "junk")],
            [(7, "wording", text_long, 600), (8, "wording", text_long, 600)],
        ),
        "s1",
    )
    res_agree = propose.run(cv, [u], dec_agree, opts_long)
    assert propose.REASON_WORDING_SIZE in res_agree.proposals[0].reasons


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
        # 1-block margined leaf (page_end=None): sole block reason lifts onto leaf (not suppressed)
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

    logo = marks.measure_logo(0, Image.fromarray(arr, "RGB"))
    assert logo is not None
    d_rows = [_drow(1, "s1", "junk", found_by="spot")]
    k_rows = [(1, "template", logo["template"], None)]
    dec = decision_store.Decisions.of_index(decision_store.index_of(d_rows, k_rows), "s1")
    units = [_unit(0, "leaf", (0, 1800), _sig(0x1234_ABCD_5678_EF01), zone="last", page=0)]

    red_seen: list[float] = []

    def _ocr(ims: Sequence[Image.Image]) -> Sequence[str]:
        out: list[str] = []
        for im in ims:
            a = np.asarray(im)
            red_seen.append(float((a[..., 0] > 200).mean() - (a[..., 1] > 200).mean()))
            out.append("clean")
        return out

    propose.run(cv, units, dec, propose.ProposeOptions(words=WORDS, ocr_fn=_ocr))
    assert red_seen, "leaf 0 must be OCR'd"
    assert abs(red_seen[0]) < 0.001, "decided junk spot must be masked before OCR"


@budget(load="fs")
def test_clean_gutter_band_and_mismatched_width_caches(tmp_path):
    # Native width 1200 != canvas width 1000 + clean gutter [150, 180) below top banner.
    arr = np.full((1800, 1200, 3), 255, dtype=np.uint8)
    arr[0:150, ::2] = (10, 10, 10)  # top banner ink ending at y=150
    # [150, 180) stays pure white gutter (30 px)
    arr[180:1800, ::3] = (40, 40, 180)  # story art below gutter
    path = tmp_path / "gutter.png"
    Image.fromarray(arr, "RGB").save(path)

    lp: canvas.CanvasPage = {"page": 0, "w": 1200, "h": 1800, "top": 0, "th": 1500, "path": str(path)}
    ez = canvas.EndZones(0, 0, (0,), (0,))
    cv = canvas.Canvas(1000, 1500, (lp,), ez, None, "pages", 1.5)
    sig_top = _sig(0x1111_2222_3333_7777)
    sig_near = _sig(_flip_bits(0x1111_2222_3333_7777, 7))  # Hamming 7 in [7, 8] -> near, not lookup
    units = [_unit(0, "block", (0, 125), sig_top, zone="last", page_end="top", y0=0, y1=150)]
    dec = decision_store.Decisions.of_index(
        decision_store.index_of([_drow(1, "s1", "junk")], [(1, "signature", sig_near, None)]), "s1"
    )
    ocr_widths: list[int] = []

    def _ocr(ims: Sequence[Image.Image]) -> Sequence[str]:
        ocr_widths.extend(im.width for im in ims)
        return ["banner" for _ in ims]

    res = propose.run(cv, units, dec, propose.ProposeOptions(words=WORDS, ocr_fn=_ocr))
    assert ocr_widths == [1000], "OCR image must stay at canvas width 1000"
    bm = res.evidence[0].band_metrics
    assert bm is not None
    assert bm["seam_ink"] == 0.0, "clean white gutter below top banner must yield seam_ink=0.0"
    assert 0 in res.proposals, "clean-gutter banner must NOT be filtered as art"


@budget(load="fs")
def test_wording_convergence_remasks_parent_and_clears_stale_credit_start(tmp_path):
    arr = np.full((1000, 1000, 3), 255, dtype=np.uint8)
    arr[0:100, :] = (255, 0, 0)  # child 1 becomes junk via wording
    path = tmp_path / "conv.png"
    Image.fromarray(arr, "RGB").save(path)
    cv = _canvas_from(str(path), 1000, 1000)

    junk_wording = "join our discord scanlation server"
    keep_wording = "official publisher story notice"
    sig_leaf = _sig(0x1010_2020_3030_5050)
    sig_child_junk = _sig(0x2020_3030_4040_6060)
    sig_anchor = _sig(0x3030_4040_5050_7070)
    sig_tail = _sig(0x4040_5050_6060_8080)

    units = [
        _unit(0, "leaf", (0, 500), sig_leaf, zone="last", members=[1]),
        _unit(1, "block", (0, 100), sig_child_junk, zone="last", parent=0),
        # Anchor 2 matches junk by sig, but own content wording overrides it -> credit_start becomes None!
        _unit(2, "block", (600, 700), sig_anchor, zone="last"),
        _unit(3, "block", (750, 900), sig_tail, zone="last"),
    ]
    d_rows = [_drow(1, "s1", "junk"), _drow(2, "s1", "junk"), _drow(3, "s1", "content")]
    k_rows = [(1, "wording", junk_wording, 100), (2, "signature", sig_anchor, None), (3, "wording", keep_wording, 100)]
    dec = decision_store.Decisions.of_index(decision_store.index_of(d_rows, k_rows), "s1")

    leaf_red_reads: list[float] = []

    def _ocr(ims: Sequence[Image.Image]) -> Sequence[str]:
        out: list[str] = []
        for im in ims:
            a = np.asarray(im)
            if im.height == 500:
                red = float((a[..., 0] > 200).mean() - (a[..., 1] > 200).mean())
                leaf_red_reads.append(red)
                out.append("discord" if red > 0.05 else "clean story")
            elif im.height == 100 and float(((a[..., 0] > 200) & (a[..., 1] < 50)).mean()) > 0.5:
                out.append(junk_wording)
            elif im.height == 100:
                out.append(keep_wording)
            else:
                out.append("normal dialogue")
        return out

    res = propose.run(cv, units, dec, propose.ProposeOptions(words=WORDS, ocr_fn=_ocr))
    assert len(leaf_red_reads) >= 2, "leaf 0 must be re-OCR'd after child 1 becomes junk via wording"
    assert abs(leaf_red_reads[-1]) < 0.01, "re-masked leaf 0 must mask child 1's red rows"
    assert propose.REASON_KEYWORD not in res.proposals[0].reasons, "leaf 0 must not inherit child 1's junk keyword"

    # Separate check: content wording overriding the sole junk anchor clears credit_start and stale after_credit_start.
    units_cs = [
        _unit(2, "block", (600, 700), sig_anchor, zone="last"),
        _unit(3, "block", (750, 900), sig_tail, zone="last"),
    ]
    res_cs = propose.run(cv, units_cs, dec, propose.ProposeOptions(words=WORDS, ocr_fn=_ocr))
    assert res_cs.lookup.repeating.credit_start is None, "content wording overriding junk anchor clears credit_start"
    assert 3 not in res_cs.proposals, "stale after_credit_start on unit 3 must be cleared"


@budget(load="fs")
def test_shape_outlier_lone_junction_and_last_page_plain_colour_3_pages(tmp_path):
    gray_p = _blank_page(tmp_path, "g.png", 1000, 1500, colour=(180, 180, 180))
    # Last page: mostly white with a small red colour accent -> end_text_page triggers on 3-page chapter.
    last_arr = np.full((1500, 1000, 3), 255, dtype=np.uint8)
    last_arr[100:250, 100:400] = (240, 20, 20)
    last_path = tmp_path / "last.png"
    Image.fromarray(last_arr, "RGB").save(last_path)

    pages: tuple[canvas.CanvasPage, ...] = (
        {"page": 0, "w": 1000, "h": 1500, "top": 0, "th": 1500, "path": gray_p},
        {"page": 1, "w": 1000, "h": 1500, "top": 1500, "th": 1500, "path": gray_p},
        {"page": 2, "w": 1000, "h": 1500, "top": 3000, "th": 1500, "path": str(last_path)},
    )
    ez = canvas.EndZones(1500, 1500, (0,), (1, 2))
    cv = canvas.Canvas(1000, 4500, pages, ez, None, "pages", 1.5)
    units = [
        _unit(0, "leaf", (0, 1500), _sig(0x1111_2222_3333_4444), zone="first", page=0),
        _unit(1, "leaf", (1500, 3000), _sig(0x2222_3333_4444_5555), zone="last", page=1),
        _unit(2, "leaf", (3000, 4500), _sig(0x3333_4444_5555_6666), zone="last", page=2),
    ]
    dec = decision_store.Decisions.of_index(decision_store.index_of([], []), "s1")
    res = propose.run(cv, units, dec, propose.ProposeOptions(words=WORDS))
    assert propose.REASON_LAST_PLAIN_COLOUR in res.proposals[2].reasons

    # Short page 0 adjacent to a block's lone_junction seam at row=1500 must NOT get shape_outlier.
    short_pages: tuple[canvas.CanvasPage, ...] = (
        {"page": 0, "w": 1000, "h": 600, "top": 0, "th": 600, "path": gray_p},
        {"page": 1, "w": 1000, "h": 1500, "top": 600, "th": 1500, "path": gray_p},
    )
    cv_short = canvas.Canvas(1000, 2100, short_pages, canvas.EndZones(600, 600, (0,), (1,)), None, "pages", 1.5)
    seam_lone = {"row": 600, "start": 600, "end": 600, "kinds": ("lone_junction",), "score": 0.0}
    units_short = [
        _unit(10, "leaf", (0, 600), _sig(0x4444_5555_6666_7777), zone="first", page=0),
        _unit(11, "block", (0, 2100), _sig(0x5555_6666_7777_8888), zone="first", page=0, seams=[seam_lone]),
    ]
    res_short = propose.run(cv_short, units_short, dec, propose.ProposeOptions(words=WORDS))
    assert 10 not in res_short.proposals, "lone_junction sliver short page must be excluded from shape_outlier"


@budget(load="fs")
def test_undecided_spot_receives_ocr_evidence(tmp_path):
    arr = np.full((1800, 1200, 3), 255, dtype=np.uint8)
    arr[1600:1640, 900:1100] = (240, 20, 20)
    arr[1608:1632, 920:960] = (30, 30, 200)
    arr[1608:1632, 980:1040] = (20, 180, 20)
    arr[1614:1626, 1050:1090] = (20, 20, 20)
    path = tmp_path / "spot_ev.png"
    Image.fromarray(arr, "RGB").save(path)
    cv = _canvas_from(str(path), 1200, 1800, layout="pages")
    units = [_unit(0, "leaf", (0, 1800), _sig(0x1234_ABCD_5678_EF01), zone="last", page=0)]
    dec = decision_store.Decisions.of_index(decision_store.index_of([], []), "s1")

    res = propose.run(
        cv, units, dec, propose.ProposeOptions(words=WORDS, ocr_fn=lambda ims: ["discord badge" for _ in ims])
    )
    assert len(res.lookup.extras.spots) == 1
    sid = res.lookup.extras.spots[0]["id"]
    assert sid in res.evidence, "undecided spot must receive OCR/QR evidence"
    assert res.evidence[sid].ocr_text == "discord badge"
    assert res.evidence[sid].clip_b64 is None, "spot must not run CLIP"
    idx = scan_store.SightingIndex([("ch1", s.key_kind, s.key_value) for s in res.sightings])
    assert idx.count_template(res.lookup.extras.spots[0]["template"]) == 1


@budget(load="fs")
def test_leaf_wording_agreement_does_not_mask_inherited_children(tmp_path):
    arr = np.full((1000, 1000, 3), 255, dtype=np.uint8)
    arr[0:200, :] = (255, 0, 0)  # child 1: inherits junk from leaf 0
    arr[300:500, :] = (0, 255, 0)  # child 2: own independent junk decision
    path = tmp_path / "self_mask.png"
    Image.fromarray(arr, "RGB").save(path)
    cv = _canvas_from(str(path), 1000, 1000, layout="pages")

    leaf_wording = "read this series on example scanlations"
    sig_leaf = _sig(0x1111_2222_3333_4444)
    sig_inherited = _sig(0x2222_3333_4444_5555)
    sig_own_junk = _sig(0x3333_4444_5555_6666)
    units = [
        _unit(0, "leaf", (0, 1000), sig_leaf, zone="last", page=0, members=[1, 2]),
        _unit(1, "block", (0, 200), sig_inherited, zone="last", page=0, parent=0),
        _unit(2, "block", (300, 500), sig_own_junk, zone="last", page=0, parent=0),
    ]
    # Two other series agree that `leaf_wording` is junk; own series marks child 2 junk directly.
    d_rows = [_drow(1, "other-a", "junk"), _drow(2, "other-b", "junk"), _drow(3, "s1", "junk")]
    k_rows = [
        (1, "wording", leaf_wording, 1000),
        (2, "wording", leaf_wording, 1000),
        (3, "signature", sig_own_junk, None),
    ]
    dec = decision_store.Decisions.of_index(decision_store.index_of(d_rows, k_rows), "s1")

    seen_red: list[float] = []
    seen_green: list[float] = []

    def _ocr(ims: Sequence[Image.Image]) -> Sequence[str]:
        out: list[str] = []
        for im in ims:
            if im.height == 1000:
                a = np.asarray(im)
                red = float(((a[..., 0] > 200) & (a[..., 1] < 50)).mean())
                green = float(((a[..., 1] > 200) & (a[..., 0] < 50)).mean())
                seen_red.append(red)
                seen_green.append(green)
                out.append(leaf_wording if red > 0.05 else "blank")
            else:
                out.append("child text")
        return out

    res = propose.run(cv, units, dec, propose.ProposeOptions(words=WORDS, ocr_fn=_ocr))
    assert res.lookup.judgements[0].nature == "junk"
    assert res.lookup.judgements[0].matched_by == "agreement"
    assert res.lookup.judgements[1].from_parent == 0
    assert res.lookup.judgements[2].matched_by == "own"
    assert res.evidence[0].masked_ids == frozenset({2}), "leaf must mask own junk child 2, not inherited child 1"
    assert seen_red, "leaf 0 must be OCR'd"
    assert all(r > 0.05 for r in seen_red), "inherited child 1 must never be masked out of leaf 0"
    assert seen_green, "leaf 0 must be OCR'd"
    assert all(g < 0.01 for g in seen_green), "own junk child 2 must stay masked out of leaf 0"


@budget(load="fs")
def test_retired_page_end_junk_in_prior_units_still_excludes_page_from_mid(tmp_path):
    """Retired `page_end` junk bands passed via `prior_units` keep excluding their page from `mid`."""
    p_norm = _blank_page(tmp_path, "n.png", 600, 852)
    p_tall = _blank_page(tmp_path, "t.png", 600, 1120)
    pages: list[canvas.CanvasPage] = []
    top = 0
    for i in range(8):
        h = 1120 if i == 3 else 852
        pages.append({"page": i, "w": 600, "h": h, "top": top, "th": h, "path": p_tall if i == 3 else p_norm})
        top += h
    ez = canvas.EndZones(2556, 4528, (0, 1, 2), (5, 6, 7))
    cv = canvas.Canvas(600, top, tuple(pages), ez, None, "pages", 1.4)
    dec = decision_store.Decisions.of_index(decision_store.index_of([], []), "s1")

    active_units: list[segment.Unit] = [
        _unit(i, "leaf", (pages[i]["top"], pages[i]["top"] + 852), _sig(100 + i), page=i) for i in (0, 1, 2, 5, 6, 7)
    ] + [
        _unit(
            10 + i,
            "block",
            (pages[i]["top"] + 1, pages[i]["top"] + 12),
            _sig(200 + i),
            page=i,
            page_end="top",
            y0=1,
            y1=12,
        )
        for i in (0, 1, 2, 4, 5, 6, 7)
    ]
    retired_band = _unit(
        99, "block", (pages[3]["top"], pages[3]["top"] + 240), _sig(999), page=3, page_end="top", y0=0, y1=240
    )
    retired_j = propose_lookup.Judgement(
        nature="junk", determiner="human", decision_id=1, key_kind="signature", matched_by="own"
    )

    without = propose.run(cv, active_units, dec, propose.ProposeOptions(words=WORDS, series_aspects=[1.4]))
    assert any("shape_outlier" in p.reasons for p in without.proposals.values()), (
        "without prior_units, uncropped tall page 3 alone becomes mid and flags normal edge pages"
    )

    with_prior = propose.run(
        cv,
        active_units,
        dec,
        propose.ProposeOptions(
            words=WORDS,
            series_aspects=[1.4],
            prior_units=(retired_band,),
            prior_judgements={99: retired_j},
        ),
    )
    assert not any("shape_outlier" in p.reasons for p in with_prior.proposals.values()), with_prior.proposals


@budget(load="fs")
def test_semantic_lookup_skips_decided_units_and_lifts_margined_leaf_metadata(tmp_path):
    """Post-convergence `semantic_fn` skips decided units and lifts cited/own_series/reasons onto margined leaves."""
    p = _blank_page(tmp_path, "sem_lift.png", 1000, 1200)
    cv = _canvas_from(p, 1000, 1200, layout="pages")
    sig_decided = _sig(0x1111_2222_3333_4444)
    sig_leaf = _sig(0x5555_6666_7777_8888)
    sig_block = _sig(0x9999_AAAA_BBBB_CCCC)

    units = [
        _unit(0, "block", (0, 200), sig_decided, zone="last", page=0),
        _unit(1, "leaf", (200, 700), sig_leaf, zone="last", page=0, members=[2]),
        _unit(2, "block", (220, 680), sig_block, zone="last", page=0, parent=1),
    ]
    dec = decision_store.Decisions.of_index(
        decision_store.index_of([_drow(10, "s1", "content")], [(10, "signature", sig_decided, None)]),
        "s1",
    )
    sem_seen: list[str] = []

    def _embed(_im: Image.Image) -> np.ndarray:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

    def _sem(_emb: np.ndarray, kind: str) -> ml_scorer.SemanticHit | None:
        sem_seen.append(kind)
        if kind == "block":
            return ml_scorer.SemanticHit(["CLIP similarity to decision 77 (s1)"], [77], own_series=True)
        return None

    res = propose.run(
        cv,
        units,
        dec,
        propose.ProposeOptions(words=WORDS, embed_fn=_embed, semantic_fn=_sem),
    )
    # 1 decided block skipped; only undecided leaf (1) and undecided sole child block (2) reach semantic_fn.
    assert sorted(sem_seen) == ["block", "leaf"]
    assert 0 not in res.proposals
    assert 1 in res.proposals
    assert 2 not in res.proposals
    assert propose.REASON_SEMANTIC in res.proposals[1].reasons
    leaf_ev = res.evidence[1]
    assert leaf_ev.semantic_hit is True
    assert leaf_ev.semantic_own_series is True
    assert leaf_ev.semantic_cited == (77,)
    assert leaf_ev.semantic_reasons == ("CLIP similarity to decision 77 (s1)",)


@budget(load="fs")
def test_semantic_lookup_resets_stale_fields_and_does_not_copy_block_evidence_to_leaf(tmp_path):
    """`propose.run` clears stale semantic flags on `sh is None` and never copies `blk_ev` onto missing `leaf_ev`."""
    arr = np.full((1200, 1000, 3), 255, dtype=np.uint8)
    arr[220:680, 100:900] = 40
    path = tmp_path / "no_poison.png"
    Image.fromarray(arr, "RGB").save(path)
    cv = _canvas_from(str(path), 1000, 1200, layout="pages")
    dec = decision_store.Decisions.of_index(decision_store.Index([], []), "s1")

    leaf = _unit(1, "leaf", (0, 1200), _sig(0x5555_6666_7777_8888), zone="body", page=0, members=[2])
    block = _unit(2, "block", (220, 680), _sig(0x9999_AAAA_BBBB_CCCC), zone="body", page=0, parent=1)
    emb_b64 = ml_scorer.encode_embedding(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32).astype(np.float16).tobytes())
    stale_ev = propose.UnitEvidence(
        ocr_text="",
        wording=None,
        unit_height=460,
        text_hits=(),
        domain_hit=False,
        qr_urls=(),
        qr_junk=False,
        clip_b64=emb_b64,
        semantic_hit=True,
        semantic_reasons=("old hit",),
        band_metrics=None,
        semantic_cited=(99,),
        semantic_own_series=True,
    )
    # 1. Stale semantic fields on cached evidence are cleared when semantic_fn returns None.
    res_clear = propose.run(
        cv,
        [leaf],
        dec,
        propose.ProposeOptions(words=WORDS, evidence_cache={1: stale_ev}, semantic_fn=lambda _emb, _kind: None),
    )
    assert res_clear.evidence[1].semantic_hit is False
    assert res_clear.evidence[1].semantic_reasons == ()
    assert res_clear.evidence[1].semantic_cited == ()
    assert res_clear.evidence[1].semantic_own_series is False

    # 2. Lifting REASON_SEMANTIC when body leaf has no evidence must not copy block evidence onto leaf_id.
    res_lift = propose.run(
        cv,
        [leaf, block],
        dec,
        propose.ProposeOptions(
            words=WORDS,
            series_aspects=[1.2],
            evidence_cache={2: stale_ev},
            semantic_fn=lambda _emb, kind: (
                ml_scorer.SemanticHit(["CLIP similarity to decision 99 (s1)"], [99], own_series=True)
                if kind == "block"
                else None
            ),
        ),
    )
    assert 1 in res_lift.proposals
    assert propose.REASON_SEMANTIC in res_lift.proposals[1].reasons
    assert 1 not in res_lift.evidence
    assert res_lift.evidence[2].semantic_own_series is True


@budget(load="fs")
def test_wording_convergence_multi_step_mask_swap_converges(tmp_path, monkeypatch):
    """A leaf/child mask swap that takes 3 rounds to settle exits on round 3 with no wasted pass."""
    arr = np.full((600, 1000, 3), 255, dtype=np.uint8)
    arr[100:250, :] = (0, 0, 255)  # child 1 (blue): matches own-series wording in round 1
    arr[350:500, :] = (255, 0, 0)  # child 2 (red, page_end bottom): starts as agreement junk
    path = tmp_path / "swap.png"
    Image.fromarray(arr, "RGB").save(path)
    cv = _canvas_from(str(path), 1000, 600)

    sig_leaf = _sig(0x1111_2222_3333_4444)
    sig_b = _sig(0x2222_3333_4444_5555)
    sig_a = _sig(0x3333_4444_5555_6666)
    leaf_wording = "enjoy exclusive translations on scanlator"
    child_b_wording = "visit scanlator site for more"

    units = [
        _unit(0, "leaf", (0, 500), sig_leaf, zone="first", members=[1, 2]),
        _unit(1, "block", (100, 250), sig_b, zone="first", parent=0, y0=100, y1=250),
        _unit(2, "block", (350, 500), sig_a, zone="first", parent=0, page_end="bottom", y0=350, y1=500),
    ]
    d_rows = [
        _drow(1, "s2", "junk"),
        _drow(2, "s3", "junk"),
        _drow(3, "s2", "junk"),
        _drow(10, "s1", "junk"),
        _drow(11, "s1", "junk"),
    ]
    k_rows = [
        (1, "signature", sig_leaf, None),
        (2, "signature", sig_leaf, None),
        (3, "signature", sig_a, None),
        (10, "wording", leaf_wording, 500),
        (11, "wording", child_b_wording, 150),
    ]
    dec = decision_store.Decisions.of_index(decision_store.index_of(d_rows, k_rows), "s1")

    leaf_states: list[tuple[bool, bool]] = []

    def _ocr(ims: Sequence[Image.Image]) -> Sequence[str]:
        out: list[str] = []
        for im in ims:
            a = np.asarray(im)
            if im.height == 500:
                has_blue = float(((a[..., 2] > 200) & (a[..., 0] < 50)).mean()) > 0.05
                has_red = float(((a[..., 0] > 200) & (a[..., 2] < 50)).mean()) > 0.05
                leaf_states.append((has_blue, has_red))
                # Only matches leaf_wording when child 1 (blue) is visible and child 2 (red) is masked.
                out.append(leaf_wording if has_blue and not has_red else "unmatched text")
            elif im.height == 150 and float(((a[..., 2] > 200) & (a[..., 0] < 50)).mean()) > 0.5:
                out.append(child_b_wording)
            else:
                out.append("other")
        return out

    real_lookup = propose_lookup.lookup_units
    lookup_calls = 0

    def _counting_lookup(*args, **kwargs):
        nonlocal lookup_calls
        lookup_calls += 1
        return real_lookup(*args, **kwargs)

    monkeypatch.setattr(propose_lookup, "lookup_units", _counting_lookup)
    res = propose.run(cv, units, dec, propose.ProposeOptions(words=WORDS, ocr_fn=_ocr))
    assert leaf_states == [(True, False), (False, True), (False, False)]
    # 1 initial lookup before the loop + 3 loop rounds (no wasted 4th confirmation pass).
    assert lookup_calls == 4
    assert res.evidence[0].masked_ids == frozenset({1, 2})
    assert res.lookup.judgements[0].matched_by == "agreement"
    assert res.lookup.judgements[1].decision_id == 11
    assert res.lookup.judgements[2].from_parent is None


@budget(load="fs")
def test_wording_convergence_oscillation_raises_non_convergence(tmp_path):
    """Genuine 2-state masking/wording oscillation stops with NonConvergenceError at MAX_CONVERGE_ROUNDS."""
    arr = np.full((500, 1000, 3), 255, dtype=np.uint8)
    arr[350:500, :] = (255, 0, 0)  # child 1 (red, page_end bottom): starts as agreement junk
    path = tmp_path / "osc.png"
    Image.fromarray(arr, "RGB").save(path)
    cv = _canvas_from(str(path), 1000, 500)

    sig_leaf = _sig(0x4444_5555_6666_7777)
    sig_child = _sig(0x5555_6666_7777_8888)
    leaf_wording = "scanlator promo banner text"

    units = [
        _unit(0, "leaf", (0, 500), sig_leaf, zone="first", members=[1]),
        _unit(1, "block", (350, 500), sig_child, zone="first", parent=0, page_end="bottom", y0=350, y1=500),
    ]
    d_rows = [
        _drow(1, "s2", "junk"),
        _drow(2, "s3", "junk"),
        _drow(3, "s2", "junk"),
        _drow(10, "s1", "junk"),
    ]
    k_rows = [
        (1, "signature", sig_leaf, None),
        (2, "signature", sig_leaf, None),
        (3, "signature", sig_child, None),
        (10, "wording", leaf_wording, 500),
    ]
    dec = decision_store.Decisions.of_index(decision_store.index_of(d_rows, k_rows), "s1")

    def _ocr(ims: Sequence[Image.Image]) -> Sequence[str]:
        out: list[str] = []
        for im in ims:
            a = np.asarray(im)
            if im.height == 500:
                has_red = float(((a[..., 0] > 200) & (a[..., 2] < 50)).mean()) > 0.05
                # Clean (child masked) matches own wording -> child inherits from_parent=0 -> unmasked -> loops.
                out.append("unmatched" if has_red else leaf_wording)
            else:
                out.append("other")
        return out

    with pytest.raises(propose.NonConvergenceError, match=str(propose.MAX_CONVERGE_ROUNDS)):
        propose.run(cv, units, dec, propose.ProposeOptions(words=WORDS, ocr_fn=_ocr))


# ---------------------------------------------------------------- end-page size & text rules


_AKUYAKU = [round(1723 / 1200, 3)]
_STORY = (1200, 1723)
_AK_CH8 = [_STORY] * 29 + [(1200, 1726), (2133, 1277)]
_AK_CH12 = [_STORY, (1200, 3418)] + [_STORY] * 29 + [(1200, 3181)]
_AK_CH16 = [(1080, 1503)] * 2 + [_STORY] * 23 + [(1080, 1551), (1080, 1536)]
_AK_CH17 = [(1200, 1855), (1200, 1706)] + [_STORY] * 36 + [(1200, 1855)]
_AK_CH22 = [(512, 728)] + [_STORY] * 32 + [(1200, 1855)]
_GG_CH13 = [
    (800, h)
    for h in (
        1161,
        1172,
        1199,
        1124,
        1144,
        1136,
        1169,
        1177,
        1202,
        1166,
        1205,
        1192,
        1186,
        1134,
        1173,
        1136,
        1182,
        1147,
        1193,
        1121,
        1147,
        1129,
        1187,
        1159,
        1177,
        1121,
        1154,
        1130,
        1184,
        1222,
        1191,
        1130,
    )
]
_TEXT_SIZE = (300, 426)


def _cands(sizes, aspects=_AKUYAKU, pages=None, banded=(), joined=()):
    page_names = pages or [f"{i:03d}.jpg" for i in range(1, len(sizes) + 1)]
    content = strip.content_indexes(page_names)
    position = {i: k for k, i in enumerate(content)}
    found = propose.page_candidates(
        [sizes[i] for i in content], aspects, {position[i] for i in banded}, {position[i] for i in joined}
    )
    return [(content[k] + 1, why) for k, why in found]


@budget(load="pure")
def test_page_candidates_size_rules_and_exclusions():
    """propose.page_candidates flags width/tall/short edge outliers while skipping spreads, banded, joined, covers."""
    assert _cands(_AK_CH16) == [(1, "width"), (2, "width"), (26, "width"), (27, "width")]
    assert _cands(_AK_CH17) == [(1, "tall"), (39, "tall")]
    assert _cands(_AK_CH22) == [(1, "width"), (34, "tall")]
    assert _cands(_AK_CH12, banded={1, 31}) == []
    assert _cands(_AK_CH12) == [(2, "tall"), (32, "tall")]
    assert _cands(_AK_CH8) == [(31, "width")]
    assert _cands([(728, 1032)] * 35 + [(1073, 598)], [round(1032 / 728, 3)]) == [(36, "width")]
    assert _cands([_STORY] * 29 + [(2400, 1723)]) == []
    assert _cands(_GG_CH13, aspects=[1.45]) == []

    base = [(800, 1000)] * 7
    assert _cands([*base, (800, 1025)], aspects=[1.25]) == []
    assert _cands([*base, (800, 975)], aspects=[1.25]) == []
    assert _cands([*base, (800, 1040)], aspects=[1.25]) == [(8, "tall")]
    assert _cands([*base, (800, 960)], aspects=[1.25]) == [(8, "short")]

    names_8 = [f"{i:03d}.jpg" for i in range(1, 9)]
    sizes_cov = [(700, 1000)] + [(1125, 1600)] * 6 + [(1125, 1500), (1125, 100)]
    assert _cands(sizes_cov, [1600 / 1125], ["000_cover.jpg", *names_8], joined={7, 8}) == []
    sizes_mid = [(1125, 1600)] * 4 + [(1125, 1500), (1125, 100)] + [(1125, 1600)] * 4 + [(1125, 900)]
    assert _cands(sizes_mid, [1600 / 1125], joined={4, 5}) == [(11, "short")]
    sizes_sliv = [(1350, 1920)] * 31 + [(1350, 877)]
    assert strip.slice_pairs(sizes_sliv) == [31]
    assert _cands(sizes_sliv, [round(1920 / 1350, 3)]) == [(32, "short")]
    assert _cands([(650, 924)] * 4, aspects=[1.332]) == []
    assert _cands([(900, 1350)], aspects=[1.332]) == [(1, "tall")]
    assert _cands([(700, 1000)], pages=["cover.jpg"]) == []


def _text_credits_page(size=_TEXT_SIZE):
    w, h = size
    a = np.full((h, w, 3), 255, np.uint8)
    for k, y in enumerate(range(h // 6, h - h // 6, h // 14)):
        a[y : y + h // 40, w // 8 + (k % 3) * w // 20 : w - w // 8] = 0
    a[h // 20 : h // 20 + w // 7, w // 2 - w // 14 : w // 2 + w // 14] = (220, 40, 160)
    return Image.fromarray(a)


def _gray_story_page(seed, size=_TEXT_SIZE):
    a = np.full((size[1], size[0]), 245, np.uint8)
    rng = np.random.default_rng(seed)
    for _ in range(4):
        x, y = int(rng.integers(0, size[0] - 120)), int(rng.integers(0, size[1] - 150))
        a[y : y + 150, x : x + 120] = int(rng.integers(90, 180))
    return Image.fromarray(a).convert("RGB")


@budget(load="pure")
def test_end_text_page_and_text_features():
    """propose.end_text_page matches plain colour credit pages closing gray chapters; text_features shares pixels."""
    tf = propose_lookup.text_features
    gray_tail = {7: tf(_gray_story_page(1)), 8: tf(_gray_story_page(2)), 9: tf(_text_credits_page())}
    assert propose.end_text_page([_TEXT_SIZE] * 10, gray_tail) == 9
    colour_tail = {7: tf(fx.blob(1, _TEXT_SIZE)), 8: tf(fx.blob(2, _TEXT_SIZE)), 9: tf(_text_credits_page())}
    assert propose.end_text_page([_TEXT_SIZE] * 10, colour_tail) is None
    assert propose.end_text_page([_TEXT_SIZE] * 9 + [(300, 520)], gray_tail) is None

    stamped = np.asarray(_gray_story_page(3).convert("RGB")).copy()
    stamped[20:40, 20:60] = (210, 30, 30)
    assert propose.end_text_page([_TEXT_SIZE] * 10, {**gray_tail, 9: tf(Image.fromarray(stamped))}) is None
    mono = _text_credits_page().convert("L").convert("RGB")
    assert propose.end_text_page([_TEXT_SIZE] * 10, {**gray_tail, 9: tf(mono)}) is None
    assert propose.end_text_page([_TEXT_SIZE], {0: tf(_text_credits_page())}) is None

    for fill, want in (
        ((128, 128, 128), {"plain": 0.875, "mid": 0.125, "chroma": 0.0}),
        ((255, 0, 0), {"plain": 0.875, "mid": 0.0, "chroma": 0.125}),
    ):
        a = np.full((400, 400, 3), 255, np.uint8)
        a[100:300, 150:250] = fill
        assert tf(Image.fromarray(a)) == pytest.approx(want)


@budget(load="fs")
def test_batched_ocr_single_call_spot_guard_and_errors(tmp_path):
    """ocr_fn runs once per round over needing units + spots, skips lp=None spots, and validates length/NUL."""
    arr = np.full((1800, 1200, 3), 255, dtype=np.uint8)
    arr[1600:1640, 900:1100] = (240, 20, 20)
    arr[1608:1632, 920:960] = (30, 30, 200)
    arr[1608:1632, 980:1040] = (20, 180, 20)
    arr[1614:1626, 1050:1090] = (20, 20, 20)
    path = tmp_path / "batch_ocr.png"
    Image.fromarray(arr, "RGB").save(path)
    cv = _canvas_from(str(path), 1200, 1800, layout="pages")
    dec = decision_store.Decisions.of_index(decision_store.index_of([], []), "s1")
    units = [
        _unit(0, "leaf", (0, 1800), _sig(0x1111_2222_3333_4444), zone="last", page=0),
        _unit(1, "block", (0, 200), _sig(0x2222_3333_4444_5555), zone="last", page=0),
    ]
    batch_sizes: list[int] = []

    def _batch_ocr(ims: Sequence[Image.Image]) -> Sequence[str]:
        batch_sizes.append(len(ims))
        return ["clean" for _ in ims]

    res = propose.run(cv, units, dec, propose.ProposeOptions(words=WORDS, ocr_fn=_batch_ocr))
    assert len(res.lookup.extras.spots) == 1
    spot_id = res.lookup.extras.spots[0]["id"]
    assert batch_sizes == [3], "2 needing units + 1 undecided spot must execute in 1 OCR batch"
    assert res.evidence[spot_id].ocr_text == "clean"

    # Spot with missing page (lp is None) gets empty UnitEvidence without entering the OCR batch.
    ghost_spot: propose_lookup.Spot = {
        **res.lookup.extras.spots[0],
        "id": 999_001,
        "page": 77,
    }
    ghost_extras = propose_lookup.PageScanExtras((), (ghost_spot,), ((999_001,),), {})
    ghost_batches: list[int] = []

    def _ghost_ocr(ims: Sequence[Image.Image]) -> Sequence[str]:
        ghost_batches.append(len(ims))
        return ["clean" for _ in ims]

    res_ghost = propose.run(
        cv,
        units,
        dec,
        propose.ProposeOptions(words=WORDS, ocr_fn=_ghost_ocr, precomputed_extras=ghost_extras),
    )
    assert ghost_batches == [2]
    assert res_ghost.evidence[999_001].ocr_text == ""
    assert res_ghost.evidence[999_001].unit_height == 1

    # Mismatched return length fails fast with ValueError.
    with pytest.raises(ValueError, match="ocr_fn returned"):
        propose.run(
            cv,
            units,
            dec,
            propose.ProposeOptions(words=WORDS, ocr_fn=lambda _ims: ["too few"]),
        )

    # NUL byte on a spot raises NeedsHumanError naming the exact spot id.
    with pytest.raises(propose.NeedsHumanError, match=f"spot {spot_id}"):
        propose.run(
            cv,
            units,
            dec,
            propose.ProposeOptions(words=WORDS, ocr_fn=lambda ims: ["ok", "ok", "bad\x00spot"][: len(ims)]),
        )


def _pages_cv(tmp_path: Path, page_sizes: Sequence[strip.Size], *, name: str = "pg") -> canvas.Canvas:
    """Build a pages Canvas from literal (w, h) sizes with 1 placeholder PNG per distinct size."""
    paths: dict[strip.Size, str] = {}
    pages: list[canvas.CanvasPage] = []
    top = 0
    for i, (w, h) in enumerate(page_sizes):
        if (w, h) not in paths:
            paths[w, h] = _blank_page(tmp_path, f"{name}_{w}x{h}.png", w, h)
        pages.append({"page": i, "w": w, "h": h, "top": top, "th": h, "path": paths[w, h]})
        top += h
    first_end = pages[min(2, len(pages) - 1)]["top"] + pages[min(2, len(pages) - 1)]["th"]
    last_start = pages[max(0, len(pages) - 3)]["top"]
    ez = canvas.EndZones(
        first_end,
        last_start,
        tuple(range(min(3, len(pages)))),
        tuple(range(max(0, len(pages) - 3), len(pages))),
    )
    return canvas.Canvas(page_sizes[0][0], top, tuple(pages), ez, None, "pages", 1.423)


@budget(load="fs", seconds=4)
def test_page_end_scope_subtracts_multi_block_taken_and_gap_interval(tmp_path):
    """Multi-block removed banners clamp [min_h, max_h] to target height; unremoved/empty/spread/margin behave."""
    sizes = [(800, 2479)] + [(800, 1138)] * 6 + [(800, 1138)]
    cv = _pages_cv(tmp_path, sizes, name="mb")
    dec = decision_store.Decisions.of_index(decision_store.index_of([], []), "s1")
    units = [
        _unit(i, "leaf", (cv.pages[i]["top"], cv.pages[i]["top"] + cv.pages[i]["th"]), _sig(10 + i), page=i)
        for i in (0, 1, 2, 5, 6, 7)
    ]
    blank = np.zeros(cv.height, dtype=bool)
    blank[0:142] = True
    blank[256:390] = True
    blank[472:569] = True
    blank[1305:1382] = True
    # Case 1: 3 top removed blocks [142:256, 390:472, 569:1305] + trailing blank 1305:1382
    # -> [min_h=1097, max_h=1174] overlaps allowed [1104, 1172] -> NO shape_outlier on leaf 0!
    taken_ok = ((142, 256), (390, 472), (569, 1305))
    res_ok = propose.run(
        cv,
        units,
        dec,
        propose.ProposeOptions(words=WORDS, blank_rows=blank, masked_taken=taken_ok, series_aspects=[1.423]),
    )
    assert 0 not in res_ok.proposals or "shape_outlier" not in res_ok.proposals[0].reasons, res_ok.proposals

    # Case 2: only first block [142:256] removed -> remaining height [2089, 2223] still >> 1172 -> shape_outlier!
    res_still_tall = propose.run(
        cv,
        units,
        dec,
        propose.ProposeOptions(words=WORDS, blank_rows=blank, masked_taken=((142, 256),), series_aspects=[1.423]),
    )
    assert 0 in res_still_tall.proposals
    assert "shape_outlier" in res_still_tall.proposals[0].reasons

    # Case 3: untouched top margin (leading blanks) with ONLY a bottom junk block must NOT eat the top margin.
    sizes_bot = [(800, 1400)] + [(800, 1138)] * 7
    cv_bot = _pages_cv(tmp_path, sizes_bot, name="bot")
    units_bot = [
        _unit(i, "leaf", (cv_bot.pages[i]["top"], cv_bot.pages[i]["top"] + cv_bot.pages[i]["th"]), _sig(20 + i), page=i)
        for i in (0, 1, 2, 5, 6, 7)
    ]
    blank_bot = np.zeros(cv_bot.height, dtype=bool)
    blank_bot[0:200] = True  # untouched top margin — MUST NOT be subtracted!
    res_bot = propose.run(
        cv_bot,
        units_bot,
        dec,
        propose.ProposeOptions(words=WORDS, blank_rows=blank_bot, masked_taken=((1300, 1400),), series_aspects=[1.423]),
    )
    assert 0 in res_bot.proposals
    assert "shape_outlier" in res_bot.proposals[0].reasons

    # Case 4: fully emptied undecided leaf (all non-blank rows removed) -> dropped, NOT flagged "short"!
    blank_empty = np.zeros(cv.height, dtype=bool)
    blank_empty[0:2479] = True
    blank_empty[100:200] = False
    res_empty = propose.run(
        cv,
        units,
        dec,
        propose.ProposeOptions(words=WORDS, blank_rows=blank_empty, masked_taken=((100, 200),), series_aspects=[1.423]),
    )
    assert 0 not in res_empty.proposals or "shape_outlier" not in res_empty.proposals[0].reasons, res_empty.proposals

    # Case 5: double-page spread (w=1600, modal_w=800) with top banner and large blank margin clamps to target_a / 2.
    sizes_sp = [(1600, 1500)] + [(800, 1138)] * 7
    cv_sp = _pages_cv(tmp_path, sizes_sp, name="sp")
    units_sp = [
        _unit(i, "leaf", (cv_sp.pages[i]["top"], cv_sp.pages[i]["top"] + cv_sp.pages[i]["th"]), _sig(30 + i), page=i)
        for i in (0, 1, 2, 5, 6, 7)
    ]
    blank_sp = np.zeros(cv_sp.height, dtype=bool)
    blank_sp[100:390] = True  # [min_h=1110, max_h=1400]; spread target is 1600 * 1.423 / 2 = 1138
    res_sp = propose.run(
        cv_sp,
        units_sp,
        dec,
        propose.ProposeOptions(words=WORDS, blank_rows=blank_sp, masked_taken=((0, 100),), series_aspects=[1.423]),
    )
    assert 0 not in res_sp.proposals or "shape_outlier" not in res_sp.proposals[0].reasons, res_sp.proposals


@budget(load="fs")
def test_page_end_scope_preserves_own_junk_leaf_not_self_collapsed_and_handles_no_leaf_middle_page(tmp_path):
    """Inherited junk child does not collapse its leaf; sole middle page without a leaf excludes own junk block."""
    # 7 pages: first=(0,1,2), sole mid=(3), last=(4,5,6). If page 3 leaks into mid, edge leaves (1138 px) turn short!
    sizes = [(800, 1400)] + [(800, 1138)] * 2 + [(800, 1400)] + [(800, 1138)] * 3
    cv = _pages_cv(tmp_path, sizes, name="noleaf")
    p3_top = cv.pages[3]["top"]
    # Leaf 0 is own-junk on tall page 0 (1400 px); child block 10 inherits from_parent=0.
    sig_leaf0 = _sig(0x3333_3333_3333_3333)
    sig_mid = _sig(0x5555_5555_5555_5555)
    leaf0 = _unit(0, "leaf", (0, 1400), sig_leaf0, zone="first", page=0)
    child10 = _unit(10, "block", (0, 1400), _sig(0x7777_7777_7777_7777), zone="first", page=0, parent=0)
    # Normal edge leaves 1, 2, 4, 5, 6; sole middle page 3 has NO leaf, only an own-decided junk block 30.
    other_leaves = [
        _unit(
            i,
            "leaf",
            (cv.pages[i]["top"], cv.pages[i]["top"] + cv.pages[i]["th"]),
            _sig(0x0F0F_0F0F_0F0F_0F0F ^ (0xFF << (8 * i))),
            page=i,
        )
        for i in (1, 2, 4, 5, 6)
    ]
    mid_junk = _unit(30, "block", (p3_top, p3_top + 260), sig_mid, zone="body", page=3)
    units = [leaf0, child10, *other_leaves, mid_junk]
    dec_row = DecisionRow(
        id=90,
        series_key="s1",
        nature="junk",
        determiner="human",
        subject=None,
        origin=None,
        tags=(),
        command=None,
        found_by=None,
        resolves=None,
        images=None,
        decided_at="2026-01-01T00:00:00Z",
        retired_by=None,
        superseded_by=None,
        active=True,
        geometry=None,
    )
    dec = decision_store.Decisions.of_index(
        decision_store.index_of([dec_row], [(90, "signature", sig_leaf0, None), (90, "signature", sig_mid, None)]),
        "s1",
    )
    opts = propose.ProposeOptions(words=WORDS, series_aspects=[1.423])
    res = propose.run(cv, units, dec, opts)
    # Page 3 excluded from sole mid -> normal edge leaves (1138 px) must NOT be flagged short!
    assert not any("shape_outlier" in p.reasons for p in res.proposals.values()), res.proposals
    assert 0 in res.lookup.judgements
    assert 30 in res.lookup.judgements
    _, scope = propose.page_end_scope(cv, units, res.lookup.judgements, opts)
    assert 0 not in scope.dropped
    assert scope.mid_exclude is not None
    assert 3 in scope.mid_exclude


@budget(load="fs")
def test_evidence_cache_default_masked_taken_misses_when_taken_non_empty(tmp_path):
    """Pass-1 cached UnitEvidence (default masked_taken=()) misses cache and re-masks when masked_taken overlaps."""
    arr = np.full((300, 200, 3), 255, dtype=np.uint8)
    arr[10:90, 10:190] = (220, 20, 20)
    arr[120:280, 10:190] = (20, 20, 20)
    path = tmp_path / "cache_taken.png"
    Image.fromarray(arr, "RGB").save(path)
    cv = _canvas_from(str(path), 200, 300, layout="pages")
    dec = decision_store.Decisions.of_index(decision_store.index_of([], []), "s1")
    units = [_unit(0, "leaf", (0, 300), _sig(400), zone="first", page=0)]
    stale_ev = propose.UnitEvidence(
        ocr_text="stale banner text",
        wording="stale banner text",
        unit_height=300,
        text_hits=("read at",),
        domain_hit=False,
        qr_urls=(),
        qr_junk=False,
        clip_b64=None,
        semantic_hit=False,
        semantic_reasons=(),
        band_metrics=None,
        masked_ids=frozenset(),
    )
    seen_red: list[float] = []

    def _ocr(ims: Sequence[Image.Image]) -> list[str]:
        for im in ims:
            rgb = np.asarray(im.convert("RGB"))[0:100, :]
            seen_red.append(float(((rgb[:, :, 0] > 180) & (rgb[:, :, 1] < 60)).mean()))
        return ["clean" for _ in ims]

    res = propose.run(
        cv,
        units,
        dec,
        propose.ProposeOptions(words=WORDS, ocr_fn=_ocr, evidence_cache={0: stale_ev}, masked_taken=((0, 100),)),
    )
    assert seen_red, "expected re-OCR with [0, 100) masked"
    assert all(r < 0.01 for r in seen_red), f"expected re-OCR with [0, 100) masked, got {seen_red}"
    assert res.evidence[0].masked_taken == ((0, 100),)
    assert res.evidence[0].ocr_text == "clean"


@budget(load="fs")
def test_prior_judgement_junk_unit_is_not_self_masked_by_masked_taken(tmp_path):
    """A junk unit known only via prior_judgements (no current lookup hit) is not self-masked by masked_taken."""
    arr = np.full((300, 200, 3), 255, dtype=np.uint8)
    arr[10:290, 10:190] = (220, 20, 20)
    path = tmp_path / "prior_junk.png"
    Image.fromarray(arr, "RGB").save(path)
    cv = _canvas_from(str(path), 200, 300, layout="pages")
    dec = decision_store.Decisions.of_index(decision_store.index_of([], []), "s1")
    units = [_unit(0, "leaf", (0, 300), _sig(401), zone="first", page=0)]
    prior_j = propose_lookup.Judgement(
        nature="junk",
        determiner="human",
        decision_id=999,
        key_kind="wording",
        matched_by="own",
    )
    stale_ev = propose.UnitEvidence(
        ocr_text="prior wording junk",
        wording="prior wording junk",
        unit_height=300,
        text_hits=(),
        domain_hit=False,
        qr_urls=(),
        qr_junk=False,
        clip_b64=None,
        semantic_hit=False,
        semantic_reasons=(),
        band_metrics=None,
        masked_ids=frozenset(),
        masked_taken=(),
    )
    ocr_calls = 0

    def _ocr(ims: Sequence[Image.Image]) -> list[str]:
        nonlocal ocr_calls
        ocr_calls += len(ims)
        return ["should not run" for _ in ims]

    res = propose.run(
        cv,
        units,
        dec,
        propose.ProposeOptions(
            words=WORDS,
            ocr_fn=_ocr,
            evidence_cache={0: stale_ev},
            masked_taken=((0, 300),),
            prior_judgements={0: prior_j},
        ),
    )
    assert ocr_calls == 0, "prior-judgements-only junk leaf must not be self-masked or re-OCR'd"
    assert res.evidence[0].masked_taken == ()


@budget(load="fs")
def test_subsplit_clean_remainders_suppresses_only_matching_rows_and_cj_near(tmp_path):
    """subsplit_clean_remainders suppresses member_of_proposed and contains-junk near only on matching rows."""
    p0 = tmp_path / "cj.png"
    Image.new("RGB", (200, 600), "white").save(p0)
    cv = _canvas_from(str(p0), 200, 600, layout="pages")

    sig_parent = "123456789abcdef0|0.7"
    sig_clean = "fedcba9876543210|0.7"
    sig_sibling = "00ff00ff00ff00ff|0.7"
    sig_junk_near = "ff00ff00ff00ff00|0.7"
    units = [
        _unit(0, "leaf", (0, 600), sig_parent, zone="first", page=0, members=(1, 2, 3)),
        _unit(1, "block", (0, 200), sig_clean, zone="first", page=0, parent=0),
        _unit(2, "block", (200, 400), sig_sibling, zone="first", page=0, parent=0),
        _unit(3, "block", (400, 600), sig_junk_near, zone="first", page=0, parent=0),
    ]
    dec_rows = [
        decision_store.DecisionRow(
            id=101,
            series_key="s1",
            nature="contains junk",
            determiner="human",
            subject=None,
            origin=None,
            tags=(),
            command=None,
            found_by=None,
            resolves=None,
            images=None,
            decided_at="2026-01-01T00:00:00Z",
            retired_by=None,
            superseded_by=None,
            active=True,
            geometry=None,
        ),
        decision_store.DecisionRow(
            id=102,
            series_key="s1",
            nature="contains junk",
            determiner="human",
            subject=None,
            origin=None,
            tags=(),
            command=None,
            found_by=None,
            resolves=None,
            images=None,
            decided_at="2026-01-01T00:00:00Z",
            retired_by=None,
            superseded_by=None,
            active=True,
            geometry=None,
        ),
        decision_store.DecisionRow(
            id=103,
            series_key="s1",
            nature="junk",
            determiner="human",
            subject=None,
            origin=None,
            tags=(),
            command=None,
            found_by=None,
            resolves=None,
            images=None,
            decided_at="2026-01-01T00:00:00Z",
            retired_by=None,
            superseded_by=None,
            active=True,
            geometry=None,
        ),
    ]

    # Flip 7 bits in the phash prefix (before '|') so it hits near (<=8) without matching lookup_units.
    def _flip_phash(sig_str: str) -> str:
        head, tail = sig_str.split("|", 1)
        val = int(head, 16) ^ 0x7F
        return f"{val:016x}|{tail}"

    sig_clean_near = _flip_phash(sig_clean)
    sig_junk_target = _flip_phash(sig_junk_near)
    dec = decision_store.Decisions.of_index(
        decision_store.index_of(
            dec_rows,
            [
                (101, "signature", sig_parent, None),
                (102, "signature", sig_clean_near, None),
                (103, "signature", sig_junk_target, None),
            ],
        ),
        "s1",
    )
    res = propose.run(
        cv,
        units,
        dec,
        propose.ProposeOptions(words=WORDS, subsplit_clean_remainders={(0, 200), (400, 600)}),
    )
    assert 1 not in res.proposals, "clean remainder suppresses member_of_proposed and contains-junk near"
    assert 2 in res.proposals
    assert propose.REASON_MEMBER_OF_PROPOSED in res.proposals[2].reasons
    assert 3 in res.proposals
    assert propose.REASON_NEAR in res.proposals[3].reasons, "junk near must NOT be suppressed"


@budget(load="fs", seconds=1.0)
def test_split_protected_proposes_scrubs_wording_lifts_margined_leaf_and_spares_page_end(tmp_path: Path):
    img = tmp_path / "p0.png"
    Image.new("RGB", (500, 1000), (200, 200, 200)).save(img, "PNG")
    img1 = tmp_path / "p1.png"
    Image.new("RGB", (500, 1000), (200, 200, 200)).save(img1, "PNG")
    cv = canvas.Canvas(
        width=500,
        height=2000,
        pages=(
            {"page": 0, "w": 500, "h": 1000, "top": 0, "th": 1000, "path": str(img)},
            {"page": 1, "w": 500, "h": 1000, "top": 1000, "th": 1000, "path": str(img1)},
        ),
        layout="pages",
        end_zones=canvas.EndZones(first_end=1000, last_start=1000, first_pages=(0,), last_pages=(1,)),
        split=None,
        page_shape=None,
    )
    leaf = _unit(0, "leaf", (0, 1000), _sig(11), members=[1])
    sole = _unit(1, "block", (100, 900), _sig(12), parent=0, y0=100, y1=900)
    pe_junk = _unit(2, "block", (1000, 1150), _sig(13), page=1, parent=None, page_end="top", y0=0, y1=150)
    pe_prot = _unit(3, "block", (1150, 1300), _sig(14), page=1, parent=None, page_end="top", y0=150, y1=300)
    pe_promo = _unit(4, "block", (1300, 1450), _sig(15), page=1, parent=None, page_end="top", y0=300, y1=450)
    pe_ctrl = _unit(5, "block", (1450, 1600), _sig(16), page=1, parent=None, page_end="top", y0=450, y1=600)
    pe_body_promo = _unit(
        6, "block", (1600, 1750), _sig(17), page=1, parent=None, zone="body", page_end="top", y0=600, y1=750
    )
    units = [leaf, sole, pe_junk, pe_prot, pe_promo, pe_ctrl, pe_body_promo]
    dec = decision_store.Decisions.of_index(
        decision_store.index_of(
            [_drow(501, "s1", "junk")],
            [(501, "wording", "asuracomic.net", 1600)],
        ),
        "s1",
    )

    def _pe_ev(text: str, *, semantic_hit: bool = False) -> propose.UnitEvidence:
        return propose.UnitEvidence(
            ocr_text=text,
            wording=None,
            unit_height=300,
            text_hits=(),
            domain_hit=False,
            qr_urls=(),
            qr_junk=False,
            clip_b64=None,
            semantic_hit=semantic_hit,
            semantic_reasons=(),
            band_metrics={"plain_frac": 0.2, "seam_ink": 0.9, "max_seam_ink": 0.9},
        )

    cached_ev = {
        1: propose.UnitEvidence(
            ocr_text="asuracomic.net",
            wording="asuracomic.net",
            unit_height=1600,
            text_hits=(),
            domain_hit=True,
            qr_urls=(),
            qr_junk=False,
            clip_b64=None,
            semantic_hit=False,
            semantic_reasons=(),
            band_metrics=None,
        ),
        2: _pe_ev("ordinary dialogue line"),
        3: _pe_ev("ordinary dialogue line"),
        4: _pe_ev("thanks for reading this chapter"),
        5: _pe_ev("ordinary dialogue line", semantic_hit=True),
        6: _pe_ev("thanks for reading this chapter", semantic_hit=True),
    }
    res = propose.run(
        cv,
        units,
        dec,
        propose.ProposeOptions(
            words=WORDS,
            evidence_cache=cached_ev,
            taken_ranges=((1450, 1450),),
            split_protected={(100, 900), (1150, 1300)},
            split_junk=[(1000, 1150)],
        ),
    )
    assert 1 in res.split_off_ids
    assert 0 in res.split_off_ids, "margined leaf inherits sole block's split_protected"
    assert res.evidence[1].wording is None, "stale cached wording must be scrubbed"
    assert 1 not in res.lookup.judgements, "stored junk wording must not auto-decide split_protected"
    assert 0 in res.proposals
    assert propose.REASON_KEYWORD in res.proposals[0].reasons
    assert 2 in res.proposals, "neutral page_end in split_junk must be spared"
    assert 3 in res.proposals, "neutral page_end in split_protected must be spared"
    assert 4 in res.proposals, "end-zone promo page_end must be spared"
    assert 5 not in res.proposals, "unguarded neutral art page_end must be filtered"
    assert 6 not in res.proposals, "body-zone promo art page_end must be filtered"


@budget(load="fs", seconds=1.0)
def test_promo_phrase_proposes_end_zone_unless_suppressed_or_body(tmp_path: Path):
    img = tmp_path / "p0.png"
    Image.new("RGB", (500, 1000), (200, 200, 200)).save(img, "PNG")
    cv = canvas.Canvas(
        width=500,
        height=1000,
        pages=({"page": 0, "w": 500, "h": 1000, "top": 0, "th": 1000, "path": str(img)},),
        layout="strip",
        end_zones=canvas.EndZones(first_end=300, last_start=700, first_pages=(0,), last_pages=(0,)),
        split=None,
        page_shape=None,
    )
    end_ok = _unit(0, "block", (0, 200), _sig(21), zone="first")
    end_sup = _unit(1, "block", (0, 200), _sig(22), zone="first")
    body_u = _unit(2, "block", (400, 600), _sig(23), zone="body")

    def _ev_for(text: str) -> propose.UnitEvidence:
        return propose.UnitEvidence(
            ocr_text=text,
            wording=None,
            unit_height=400,
            text_hits=(),
            domain_hit=False,
            qr_urls=(),
            qr_junk=False,
            clip_b64=None,
            semantic_hit=False,
            semantic_reasons=(),
            band_metrics=None,
        )

    res = propose.run(
        cv,
        [end_ok, end_sup, body_u],
        decision_store.Decisions.of_index(decision_store.Index([], []), "s1"),
        propose.ProposeOptions(
            words=WORDS,
            evidence_cache={
                0: _ev_for("THANKS FOR READING THIS CHAPTER\nONOURWEBSITE"),
                1: _ev_for("official release\nTHANKS FOR READING THIS CHAPTER"),
                2: _ev_for("THANKS FOR READING THIS CHAPTER\nONOURWEBSITE"),
            },
        ),
    )
    assert 0 in res.proposals
    assert propose.REASON_KEYWORD in res.proposals[0].reasons
    assert 1 not in res.proposals, "suppressed promo phrase must not propose"
    assert 2 not in res.proposals, "body-zone promo phrase must not propose"


@budget(load="pure")
def test_visit_to_read_promo_matches_domains_and_rejects_plain_words():
    for positive in (
        "visit asurascans.com to read",
        "visit fooscans.gg to read",
        "visit foomanga.to to read",
        propose.join_split_tlds("visit foomanga\n.net to read"),
        "visit asurascans com to read",
        "visit fooscans gg to read",
        "visit likemanga.in to read",
        "VISITLKEMANGALIOTOREAD",
        "VISITLIKEMANGAJINKTOREAD",
        "VISIT LIKEMANGALINK TO READ",
    ):
        assert propose.has_promo_phrase(positive), positive
    for benign in (
        "visit home to read",
        "visit the site to read",
        "visit kyoto to read",
        "visit studio to read",
        "visit planet to read",
        "revisit some to read",
        "visit home. to read",
    ):
        assert not propose.has_promo_phrase(benign), benign
