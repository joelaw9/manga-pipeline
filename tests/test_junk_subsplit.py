"""Unit tests for `manga_pipeline/junk/subsplit.py`."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from PIL import Image

from manga_pipeline.junk import (
    decision_store,
    junk_domains,
    ocr,
    propose,
    segment,
    staff_credits,
    subsplit,
)

from tests.timing import budget

WORDS: ocr.WordLists = {
    "keywords": [
        "discord",
        "join our",
        "support us",
        "clean*",
        "recruit*",
        "translat*",
        "typeset*",
        "upload*",
        ".com",
        ".org",
        ".net",
    ],
    "weak": [".com", ".org", ".net"],
    "paired": ["join our", "support us"],
    "suppress": ["all rights reserved", "tapas media", "crisis text line"],
}


def _textured(rng: np.random.Generator, h: int, w: int, seed_bias: int = 0) -> np.ndarray:
    del rng
    rows = np.arange(h, dtype=np.int32)[:, None]
    cols = np.arange(w, dtype=np.int32)[None, :]
    base = ((rows * 17 + cols * 7 + seed_bias * 23) % 140 + 50).astype(np.uint8)
    return np.stack([base, ((base.astype(np.int32) + 25) % 200).astype(np.uint8), base], axis=-1)


def _make_strip(tmp_path: Path, arr: np.ndarray, name: str = "001.png") -> segment.SegmentResult:
    p = tmp_path / name
    Image.fromarray(arr, "RGB").save(p, "PNG")
    h, w = arr.shape[:2]
    return segment.segment_chapter([p], [name], [(w, h)], layout="strip")


def _ev(
    text: str,
    unit_height: int,
    *,
    wording: str | None = None,
    domain_hit: bool = False,
    qr_junk: bool = False,
) -> propose.UnitEvidence:
    return propose.UnitEvidence(
        ocr_text=text,
        wording=wording,
        unit_height=unit_height,
        text_hits=(),
        domain_hit=domain_hit,
        qr_urls=(),
        qr_junk=qr_junk,
        clip_b64=None,
        semantic_hit=False,
        semantic_reasons=(),
        band_metrics=None,
    )


def _decisions(
    series_key: str = "s1",
    *,
    wordings: Sequence[tuple[str, str, int]] = (),
) -> decision_store.Decisions:
    rows: list[decision_store.DecisionRow] = []
    key_rows: list[tuple[int, str, str, int | None]] = []
    for i, (sk, wording, height) in enumerate(wordings, 1):
        rows.append(
            decision_store.DecisionRow(
                id=i,
                series_key=sk,
                nature="junk",
                determiner="human",
                subject=None,
                origin=None,
                tags=(),
                command=None,
                found_by=None,
                resolves=None,
                images=None,
                decided_at="2026-12-20T00:00:00Z",
                retired_by=None,
                superseded_by=None,
                active=True,
                geometry=None,
            )
        )
        key_rows.append((i, "wording", wording, height))
    return decision_store.Decisions.of_index(decision_store.index_of(rows, key_rows), series_key)


def _ctx(
    seg: segment.SegmentResult,
    ocr_lines_fn: subsplit.OcrLinesFn,
    *,
    decisions: decision_store.Decisions | None = None,
    staff_credits_fn: subsplit.StaffCreditsFn | None = None,
    words: ocr.WordLists = WORDS,
) -> subsplit.SubsplitContext:
    return subsplit.SubsplitContext(
        cv=seg.cv,
        canvas_seams=seg.canvas_seams,
        decisions=decisions or _decisions(),
        words=words,
        domains=junk_domains.PURE_JUNK_DOMAINS,
        ocr_lines_fn=ocr_lines_fn,
        staff_credits_fn=staff_credits_fn,
        render_cache={},
    )


@budget(load="pure")
def test_strong_non_dialogue_keywords_and_safe_url_matching():
    assert subsplit.strong_non_dialogue_keywords("Please clean this room", WORDS) == []
    assert subsplit.strong_non_dialogue_keywords("Join our discord today", WORDS) == ["discord"]
    assert subsplit.strong_non_dialogue_keywords("Join our party", WORDS) == []
    assert subsplit.strong_non_dialogue_keywords("visit example.org", WORDS) == []
    assert subsplit.strong_non_dialogue_keywords("discord tapas media", WORDS) == []

    # Subdomain-aware SAFE_URL_DOMAINS and @-email exclusion.
    assert subsplit.has_non_safe_url("comic.naver.com/webtoon/123") is False
    assert subsplit.has_non_safe_url("page.kakao.com/home") is False
    assert subsplit.has_non_safe_url("www.twitter.com/author") is False
    assert subsplit.has_non_safe_url("contact user@gmail.com") is False
    assert subsplit.has_non_safe_url("call 988lifeline.org") is False
    assert subsplit.has_non_safe_url("read at nightscans.org") is True
    assert subsplit.has_non_safe_url("sub.asuracomic.net/chapter") is True


@budget(load="fs")
def test_prefilter_and_no_seam_skip_with_zero_ocr_calls(tmp_path):
    rng = np.random.default_rng(1)
    arr = _textured(rng, 600, 1000)
    arr[200:220] = 255  # white gutter
    seg = _make_strip(tmp_path, arr)
    calls = 0

    def ocr_spy(_im: Image.Image) -> list[ocr.Line]:
        nonlocal calls
        calls += 1
        return []

    ctx = _ctx(seg, ocr_spy)
    for bad_ev in (
        _ev("discord all rights reserved", 600),
        _ev("clean translate recruit typeset upload", 600),
        _ev("user@gmail.com 988lifeline.org www.twitter.com comic.naver.com", 600),
        _ev("", 600),
    ):
        assert subsplit.find_subsplit(ctx, (0, 600), bad_ev) is None
    assert subsplit.find_subsplit(ctx, (0, 600), None) is None
    assert subsplit.find_subsplit(ctx, (0, 150), _ev("discord", 150)) is None
    assert calls == 0, "pre-filter rejections must not call ocr_lines_fn"

    # Qualifying text but no strong edge seam -> 0 OCR calls.
    solid = _textured(rng, 600, 1000)
    seg_no_seam = _make_strip(tmp_path, solid)
    assert subsplit.find_subsplit(_ctx(seg_no_seam, ocr_spy), (0, 600), _ev("join our discord", 600)) is None
    assert calls == 0, "units with no strong edge seam must not call ocr_lines_fn"


@budget(load="fs")
def test_top_and_bottom_gutter_and_break_border_splits(tmp_path):
    rng = np.random.default_rng(2)
    # Top gutter at [180, 204) -> split_row 192.
    arr_top = _textured(rng, 800, 1000)
    arr_top[180:204] = 255
    seg_top = _make_strip(tmp_path, arr_top)
    got_top = subsplit.find_subsplit(
        _ctx(seg_top, lambda _im: [(40, 80, "JOIN OUR DISCORD"), (300, 340, "Hello there")]),
        (0, 800),
        _ev("join our discord\nhello there", 800),
    )
    assert got_top == subsplit.SubsplitCandidate(192, "top", (0, 180), "strong_keyword", "gutter")

    # Bottom gutter at [596, 620) -> split_row 608.
    arr_bot = _textured(rng, 800, 1000)
    arr_bot[596:620] = 255
    seg_bot = _make_strip(tmp_path, arr_bot)
    got_bot = subsplit.find_subsplit(
        _ctx(seg_bot, lambda _im: [(400, 440, "Chapter ends"), (680, 720, "JOIN OUR DISCORD")]),
        (0, 800),
        _ev("chapter ends\njoin our discord", 800),
    )
    assert got_bot == subsplit.SubsplitCandidate(608, "bottom", (620, 800), "strong_keyword", "gutter")

    # Break + horizontal border (solid dark banner meeting solid bright panel at row 200).
    arr_bb = np.full((800, 1000, 3), 240, dtype=np.uint8)
    arr_bb[:200] = 20
    arr_bb[200:] = 230
    arr_bb[205:795, 50:950] = rng.integers(180, 240, size=(590, 900, 3), dtype=np.uint8)
    seg_bb = _make_strip(tmp_path, arr_bb)
    got_bb = subsplit.find_subsplit(
        _ctx(seg_bb, lambda _im: [(40, 90, "DISCORD"), (300, 340, "Story")]),
        (0, 800),
        _ev("discord\nstory", 800),
    )
    assert got_bb is not None
    assert (got_bb.split_row, got_bb.side, got_bb.seam_kind) == (200, "top", "break+border")


@budget(load="fs")
def test_banner_url_reproposability_and_gutter_pad_past_max_banner(tmp_path):
    rng = np.random.default_rng(3)
    # 1180 px banner + 30 px gutter [1180, 1210) inside a 2600 px strip (tests pad >= void_min).
    arr_pad = _textured(rng, 1300, 500)
    arr_pad[590:605] = 255
    seg_pad = _make_strip(tmp_path, arr_pad)
    got_pad = subsplit.find_subsplit(
        _ctx(seg_pad, lambda _im: [(50, 75, "DISCORD")]),
        (0, 1300),
        _ev("discord", 2600),
    )
    assert got_pad is not None
    assert got_pad.split_row == 597

    # 850 px weak-TLD banner (> MAX_WEAK_PX) rejected on banner check.
    arr_tall = _textured(rng, 1000, 500)
    arr_tall[425:438] = 255
    seg_tall = _make_strip(tmp_path, arr_tall)
    assert (
        subsplit.find_subsplit(
            _ctx(seg_tall, lambda _im: [(50, 75, "read at randomsite.org")]),
            (0, 1000),
            _ev("read at randomsite.org", 2000),
        )
        is None
    )

    # 200 px unlisted TLD (.to / .site) non-PURE_JUNK_DOMAINS rejected; listed weak TLD (.org) <= 800 px passes.
    arr_200 = _textured(rng, 450, 500)
    arr_200[100:113] = 255
    seg_200 = _make_strip(tmp_path, arr_200)
    assert (
        subsplit.find_subsplit(
            _ctx(seg_200, lambda _im: [(20, 40, "read at unknown.to")]),
            (0, 450),
            _ev("read at unknown.to", 900),
        )
        is None
    )
    assert (
        subsplit.find_subsplit(
            _ctx(seg_200, lambda _im: [(20, 40, "read at unknown.site")]),
            (0, 450),
            _ev("read at unknown.site", 900),
        )
        is None
    )
    got_org = subsplit.find_subsplit(
        _ctx(seg_200, lambda _im: [(20, 40, "read at randomsite.org")]),
        (0, 450),
        _ev("read at randomsite.org", 900),
    )
    assert got_org is not None
    assert (got_org.split_row, got_org.reason) == (106, "url_keyword")


@budget(load="fs")
def test_isolation_guards_ranking_known_wording_and_lazy_staff_credits(tmp_path):
    rng = np.random.default_rng(4)
    arr = _textured(rng, 450, 500)
    arr[75:87] = 255  # top seam 81 (norm 162)
    arr[175:187] = 255  # deeper seam 181 (norm 362)
    seg = _make_strip(tmp_path, arr)
    w_known = "read only at our scanlation site"
    dec = _decisions(wordings=[("s1", w_known, 340)])

    # Straddling line rejects seam 96 (and if only seam, returns None).
    arr_one = _textured(rng, 400, 500)
    arr_one[90:102] = 255
    seg_one = _make_strip(tmp_path, arr_one, "one.png")
    assert (
        subsplit.find_subsplit(
            _ctx(seg_one, lambda _im: [(50, 125, "DISCORD")]),
            (0, 400),
            _ev("discord", 800),
        )
        is None
    )

    # Remainder carrying known-junk wording (even at very different height -> NO tolerance) rejects seam.
    assert (
        subsplit.find_subsplit(
            _ctx(seg_one, lambda _im: [(20, 40, "DISCORD"), (200, 220, w_known)], decisions=dec),
            (0, 400),
            _ev(f"discord\n{w_known}", 800),
        )
        is None
    )

    # Known wording height preference picks seam 181 over seam 81 (closer to 340 px norm).
    # Lazy staff_credits_fn rejects seam 181 and falls back to seam 81.
    credit_calls: list[tuple[int, int]] = []

    def credit_guard(_cv, banner_rows: tuple[int, int], _cache):
        credit_calls.append(banner_rows)
        if banner_rows[1] > 100:
            return [staff_credits.CreditRun(0, 25, ("원작",))]
        return []

    got = subsplit.find_subsplit(
        _ctx(
            seg,
            lambda _im: [(20, 40, "DISCORD")],
            decisions=dec,
            staff_credits_fn=credit_guard,
        ),
        (0, 450),
        _ev("discord", 900, wording=w_known),
    )
    assert credit_calls == [(0, 175), (0, 75)]
    assert got is not None
    assert got.split_row == 81


@budget(load="fs")
def test_short_unit_single_ocr_call_and_body_zone_rejected_before_ocr(tmp_path):
    rng = np.random.default_rng(5)
    # Unit <= EDGE_OCR_PX (1400) with seams on both ends calls ocr_lines_fn ONCE.
    arr = _textured(rng, 1000, 1000)
    arr[200:224] = 255
    arr[776:800] = 255
    seg = _make_strip(tmp_path, arr)
    calls = 0

    def ocr_once(_im: Image.Image) -> list[ocr.Line]:
        nonlocal calls
        calls += 1
        return [(40, 80, "DISCORD"), (400, 440, "Story")]

    got = subsplit.find_subsplit(_ctx(seg, ocr_once), (0, 1000), _ev("discord\nstory", 1000))
    assert calls == 1
    assert got is not None
    assert got.side == "top"

    # Straddling end-zone strip where banner/remainder falls into zone == "body" -> rejected BEFORE OCR.
    # Use width=200 (1/5 scale -> 4000 px tall == 20000 px at WIDTH=1000; first_end=1600).
    tall_arr = _textured(rng, 4000, 200)
    tall_arr[1620:1625] = 255
    seg_tall = _make_strip(tmp_path, tall_arr)
    body_calls = 0

    def ocr_never(_im: Image.Image) -> list[ocr.Line]:
        nonlocal body_calls
        body_calls += 1
        return [(20, 30, "DISCORD")]

    # Scan [1500, 1800): first_end=1600, so seam at 1622 puts rem_rows [1625, 1800) in "body".
    assert subsplit.find_subsplit(_ctx(seg_tall, ocr_never), (1500, 1800), _ev("discord", 1500)) is None
    assert body_calls == 0, "seams producing body-zone banner or remainder must be rejected before OCR"
