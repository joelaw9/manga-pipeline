"""Unit tests for `manga_pipeline/junk/subsplit.py`."""

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image

from manga_pipeline.junk import (
    canvas,
    decision_store,
    junk_domains,
    ocr,
    propose,
    seams,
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


def _textured(h: int, w: int, seed_bias: int = 0) -> np.ndarray:
    rows = np.arange(h, dtype=np.int32)[:, None]
    cols = np.arange(w, dtype=np.int32)[None, :]
    base = ((rows * 17 + cols * 7 + seed_bias * 23) % 140 + 50).astype(np.uint8)
    return np.stack([base, ((base.astype(np.int32) + 25) % 200).astype(np.uint8), base], axis=-1)


def _make_strip(
    tmp_path: Path, arr: np.ndarray, name: str = "001.png", *, layout: Literal["strip", "pages"] = "strip"
) -> segment.SegmentResult:
    p = tmp_path / name
    Image.fromarray(arr, "RGB").save(p, "PNG")
    h, w = arr.shape[:2]
    return segment.segment_chapter([p], [name], [(w, h)], layout=layout)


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
    arr = _textured(600, 1000)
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
    solid = _textured(600, 1000)
    seg_no_seam = _make_strip(tmp_path, solid)
    assert subsplit.find_subsplit(_ctx(seg_no_seam, ocr_spy), (0, 600), _ev("join our discord", 600)) is None
    assert calls == 0, "units with no strong edge seam must not call ocr_lines_fn"


@budget(load="fs")
def test_top_and_bottom_gutter_and_break_border_splits(tmp_path):
    rng = np.random.default_rng(2)
    # Top gutter at [180, 204) -> split_row 192.
    arr_top = _textured(800, 1000)
    arr_top[180:204] = 255
    seg_top = _make_strip(tmp_path, arr_top)
    got_top = subsplit.find_subsplit(
        _ctx(seg_top, lambda _im: [(40, 80, "JOIN OUR DISCORD"), (300, 340, "Hello there")]),
        (0, 800),
        _ev("join our discord\nhello there", 800),
    )
    assert got_top == subsplit.SubsplitCandidate(
        192, "top", (0, 180), "strong_keyword", "gutter", (204, 800), remainder_kind=None
    )

    # Bottom gutter at [596, 620) -> split_row 608.
    arr_bot = _textured(800, 1000)
    arr_bot[596:620] = 255
    seg_bot = _make_strip(tmp_path, arr_bot)
    got_bot = subsplit.find_subsplit(
        _ctx(seg_bot, lambda _im: [(400, 440, "Chapter ends"), (680, 720, "JOIN OUR DISCORD")]),
        (0, 800),
        _ev("chapter ends\njoin our discord", 800),
    )
    assert got_bot == subsplit.SubsplitCandidate(
        608, "bottom", (620, 800), "strong_keyword", "gutter", (0, 596), remainder_kind=None
    )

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
    # 1180 px banner + 30 px gutter [1180, 1210) inside a 2600 px strip (tests pad >= void_min).
    arr_pad = _textured(1300, 500)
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
    arr_tall = _textured(1000, 500)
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
    arr_200 = _textured(450, 500)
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
    arr = _textured(450, 500)
    arr[75:87] = 255  # top seam 81 (norm 162)
    arr[175:187] = 255  # deeper seam 181 (norm 362)
    seg = _make_strip(tmp_path, arr)
    w_known = "read only at our scanlation site"
    dec = _decisions(wordings=[("s1", w_known, 340)])

    # Straddling line rejects seam 96 (and if only seam, returns None).
    arr_one = _textured(400, 500)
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

    def credit_guard(_cv, targets: Sequence[tuple[int, int]], _cache):
        credit_calls.extend(targets)
        if targets[0][1] > 100:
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
    # Unit <= EDGE_OCR_PX (1400) with seams on both ends calls ocr_lines_fn ONCE.
    arr = _textured(1000, 1000)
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
    tall_arr = _textured(4000, 200)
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


@budget(load="fs")
def test_pages_prefilter_admits_weak_only_without_dialogue_keywords(tmp_path):
    """On pages, weak-only OCR hits pass prefilter while dialogue-only keywords remain rejected."""
    arr = _textured(1000, 1000)
    seg_pages = _make_strip(tmp_path, arr, "pages.png", layout="pages")
    seg_strip = _make_strip(tmp_path, arr, "strip.png", layout="strip")
    words_with_scans: ocr.WordLists = {
        **WORDS,
        "keywords": [*WORDS["keywords"], "*scans", "asura"],
        "weak": [*WORDS["weak"], "*scans"],
    }
    ctx_pages = _ctx(seg_pages, lambda _im: [], words=words_with_scans)
    ctx_strip = _ctx(seg_strip, lambda _im: [], words=words_with_scans)

    assert subsplit.passes_prefilter(ctx_pages, 1000, _ev("read at foo.com", 1000))[0] is True
    assert subsplit.passes_prefilter(ctx_pages, 1000, _ev("NightScans", 1000))[0] is True
    assert subsplit.passes_prefilter(ctx_pages, 1000, _ev("clean translate recruit typeset upload", 1000))[0] is False
    assert subsplit.passes_prefilter(ctx_strip, 1000, _ev("NightScans", 1000))[0] is False


@budget(load="fs")
def test_pages_stamp_only_banner_gates_on_height_and_plainness(tmp_path):
    """Textured 250px/350px corner-stamped panels are rejected (even under known_wording); plain <=250px splits."""
    words_stamp: ocr.WordLists = {
        **WORDS,
        "keywords": [*WORDS["keywords"], "*scans", "asura", "read on"],
        "weak": [*WORDS["weak"], "*scans"],
    }
    dec = _decisions(wordings=[("s1", "asuracomic.net", 220), ("s1", "asuracomic.net", 320)])

    # Textured 250 px panel with known_wording stamp -> rejected (plain_frac < 0.75).
    arr_250 = _textured(1000, 1000)
    arr_250[235:255] = 255
    seg_250 = _make_strip(tmp_path, arr_250, "t250.png", layout="pages")
    assert (
        subsplit.find_subsplit(
            _ctx(
                seg_250,
                lambda _im: [(40, 70, "asuracomic.net"), (400, 440, "Story")],
                decisions=dec,
                words=words_stamp,
            ),
            (0, 1000),
            _ev("asuracomic.net\nStory", 1000, wording="asuracomic.net"),
        )
        is None
    )

    # Textured 350 px panel with stamp -> rejected (> 250 px).
    arr_350 = _textured(1000, 1000)
    arr_350[335:355] = 255
    seg_350 = _make_strip(tmp_path, arr_350, "t350.png", layout="pages")
    assert (
        subsplit.find_subsplit(
            _ctx(
                seg_350,
                lambda _im: [(40, 70, "asuracomic.net"), (500, 540, "Story")],
                decisions=dec,
                words=words_stamp,
            ),
            (0, 1000),
            _ev("asuracomic.net\nStory", 1000, wording="asuracomic.net"),
        )
        is None
    )

    # Plain white 180 px stamp-only header (plain_frac >= 0.75) -> splits cleanly with remainder_kind="clean".
    arr_plain = _textured(1000, 1000)
    arr_plain[:180] = 255
    arr_plain[180:200] = 255
    arr_plain[180:184] = 30  # thin border line so gutter runs [184, 200)
    seg_plain = _make_strip(tmp_path, arr_plain, "plain.png", layout="pages")
    got = subsplit.find_subsplit(
        _ctx(
            seg_plain,
            lambda _im: [(60, 95, "LIKEMANGA.NET"), (450, 490, "Dialogue")],
            words=words_stamp,
        ),
        (0, 1000),
        _ev("LIKEMANGA.NET\nDialogue", 1000),
    )
    assert got is not None
    assert (got.side, got.reason, got.remainder_kind) == ("top", "url_keyword", "clean")


@budget(load="pure")
def test_split_compact_stamps_handles_dedup_interleaved_two_line_and_excludes_discord():
    """Tile duplicates dedup; 2-line stamp pairs past an interleaved bubble; discord banners stay non-stamp."""
    lines: list[ocr.Line] = [
        (20, 50, "READ ONLY AT"),
        (20, 50, "READ ONLY AT"),
        (28, 60, "Whoa, look out!"),
        (58, 90, "MADARASCANS.COM"),
        (120, 150, "Join discord.gg/abc123"),
    ]
    stamps, non_stamps = subsplit.split_compact_stamps(lines)
    assert [t for _, _, t in stamps] == ["READ ONLY AT", "MADARASCANS.COM"]
    assert [t for _, _, t in non_stamps] == ["Whoa, look out!", "Join discord.gg/abc123"]


@budget(load="fs")
def test_pages_remainder_outside_ocr_band_marks_remainder_not_clean(tmp_path):
    """A >1800 px page whose remainder extends past the read band gets remainder_kind=None."""
    arr = _textured(2200, 1000)
    arr[400:424] = 255
    seg = _make_strip(tmp_path, arr, "tall.png", layout="pages")
    got = subsplit.find_subsplit(
        _ctx(
            seg,
            lambda _im: [(100, 150, "JOIN OUR DISCORD"), (900, 940, "Hello")],
        ),
        (0, 2200),
        _ev("join our discord\nhello", 2200),
    )
    assert got is not None
    assert (got.side, got.split_row, got.remainder_rows, got.remainder_kind) == ("top", 412, (424, 2200), None)


@budget(load="fs")
def test_pages_high_banner_share_splits_on_pages_and_is_rejected_on_strip(tmp_path):
    """0.843 share / 1450 norm-px card splits on pages and is rejected on strip."""
    # Scale at width=500 -> height=860 (1720 norm-px), gutter [725, 737) (1450 norm-px banner).
    arr_big = _textured(860, 500)
    arr_big[725:737] = 255
    seg_pages_big = _make_strip(tmp_path, arr_big, "big_p.png", layout="pages")
    seg_strip_big = _make_strip(tmp_path, arr_big, "big_s.png", layout="strip")
    ev_big = _ev("join our discord", 1720)
    got_p = subsplit.find_subsplit(
        _ctx(seg_pages_big, lambda _im: [(100, 130, "JOIN OUR DISCORD"), (775, 800, "Story")]),
        (0, 860),
        ev_big,
    )
    assert got_p is not None
    assert got_p.side == "top"
    assert (
        subsplit.find_subsplit(
            _ctx(seg_strip_big, lambda _im: [(100, 130, "JOIN OUR DISCORD"), (775, 800, "Story")]),
            (0, 860),
            ev_big,
        )
        is None
    )


@budget(load="fs")
def test_pages_pure_border_seam_and_strict_gutter_edge_exclusion(tmp_path, monkeypatch):
    """Pure border (>=0.60) and gutter-edge break+border are accepted on pages and rejected on strip."""
    arr_bd = _textured(500, 500)
    seg_pages_bd = _make_strip(tmp_path, arr_bd, "bd_p.png", layout="pages")
    seg_strip_bd = _make_strip(tmp_path, arr_bd, "bd_s.png", layout="strip")
    pure_border: list[seams.Seam] = [{"row": 130, "start": 130, "end": 130, "kinds": ("border",), "score": 0.62}]
    monkeypatch.setattr(seams, "interior_seams", lambda *_args, **_kwargs: pure_border)
    got_bd = subsplit.find_subsplit(
        _ctx(seg_pages_bd, lambda _im: [(40, 65, "JOIN OUR DISCORD"), (250, 270, "Story")]),
        (0, 500),
        _ev("join our discord\nstory", 1000),
    )
    assert got_bd is not None
    assert (got_bd.split_row, got_bd.seam_kind) == (130, "border")
    assert (
        subsplit.find_subsplit(
            _ctx(seg_strip_bd, lambda _im: [(40, 65, "JOIN OUR DISCORD"), (250, 270, "Story")]),
            (0, 500),
            _ev("join our discord\nstory", 1000),
        )
        is None
    )

    # Break+border at exact gutter edge row==ge (130): kept on pages (strict interior), suppressed on strip (inclusive).
    edge_seams: list[seams.Seam] = [
        {"row": 124, "start": 118, "end": 130, "kinds": ("gutter",), "score": 12.0},
        {"row": 130, "start": 130, "end": 130, "kinds": ("break", "border"), "score": 5.0},
    ]
    monkeypatch.setattr(seams, "interior_seams", lambda *_args, **_kwargs: edge_seams)

    # Banner credit guard rejects the gutter's (0, 118) banner so only the row-130 break+border survives on pages.
    def only_edge_credit(_cv, br, _c):
        return [staff_credits.CreditRun(0, 10, ("원작",))] if br[0][1] == 118 else []

    got_edge = subsplit.find_subsplit(
        _ctx(
            seg_pages_bd,
            lambda _im: [(40, 65, "JOIN OUR DISCORD"), (250, 270, "Story")],
            staff_credits_fn=only_edge_credit,
        ),
        (0, 500),
        _ev("join our discord\nstory", 1000),
    )
    assert got_edge is not None
    assert (got_edge.split_row, got_edge.seam_kind) == (130, "break+border")
    assert (
        subsplit.find_subsplit(
            _ctx(
                seg_strip_bd,
                lambda _im: [(40, 65, "JOIN OUR DISCORD"), (250, 270, "Story")],
                staff_credits_fn=only_edge_credit,
            ),
            (0, 500),
            _ev("join our discord\nstory", 1000),
        )
        is None
    )


@budget(load="fs")
def test_pages_blank_remainder_rejected_and_gutter_straddle_pad(tmp_path):
    """Blank remainder (plain_frac >= 0.94) is rejected on pages; RapidOCR box grazing gutter edge still splits."""
    # Blank white remainder below a top card -> rejected.
    arr_blank = np.full((1000, 1000, 3), 255, dtype=np.uint8)
    arr_blank[:260] = 30
    arr_blank[260:284] = 255
    seg_blank = _make_strip(tmp_path, arr_blank, "blank.png", layout="pages")
    assert (
        subsplit.find_subsplit(
            _ctx(seg_blank, lambda _im: [(80, 120, "JOIN OUR DISCORD")]),
            (0, 1000),
            _ev("join our discord", 1000),
        )
        is None
    )

    # Box ending at gs + 4 (inside gutter [200, 224)) does NOT straddle the full gutter -> splits cleanly.
    arr_gut = _textured(800, 1000)
    arr_gut[200:224] = 255
    seg_gut = _make_strip(tmp_path, arr_gut, "gut.png", layout="strip")
    got = subsplit.find_subsplit(
        _ctx(seg_gut, lambda _im: [(100, 204, "JOIN OUR DISCORD"), (400, 440, "Story")]),
        (0, 800),
        _ev("join our discord\nstory", 800),
    )
    assert got is not None
    assert got.split_row == 212


@budget(load="fs")
def test_pages_weak_prefilter_excludes_safe_tlds_and_remainder_guards_scans_and_paired(tmp_path):
    """Safe TLDs stay out of pages prefilter; remainder *scans clears clean flag; cross-stamp paired rejected."""
    arr = _textured(1000, 1000)
    arr[220:240] = 255
    seg = _make_strip(tmp_path, arr, "guards.png", layout="pages")
    words_full: ocr.WordLists = {
        **WORDS,
        "keywords": [*WORDS["keywords"], "*scans", "asura", "read on"],
        "weak": [*WORDS["weak"], "*scans"],
    }
    ctx = _ctx(
        seg,
        lambda _im: [(40, 70, "READ ON ASURACOMIC.NET"), (90, 120, "Support us!"), (400, 440, "Story")],
        words=words_full,
    )
    # Safe TLD / email must not pass weak-only prefilter; *scans must pass.
    assert subsplit.passes_prefilter(ctx, 1000, _ev("follow me at twitter.com/author", 1000))[0] is False
    assert subsplit.passes_prefilter(ctx, 1000, _ev("mail me@gmail.com", 1000))[0] is False
    assert subsplit.passes_prefilter(ctx, 1000, _ev("NightScans", 1000))[0] is True
    # Textured panel with corner stamp + paired dialogue 'Support us!' must NOT bypass plainness gate.
    assert (
        subsplit.find_subsplit(
            ctx,
            (0, 1000),
            _ev("READ ON ASURACOMIC.NET\nSupport us!\nStory", 1000),
        )
        is None
    )
    # Plain >250 px panel with corner stamp + paired dialogue 'Support us!' must NOT bypass 250 px height gate.
    arr_tall_plain = _textured(1000, 1000)
    arr_tall_plain[:280] = 255
    arr_tall_plain[280:300] = 255
    arr_tall_plain[276:280] = 30
    seg_tall_plain = _make_strip(tmp_path, arr_tall_plain, "tall_plain.png", layout="pages")
    assert (
        subsplit.find_subsplit(
            _ctx(
                seg_tall_plain,
                lambda _im: [(40, 70, "READ ON ASURACOMIC.NET"), (90, 120, "Support us!"), (450, 490, "Story")],
                words=words_full,
            ),
            (0, 1000),
            _ev("READ ON ASURACOMIC.NET\nSupport us!\nStory", 1000),
        )
        is None
    )
    # Longer *scans sentence in remainder marks remainder_kind="dirty".
    got_rem = subsplit.find_subsplit(
        _ctx(
            seg,
            lambda _im: [
                (40, 80, "JOIN OUR DISCORD"),
                (400, 440, "Chapter brought to you by NightScans"),
            ],
            words=words_full,
        ),
        (0, 1000),
        _ev("JOIN OUR DISCORD\nChapter brought to you by NightScans", 1000),
    )
    assert got_rem is not None
    assert got_rem.remainder_kind == "dirty"


_CARD = "JOIN OUR DISCORD FOR MORE"


def _carve_seg(tmp_path: Path) -> segment.SegmentResult:
    """Art 0:200, a card 212:300 and art 312:500 between gutters, 1000 px wide."""
    arr = _textured(500, 1000)
    arr[200:212] = 255
    arr[300:312] = 255
    return _make_strip(tmp_path, arr)


@budget(load="fs", seconds=1.0)
def test_carve_splits_a_card_from_the_art_on_both_sides(tmp_path):
    ctx = _ctx(_carve_seg(tmp_path), lambda _im: [(60, 90, "Hello there"), (230, 260, _CARD), (400, 430, "Go away")])
    got = subsplit.carve(ctx, (0, 500), None)
    assert got == subsplit.Carving((206, 306), ((206, 306),)), "the card alone is junk"
    assert subsplit.carve(ctx, (0, 500), _ev("Hello there", 500)) is None, "text already read without junk ends it"


@budget(load="fs", seconds=1.0)
def test_carve_leaves_text_whole(tmp_path):
    seg = _carve_seg(tmp_path)
    across = [(60, 90, "Hello there"), (190, 260, _CARD), (280, 330, "scan group"), (400, 430, "Go away")]
    assert subsplit.carve(_ctx(seg, lambda _im: across), (0, 500), None) is None, "no cut through a line of text"
    spaced = [(168, 196, "Join the hunt"), (216, 244, _CARD), (270, 297, "tonight"), (315, 343, "or else")]
    assert subsplit.carve(_ctx(seg, lambda _im: spaced), (0, 500), None) is None, "no cut between 2 lines of 1 text"


@budget(load="fs", seconds=1.0)
def test_carve_does_not_take_a_site_stamp_for_a_card(tmp_path):
    seg = _carve_seg(tmp_path)
    known = _decisions(wordings=[("s1", "asurascans.com no way", 100)])
    alone = [(60, 90, "Hello there"), (230, 260, "asurascans.com"), (400, 430, "Go away")]
    assert subsplit.carve(_ctx(seg, lambda _im: alone, decisions=known), (0, 500), None) is None
    beside = [*alone, (265, 290, "no way")]
    assert subsplit.carve(_ctx(seg, lambda _im: beside, decisions=known), (0, 500), None) is None, (
        "a short speech line beside a stamp is story, whatever wording the 2 make together"
    )


@budget(load="fs", seconds=1.0)
def test_carve_asks_once_for_staff_credits_and_leaves_them(tmp_path):
    seen: list[Sequence[tuple[int, int]]] = []

    def credit(_cv, targets: Sequence[tuple[int, int]], _cache):
        seen.append(targets)
        return [staff_credits.CreditRun(220, 240, ("\uc6d0\uc791",))]

    ctx = _ctx(_carve_seg(tmp_path), lambda _im: [(230, 260, _CARD)], staff_credits_fn=credit)
    assert subsplit.carve(ctx, (0, 500), None) is None
    assert len(seen) == 1


@budget(load="fs", seconds=1.0)
def test_a_remainder_is_clean_without_stamps_and_junk_words(tmp_path):
    seg = _carve_seg(tmp_path)
    texts = {"Hello there": True, "asurascans.com": False, "see mangadot.net/x": False, _CARD: False}
    for text, clean in texts.items():
        got = subsplit.classify_remainder(_ctx(seg, lambda _im, t=text: [(20, 40, t)]), (0, 200))
        assert (got == "clean") is clean, text


@budget(load="fs", seconds=1.0)
def test_a_stamp_read_twice_over_a_tile_overlap_counts_once(tmp_path):
    stamp = (270, 290, "asurascans.com")
    lines = [(60, 90, "Hello there"), (225, 260, "thanks for reading it"), stamp, stamp, (400, 430, "Go away")]
    known = _decisions(wordings=[("s1", "thanks for reading it asurascans.com", 100)])
    got = subsplit.carve(_ctx(_carve_seg(tmp_path), lambda _im: lines, decisions=known), (0, 500), None)
    assert got == subsplit.Carving((206, 306), ((206, 306),))


@budget(load="fs", seconds=1.0)
def test_carve_cuts_at_a_border_inside_the_art(tmp_path):
    arr = _textured(500, 1000)
    arr[:200] //= 3
    arr[200:300] = 200 + arr[200:300] // 6
    arr[300:] //= 3
    lines = [(60, 90, "Hello there"), (230, 260, _CARD), (400, 430, "Go away")]
    got = subsplit.carve(_ctx(_make_strip(tmp_path, arr), lambda _im: lines), (0, 500), None)
    assert got == subsplit.Carving((200, 300), ((200, 300),))


@budget(load="fs", seconds=1.0)
def test_carve_takes_the_first_of_2_near_gutters(tmp_path):
    arr = _textured(500, 1000)
    for a, b in ((180, 192), (204, 216), (330, 342)):
        arr[a:b] = 255
    lines = [(60, 90, "Hello there"), (240, 270, _CARD), (400, 430, "Go away")]
    got = subsplit.carve(_ctx(_make_strip(tmp_path, arr), lambda _im: lines), (0, 500), None)
    assert got == subsplit.Carving((186, 336), ((186, 336),))


@budget(load="fs", seconds=1.0)
def test_a_known_wording_marks_a_card_at_any_height_once_the_block_holds_a_junk_signal(tmp_path):
    seg = _carve_seg(tmp_path)
    known = _decisions(wordings=[("s1", "thanks for reading it all", 900)])
    card = (230, 260, "thanks for reading it all")
    stamped = [(60, 90, "asurascans.com"), card, (400, 430, "Go away")]
    assert subsplit.carve(_ctx(seg, lambda _im: stamped, decisions=known), (0, 500), None) == subsplit.Carving(
        (206, 306), ((206, 306),)
    )
    plain = [(60, 90, "Hello there"), card, (400, 430, "Go away")]
    assert subsplit.carve(_ctx(seg, lambda _im: plain, decisions=known), (0, 500), None) is None


@budget(load="fs", seconds=1.0)
def test_carve_leaves_a_suppressed_text(tmp_path):
    ctx = _ctx(_carve_seg(tmp_path), lambda _im: [(230, 260, "read the official one at asuracomic.net")])
    ctx = ctx._replace(words={**ctx.words, "suppress": ["official"]})
    assert subsplit.carve(ctx, (0, 500), _ev("join discord", 500)) is None


@budget(load="fs", seconds=1.0)
def test_carve_prefilter_respects_suppress_on_promo_and_url(tmp_path):
    ctx = _ctx(_carve_seg(tmp_path), lambda _im: [(230, 260, "visit our website"), (400, 430, "hello")])
    assert subsplit.carve(ctx, (0, 500), _ev("TAPAS MEDIA\nvisit our website", 500)) is None
    assert subsplit.carve(ctx, (0, 500), _ev("TAPAS MEDIA\nhttps://example.org", 500)) is None


@budget(load="fs", seconds=1.0)
def test_merge_near_break_borders_excludes_gutter_walls_and_keeps_strip_edge_seams(tmp_path, monkeypatch):
    raw: list[seams.Seam] = [
        {"row": 100, "start": 90, "end": 110, "kinds": ("gutter",), "score": 20.0},
        {"row": 110, "start": 110, "end": 110, "kinds": ("break",), "score": 4.0},
        {"row": 112, "start": 112, "end": 112, "kinds": ("border",), "score": 0.45},
        {"row": 200, "start": 200, "end": 200, "kinds": ("break",), "score": 5.5},
        {"row": 203, "start": 203, "end": 203, "kinds": ("border",), "score": 0.40},
    ]
    arr = _textured(500, 500)
    monkeypatch.setattr(seams, "interior_seams", lambda *_a, **_kw: raw)
    seg_pages = _make_strip(tmp_path, arr, "p.png", layout="pages")
    seg_strip = _make_strip(tmp_path, arr, "s.png", layout="strip")

    def lines(_im: Image.Image) -> list[ocr.Line]:
        return [(30, 60, "JOIN OUR DISCORD"), (300, 330, "Story")]

    got_p = subsplit.find_subsplit(
        _ctx(seg_pages, lines, decisions=_decisions(wordings=[("s1", "join our discord", 406)])),
        (0, 500),
        _ev("join our discord\nstory", 1000, wording="join our discord"),
    )
    assert got_p is not None
    assert (got_p.split_row, got_p.seam_kind) == (203, "break+border")
    got_s = subsplit.find_subsplit(_ctx(seg_strip, lines), (0, 500), _ev("join our discord\nstory", 1000))
    assert got_s is not None
    assert (got_s.split_row, got_s.seam_kind) == (100, "gutter")

    # `strip` `carve` merges the near-offset break+border at 203 and ignores the gutter-wall break/border at 110/112.
    def carve_lines(_im: Image.Image) -> list[ocr.Line]:
        return [(30, 60, "Story"), (140, 170, _CARD), (300, 330, "Story")]

    assert subsplit.carve(_ctx(seg_strip, carve_lines), (0, 500), None) == subsplit.Carving((100, 203), ((100, 203),))


@budget(load="fs", seconds=1.0)
def test_pages_lone_junction_requires_split_and_ranks_last(tmp_path, monkeypatch):
    arr = _textured(1000, 500)
    seg_unsplit = _make_strip(tmp_path, arr, "u.png", layout="pages")
    assert seg_unsplit.cv.split is None
    seg_stitched = replace(seg_unsplit, cv=replace(seg_unsplit.cv, split=canvas.Split("stitched")))
    lone_only: list[seams.Seam] = [
        {"row": 200, "start": 200, "end": 200, "kinds": ("lone_junction",), "score": 1.0},
    ]
    found: list[seams.Seam] = [
        {"row": 150, "start": 150, "end": 150, "kinds": ("border", "lone_junction"), "score": 0.70},
        *lone_only,
    ]
    known = _decisions(wordings=[("s1", "join our discord", 400)])

    def lines(_im: Image.Image) -> list[ocr.Line]:
        return [(40, 70, "JOIN OUR DISCORD"), (400, 440, "Story")]

    monkeypatch.setattr(seams, "interior_seams", lambda *_a, **_kw: lone_only)
    assert (
        subsplit.find_subsplit(
            _ctx(seg_unsplit, lines, decisions=known), (0, 1000), _ev("join our discord\nstory", 2000)
        )
        is None
    )
    monkeypatch.setattr(seams, "interior_seams", lambda *_a, **_kw: found)
    got = subsplit.find_subsplit(
        _ctx(seg_stitched, lines, decisions=known), (0, 1000), _ev("join our discord\nstory", 2000)
    )
    assert got is not None
    assert (got.split_row, got.seam_kind) == (150, "border")
    monkeypatch.setattr(
        seams,
        "interior_seams",
        lambda *_a, **_kw: [
            {"row": 160, "start": 150, "end": 170, "kinds": ("gutter",), "score": 12.0},
            {"row": 220, "start": 220, "end": 220, "kinds": ("lone_junction",), "score": 1.0},
        ],
    )
    got_g = subsplit.find_subsplit(
        _ctx(seg_stitched, lines, decisions=known), (0, 1000), _ev("join our discord\nstory", 2000)
    )
    assert got_g is not None
    assert (got_g.split_row, got_g.seam_kind) == (160, "gutter")


@budget(load="fs", seconds=1.0)
def test_pages_body_remainder_accepted_while_body_banner_rejected(tmp_path):
    arr = _textured(3000, 500)
    arr[150:170] = 255
    seg = _make_strip(tmp_path, arr, "tall.png", layout="pages")
    cv = replace(seg.cv, end_zones=seg.cv.end_zones._replace(first_end=160, last_start=2900))
    seg = replace(seg, cv=cv)
    got = subsplit.find_subsplit(
        _ctx(seg, lambda _im: [(30, 60, "JOIN OUR DISCORD"), (300, 340, "Story")]),
        (0, 3000),
        _ev("join our discord\nstory", 6000),
    )
    assert got is not None
    assert (got.side, got.split_row, got.remainder_rows, got.remainder_kind) == ("top", 160, (170, 3000), None)
    calls = 0

    def ocr_never(_im: Image.Image) -> list[ocr.Line]:
        nonlocal calls
        calls += 1
        return [(20, 40, "JOIN OUR DISCORD")]

    assert subsplit.find_subsplit(_ctx(seg, ocr_never), (1500, 2000), _ev("join our discord", 1000)) is None
    assert calls == 0


@budget(load="fs", seconds=1.0)
def test_split_tlds_promo_phrases_and_paired_url(tmp_path):
    assert propose.join_split_tlds("ASURACOMIC\n.NET") == "ASURACOMIC.NET"
    stamps, non_stamps = subsplit.split_compact_stamps(
        [(10, 30, "PLEASE READ AT"), (36, 56, "ASURACOMIC"), (60, 80, ".NET"), (200, 230, "Hello there")]
    )
    assert len(stamps) == 3
    assert [t for _, _, t in non_stamps] == ["Hello there"]
    # Backward jump (gap < STAMP_LINE_GAP_MIN) must not fuse unrelated lines.
    s_bad, _ = subsplit.split_compact_stamps([(200, 220, "ASURACOMIC"), (20, 40, ".NET")])
    assert s_bad == []

    arr = np.full((600, 1000, 3), 240, dtype=np.uint8)
    arr[180:200] = 255
    arr[200:] = _textured(400, 1000)
    seg_p = _make_strip(tmp_path, arr, "promo_p.png", layout="pages")
    seg_s = _make_strip(tmp_path, arr, "promo_s.png", layout="strip")
    for text in (
        "THANKS FOR READING THIS CHAPTER\nONOURWEBSITE",
        "dsc.gg./foo",
        "paypalme/foo",
    ):
        assert subsplit.passes_prefilter(_ctx(seg_p, lambda _im: []), 600, _ev(text, 600))[0], text
    for text in (
        "THANKS FOR READING THIS CHAPTER\nONOURWEBSITE",
        "paypalme/foo",
    ):
        assert not subsplit.passes_prefilter(_ctx(seg_s, lambda _im: []), 600, _ev(text, 600))[0], text
    for benign in ("your website is cool", "colour website"):
        assert not subsplit.passes_prefilter(_ctx(seg_p, lambda _im: []), 600, _ev(benign, 600))[0], benign

    words_scans: ocr.WordLists = {
        **WORDS,
        "keywords": [*WORDS["keywords"], "*scans"],
        "weak": [*WORDS["weak"], "*scans"],
    }

    # Cross-stamp `paired` on plain <=250 px returns reason="paired_url" on pages.
    def lines(_im: Image.Image) -> list[ocr.Line]:
        return [(20, 50, "READ AT VIOLETSCANS.ORG"), (60, 90, "TO SUPPORT US"), (300, 340, "Story")]

    got = subsplit.find_subsplit(
        _ctx(seg_p, lines, words=words_scans),
        (0, 600),
        _ev("READ AT VIOLETSCANS.ORG\nTO SUPPORT US\nStory", 600),
    )
    assert got is not None
    assert (got.reason, got.side) == ("paired_url", "top")

    # `strip` `find_subsplit` stays at HEAD: promo phrase or split-TLD in remainder does NOT block strip split.
    def strip_lines(_im: Image.Image) -> list[ocr.Line]:
        return [(20, 50, "JOIN OUR DISCORD"), (300, 340, "THANKS FOR READING THIS CHAPTER")]

    got_s = subsplit.find_subsplit(
        _ctx(seg_s, strip_lines),
        (0, 600),
        _ev("JOIN OUR DISCORD\nTHANKS FOR READING THIS CHAPTER", 600),
    )
    assert got_s is not None
    assert got_s.side == "top"

    def strip_tld(_im: Image.Image) -> list[ocr.Line]:
        return [(20, 50, "JOIN OUR DISCORD"), (300, 320, "FOO"), (330, 350, ".NET")]

    assert subsplit.find_subsplit(_ctx(seg_s, strip_tld), (0, 600), _ev("JOIN OUR DISCORD\nFOO\n.NET", 600)) is not None
    # `classify_remainder` distinguishes clean, stamped, and dirty uniformly across layouts.
    assert subsplit.classify_remainder(_ctx(seg_p, lambda _im: [(20, 40, "Hello there")]), (0, 200)) == "clean"
    assert (
        subsplit.classify_remainder(_ctx(seg_p, lambda _im: [(20, 40, "ASURACOMIC"), (44, 64, ".NET")]), (0, 200))
        == "stamped"
    )
    assert (
        subsplit.classify_remainder(_ctx(seg_s, lambda _im: [(20, 40, "ASURACOMIC"), (44, 64, ".NET")]), (0, 200))
        == "stamped"
    )
    assert (
        subsplit.classify_remainder(_ctx(seg_s, lambda _im: [(20, 40, "VISIT FOOMANGA"), (44, 64, ".NET")]), (0, 200))
        == "dirty"
    )
    assert (
        subsplit.classify_remainder(_ctx(seg_p, lambda _im: [(20, 40, "THANKS FOR READING THIS CHAPTER")]), (0, 200))
        == "dirty"
    )
    assert (
        subsplit.classify_remainder(
            _ctx(seg_p, lambda _im: [(20, 40, "NightScans brought this")], words=words_scans), (0, 200)
        )
        == "dirty"
    )


@budget(load="fs", seconds=1.0)
def test_carve_keeps_tall_cards_over_2100px(tmp_path):
    # Restores HEAD carving for >2100 norm px cards (e.g. pf=41760 2248 px, pf=54528 2914 px).
    for card_nh in (2248, 2914):
        card_h = round(card_nh * 0.5)
        total = 100 + 20 + card_h + 20 + 100
        arr = _textured(total, 500)
        arr[100:120] = 255
        arr[120 + card_h : 140 + card_h] = 255
        seg = _make_strip(tmp_path, arr, f"tall_{card_nh}.png")
        lines = [(25, 45, "Hello"), (160, 190, _CARD), (total - 60, total - 35, "World")]
        got = subsplit.carve(_ctx(seg, lambda _im, ln=lines: ln), (0, total), None)
        assert got is not None, card_nh
        assert got.cuts == (110, 130 + card_h), (card_nh, got)


@budget(load="fs", seconds=1.0)
def test_carve_bridge_guards(tmp_path):
    # Adjacent plain <=250 px stamp footer (d=107678 shape) bridges into surviving junk.
    # Vertical 10 px dark bar keeps every band row non-blank with plain_frac >= 0.98 and zero interior edges.
    arr_adj = np.full((900, 1000, 3), 240, dtype=np.uint8)
    arr_adj[0:200, 100:110] = 30
    arr_adj[200:220] = 255
    arr_adj[220:468, 100:110] = 30
    arr_adj[468:488] = 255
    arr_adj[488:] = _textured(412, 1000)
    seg_adj = _make_strip(tmp_path, arr_adj, "adj.png")
    lines_adj = [(50, 90, _CARD), (260, 290, "ManhwaNex"), (300, 330, ".com"), (600, 640, "Story")]
    got_adj = subsplit.carve(_ctx(seg_adj, lambda _im: lines_adj), (0, 900), None)
    assert got_adj == subsplit.Carving((478,), ((0, 478),))

    # Plain inner <=400 px positive-evidence slice bridges; 2-line split-TLD bridges; textured/dialogue/SAFE_URL do not.
    arr_in = np.full((1000, 1000, 3), 240, dtype=np.uint8)
    arr_in[0:200, 100:110] = 30
    arr_in[220:480, 100:110] = 30
    arr_in[500:1000, 100:110] = 30
    for g0 in (200, 480):
        arr_in[g0 : g0 + 20] = 255
    seg_in = _make_strip(tmp_path, arr_in, "in.png")
    lines_in = [(50, 90, _CARD), (260, 290, "VISIT ASURACOMIC"), (300, 330, ".NET"), (600, 640, _CARD)]
    assert subsplit.carve(_ctx(seg_in, lambda _im: lines_in), (0, 1000), None) is None  # all junk, 0 cuts

    arr_in2 = np.full((1200, 1000, 3), 240, dtype=np.uint8)
    arr_in2[0:200, 100:110] = 30
    arr_in2[220:460, 100:110] = 30
    arr_in2[480:700, 100:110] = 30
    for g0 in (200, 460, 700):
        arr_in2[g0 : g0 + 20] = 255
    arr_in2[720:] = _textured(480, 1000)
    seg_in2 = _make_strip(tmp_path, arr_in2, "in2.png")
    for mid_text, should_bridge in (
        ("VISIT ASURACOMIC\n.NET", True),
        ("CLEAN IT UP", False),
        ("RECRUIT HIM", False),
        ("twitter.com/author", False),
        ("SUPPORT US ON PIXIV.NET", False),
    ):
        parts = mid_text.split("\n")
        mid_lines = [(260 + i * 35, 290 + i * 35, t) for i, t in enumerate(parts)]
        lines_t = [(50, 90, _CARD), *mid_lines, (550, 590, _CARD), (850, 890, "Story")]
        got_t = subsplit.carve(_ctx(seg_in2, lambda _im, ln=lines_t: ln), (0, 1200), None)
        expect_cuts = (710,) if should_bridge else (210, 470, 710)
        assert got_t is not None, (mid_text, got_t)
        assert got_t.cuts == expect_cuts, (mid_text, got_t)

    # Textured inner stamped story panel (plain_frac < 0.75) does NOT bridge.
    arr_tex = np.full((1200, 1000, 3), 240, dtype=np.uint8)
    arr_tex[0:200, 100:110] = 30
    arr_tex[220:460] = _textured(240, 1000)
    arr_tex[480:700, 100:110] = 30
    for g0 in (200, 460, 700):
        arr_tex[g0 : g0 + 20] = 255
    arr_tex[720:] = _textured(480, 1000)
    seg_tex = _make_strip(tmp_path, arr_tex, "tex.png")
    lines_tex = [(50, 90, _CARD), (260, 290, "asurascans.com"), (550, 590, _CARD), (850, 890, "Story")]
    got_tex = subsplit.carve(_ctx(seg_tex, lambda _im: lines_tex), (0, 1200), None)
    assert got_tex is not None
    assert got_tex.cuts == (210, 470, 710)


@budget(load="fs", seconds=1.0)
def test_banner_url_plus_paired_routes_to_paired_url_uniformly(tmp_path):
    words_paired: ocr.WordLists = {**WORDS, "keywords": [*WORDS["keywords"], "join us"], "paired": ["join us"]}
    # Tall (300 px > 250 px) banner with `foo.com` + paired word must NOT bypass paired_url guards via url_keyword.
    arr_tall = np.full((900, 1000, 3), 240, dtype=np.uint8)
    arr_tall[300:320] = 255
    arr_tall[320:] = _textured(580, 1000)
    seg_tall = _make_strip(tmp_path, arr_tall, "paired_tall.png", layout="pages")
    assert (
        subsplit.find_subsplit(
            _ctx(seg_tall, lambda _im: [(40, 70, "foo.com join us"), (500, 540, "Story")], words=words_paired),
            (0, 900),
            _ev("foo.com join us\nStory", 900),
        )
        is None
    )

    # Textured <= 250 px banner with `foo.com` + paired word must NOT bypass plain_frac guard.
    arr_tex = _textured(700, 1000)
    arr_tex[180:200] = 255
    seg_tex = _make_strip(tmp_path, arr_tex, "paired_tex.png", layout="pages")
    assert (
        subsplit.find_subsplit(
            _ctx(seg_tex, lambda _im: [(40, 70, "foo.com join us"), (400, 440, "Story")], words=words_paired),
            (0, 700),
            _ev("foo.com join us\nStory", 700),
        )
        is None
    )

    # Plain <= 250 px banner with `foo.com` + paired word returns `paired_url` (matching `foo.gg`).
    arr_plain = np.full((700, 1000, 3), 240, dtype=np.uint8)
    arr_plain[180:200] = 255
    arr_plain[200:] = _textured(500, 1000)
    seg_plain = _make_strip(tmp_path, arr_plain, "paired_plain.png", layout="pages")
    for dom in ("foo.com", "foo.gg"):
        got = subsplit.find_subsplit(
            _ctx(
                seg_plain,
                lambda _im, d=dom: [(40, 70, f"{d} join us"), (400, 440, "Story")],
                words=words_paired,
            ),
            (0, 700),
            _ev(f"{dom} join us\nStory", 700),
        )
        assert got is not None, dom
        assert got.reason == "paired_url", dom


@budget(load="pure")
def test_split_tld_gap_scales_with_line_height():
    # Line height 50 px -> max gap 60 px: 48 px raw gap pairs even though > old 40 px raw cap.
    stamps_wide, non_wide = subsplit.split_compact_stamps(
        [(10, 60, "ASURACOMIC"), (108, 158, ".NET"), (300, 340, "Hello")]
    )
    assert [t for _, _, t in stamps_wide] == ["ASURACOMIC", ".NET"]
    assert [t for _, _, t in non_wide] == ["Hello"]

    # Line height 12 px -> max gap 14.4 px: 30 px raw gap does NOT pair even though < old 40 px raw cap.
    stamps_small, _ = subsplit.split_compact_stamps([(10, 22, "ASURACOMIC"), (52, 64, ".NET")])
    assert stamps_small == []
