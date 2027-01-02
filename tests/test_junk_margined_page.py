"""A manga page whose only content is 1 block, and lines the ML model keeps (SPEC "Junk decisions", Lookup, Cleanup)."""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import numpy as np
import pytest
from PIL import Image

from manga_pipeline import images
from manga_pipeline.junk import badges, decision_store, ml_scorer, ocr, offer, propose_lookup, runner, segment

from tests.timing import budget

AT = "2026-01-01T00:00:00+00:00"
LATER = "2026-01-02T00:00:00+00:00"
WORDS: ocr.WordLists = {"keywords": ["discord"], "weak": [], "paired": [], "suppress": []}
JUNK = ml_scorer.Score(0.995, "junk")
KEEP = ml_scorer.Score(0.01, "keep")
ML = {None: {}, "junk": {"ml_score_fn": lambda _i: JUNK}, "keep": {"ml_score_fn": lambda _i: KEEP}}

Key = tuple[int, str, str]  # decision id, nature, signature


@pytest.fixture(autouse=True)
def _no_audit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ml_scorer, "audited", lambda *_: False)


def _row(did: int, nature: str) -> decision_store.DecisionRow:
    return decision_store.DecisionRow(
        id=did,
        series_key="S",
        nature=nature,
        determiner="human",
        subject=None,
        origin=None,
        tags=(),
        command=None,
        found_by=None,
        resolves=None,
        images=None,
        decided_at=AT,
        retired_by=None,
        superseded_by=None,
        active=True,
        geometry=None,
    )


def _decisions(*keys: Key, cut: tuple[decision_store.DecisionRow, str] | None = None) -> decision_store.Decisions:
    rows = [_row(did, nature) for did, nature, _ in keys]
    key_rows: list[tuple[int, str, str, int | None]] = [(did, "signature", sig, None) for did, _, sig in keys]
    if cut is not None:
        rows.append(cut[0])
        key_rows.append((cut[0].id, "template", cut[1], None))
    return decision_store.Decisions.of_index(decision_store.Index(rows, key_rows), "S")


def _near(sig: str) -> str:
    """Return a signature near enough to `sig` to propose its unit, not to decide it."""
    tiles, aspect = images.sig_from_str(sig)
    return images.sig_to_str((tuple(t ^ 0xFF for t in tiles), aspect))


def _art(h: int, w: int, seed: int) -> np.ndarray:
    tiles = np.random.default_rng(seed).integers(20, 230, size=(h // 20 + 1, w // 20 + 1, 3))
    return np.kron(tiles, np.ones((20, 20, 1))).astype(np.uint8)[:h, :w]


def _page(*blocks: tuple[int, int, int, int]) -> np.ndarray:
    """Return a white 1000x1500 page with art at each (top, height, width, seed), centred."""
    a = np.full((1500, 1000, 3), 255, np.uint8)
    for top, h, w, seed in blocks:
        left = (1000 - w) // 2
        a[top : top + h, left : left + w] = _art(h, w, seed)
    return a


def _segment(
    tmp_path: Path, pages: Sequence[np.ndarray], layout: Literal["pages", "strip"] = "pages"
) -> segment.SegmentResult:
    paths: list[str] = []
    for i, a in enumerate(pages):
        p = tmp_path / f"{i:03}.png"
        Image.fromarray(a).save(p, compress_level=1)
        paths.append(str(p))
    sizes = [(a.shape[1], a.shape[0]) for a in pages]
    aspects = (1.5,) if layout == "pages" else None
    return segment.segment_chapter(paths, [Path(p).name for p in paths], sizes, layout=layout, aspects=aspects)


FULL = [_art(1500, 1000, s) for s in (6, 7)]
LAST = len(FULL)


def _last_page(seg: segment.SegmentResult) -> tuple[segment.Unit, list[segment.Unit]]:
    leaf = next(u for u in seg.units if u["kind"] == "leaf" and u["page_index"] == LAST)
    return leaf, [u for u in seg.units if u["parent"] == leaf["id"]]


def _margined(tmp_path: Path, page: np.ndarray | None = None) -> tuple[segment.SegmentResult, str, str]:
    """Return a chapter whose last page has 1 block in white margins, with the leaf's and the block's signature."""
    seg = _segment(tmp_path, [*FULL, _page((250, 850, 700, 5)) if page is None else page])
    leaf, blocks = _last_page(seg)
    assert propose_lookup.find_margined_leaves(seg.units) == {leaf["id"]: blocks[0]["id"]}, "fixture: 1 margined page"
    return seg, leaf["signature"], blocks[0]["signature"]


def _run(
    seg: segment.SegmentResult,
    decisions: decision_store.Decisions,
    ml: str | None = None,
    **more: object,
) -> runner.RunResult:
    opts = runner.RunOptions(
        series_key="S",
        chapter_id=1,
        content_digest="d",
        decided_at=AT,
        words=WORDS,
        write_nothing=True,
        ml_auto_junk=True,
        ml_audit_keep_every=10,
        ml_audit_junk_every=20,
    )
    return runner.run_chapter(seg, decisions, opts._replace(**ML[ml], **more))


def _ops(res: runner.RunResult, page: int = LAST) -> list[str]:
    assert res.edit is not None, f"{res.status}: {res.reason}"
    return [op["op"] for op in res.edit["ops"] if op.get("page") == page]


def _touched(res: runner.RunResult, page: int, y0: int, y1: int) -> bool:
    """Whether an operation removes the page or any of its rows [y0, y1)."""
    assert res.edit is not None, f"{res.status}: {res.reason}"
    return any(
        (op["op"] == "remove_page" and op["page"] == page)
        or (op["op"] == "remove_rows" and op["page"] == page and op["rows"][0] < y1 and op["rows"][1] > y0)
        for op in res.edit["ops"]
    )


# ---------------------------------------------------------------- 1 answer for a page and its sole block


@budget(load="fs", seconds=4)
@pytest.mark.parametrize(
    ("nature", "ml", "status", "ops"),
    [
        ("content", None, "done", []),
        ("content", "junk", "done", []),
        ("junk", None, "done", ["remove_page"]),
        ("junk", "keep", "done", ["remove_page"]),
        ("contains junk", None, "waiting", []),
        ("contains junk", "junk", "waiting", []),
    ],
)
def test_a_page_follows_its_sole_blocks_decision(tmp_path: Path, nature: str, ml: str | None, status: str, ops: list):
    """The page looks like known junk, but its sole block is decided: that decision settles or protects the page."""
    seg, leaf, block = _margined(tmp_path)
    res = _run(seg, _decisions((1, nature, block), (2, "junk", _near(leaf))), ml)
    assert (res.status, _ops(res)) == (status, ops)
    assert len(res.questions) == (status == "waiting")


@budget(load="fs", seconds=4)
def test_a_removed_blocks_own_signature_is_stored_as_repeating(tmp_path: Path):
    """The same `junk` block on 2 end pages is a watermark by the block's key, never by its page's margins."""
    twin = _page((250, 850, 700, 5))
    seg = _segment(tmp_path, [_art(1500, 1000, 6), twin, twin])
    _, blocks = _last_page(seg)
    res = _run(seg, _decisions((1, "junk", blocks[0]["signature"])))
    assert {s.key_value for s in res.repeating_keys} == {b["signature"] for b in seg.units if b["parent"] is not None}


ABOVE, MARK, BELOW = (200, 800, 700, 5), (1012, 25, 400, 55), (1050, 250, 700, 56)


def _mark_cut(page: np.ndarray) -> tuple[decision_store.DecisionRow, str]:
    """Return a remembered cut of `MARK` on `page`."""
    badge, pad_top, pad_bottom = badges.make_cut_template(page, 1005, 1044, 1000)
    geometry = json.dumps({"kind": "cut", "pad_top": pad_top, "pad_bottom": pad_bottom})
    row = _row(50, "junk")._replace(found_by="search", resolves=1, geometry=geometry)
    return row, "|".join(badge.key_text().split("|")[:2])


@budget(load="fs", seconds=4)
def test_the_art_around_a_cut_mark_is_not_asked_about(tmp_path: Path):
    page = _page(ABOVE, MARK, BELOW)
    seg, _, block = _margined(tmp_path, page)
    res = _run(seg, _decisions((1, "contains junk", block), cut=_mark_cut(page)))
    assert (res.status, res.questions, _ops(res)) == ("done", (), ["remove_rows"])


@budget(load="fs", seconds=4)
@pytest.mark.parametrize("ml", [None, "junk"])
@pytest.mark.parametrize("below", [(), (BELOW,)], ids=["1 piece left", "2 pieces left"])
def test_ml_never_removes_a_page_whose_marked_block_was_cut(tmp_path: Path, ml: str | None, below: tuple):
    """The block a person marked `contains junk` is cut up: what is left is art, asked about and never removed."""
    page = _page(ABOVE, MARK, *below)
    seg, leaf, block = _margined(tmp_path, page)
    keys: list[Key] = [(1, "contains junk", block), (2, "junk", _near(leaf))]
    res = _run(seg, _decisions(*keys, cut=_mark_cut(page)), ml)
    assert res.status == "waiting"
    assert "remove_rows" in _ops(res), "fixture: the mark is cut"
    assert not _touched(res, LAST, 210, 990)


@budget(load="fs", seconds=4)
def test_a_cut_up_blocks_text_does_not_hold_its_page_from_an_ml_keep(tmp_path: Path):
    """The whole block's text named a site; the mark that named it is cut, so the model may keep the page."""
    page = _page(ABOVE, MARK, BELOW)
    seg, leaf, block = _margined(tmp_path, page)
    y0, y1 = _last_page(seg)[1][0]["rows"]
    keys: list[Key] = [(1, "contains junk", block), (2, "junk", _near(leaf))]
    res = _run(
        seg,
        _decisions(*keys, cut=_mark_cut(page)),
        "keep",
        ocr_fn=lambda ims: ["read at site.com" if im.height == y1 - y0 else "" for im in ims],
        words={"keywords": [".com"], "weak": [".com"], "paired": [], "suppress": []},
    )
    assert [(p.key_value, p.outcome) for p in res.ml_predictions] == [(leaf, "acted")]
    assert res.status == "done"


# ---------------------------------------------------------------- the wait on a page


@budget(load="fs", seconds=4)
def test_a_waiting_page_also_waits_on_its_undecided_block(tmp_path: Path):
    """The block's decision settles the page, so the stored wait names it; a decided block is not waited on."""
    seg, leaf, block = _margined(tmp_path)
    looks_junk: Key = (2, "junk", _near(leaf))
    res = _run(seg, _decisions(looks_junk))
    assert [(w.unit_kind, w.signature) for w in res.waiting_units] == [("leaf", leaf), ("block", block)]
    res = _run(seg, _decisions(looks_junk, (1, "contains junk", block)))
    assert [(w.unit_kind, w.signature) for w in res.waiting_units] == [("leaf", leaf)]


# ---------------------------------------------------------------- lines the ML model keeps


AD_1, LINE, AD_2 = (40, 660, 1000, 21), (790, 30, 400, 9), (900, 500, 1000, 23)


@budget(load="fs", seconds=4)
def test_a_line_ml_keeps_between_2_ads_on_the_last_page_stays(tmp_path: Path):
    """Once both ads are cut the line is asked about through its page; ML keeping the page keeps the line."""
    seg = _segment(tmp_path, [*FULL, _page(AD_1, LINE, AD_2)])
    _, (ad_1, _, ad_2) = _last_page(seg)
    res = _run(seg, _decisions((1, "junk", ad_1["signature"]), (2, "junk", ad_2["signature"])), "keep")
    assert res.status == "done"
    assert _touched(res, LAST, 100, 600)
    assert _touched(res, LAST, 1000, 1300)
    assert not _touched(res, LAST, 790, 820)


@budget(load="fs", seconds=4)
def test_a_speck_between_2_junk_blocks_does_not_keep_their_page(tmp_path: Path):
    """ML keeps the page, but both its blocks are junk: it goes whole, not as a page holding 1 speck."""
    page = _page((40, 660, 800, 21), (900, 400, 800, 23))
    page[790:796, 480:520] = 0
    seg = _segment(tmp_path, [*FULL, page])
    _, blocks = _last_page(seg)
    res = _run(seg, _decisions(*((i, "junk", b["signature"]) for i, b in enumerate(blocks))), "keep")
    assert (res.status, _ops(res)) == ("done", ["remove_page"])


@budget(load="fs", seconds=4)
def test_a_line_ml_keeps_between_2_ads_of_a_strip_stays(tmp_path: Path):
    arr = np.full((18000, 1000, 3), 255, np.uint8)
    for top, h, seed in ((0, 6000, 1), (6100, 5000, 2), (11200, 5000, 3), (16400, 300, 4), (16850, 300, 8)):
        arr[top : top + h] = _art(h, 1000, seed)
    arr[16760:16790, 300:700] = _art(30, 400, 9)
    arr[17300:17900] = _art(600, 1000, 10)
    seg = _segment(tmp_path, [arr[:9000], arr[9000:]], layout="strip")
    ad_1, line, ad_2 = (
        next(u for u in seg.units if u["kind"] == "block" and abs(u["rows"][0] - top) < 10)
        for top in (16400, 16760, 16850)
    )
    res = _run(seg, _decisions((1, "junk", ad_1["signature"]), (2, "junk", ad_2["signature"])), "keep")
    assert res.status == "done"
    assert (line["signature"], "acted") in [(p.key_value, p.outcome) for p in res.ml_predictions]
    assert not _touched(res, 1, 7760, 7790)


# ---------------------------------------------------------------- a person's offer


def _offer(region: offer.OfferRegion, at: str = LATER) -> dict[str, tuple[offer.OfferRow, ...]]:
    return {"offers": (offer.OfferRow(1, 1, None, "d", LAST, region, at),)}


@budget(load="fs", seconds=4)
@pytest.mark.parametrize("ml", [None, "keep", "junk"])
def test_an_offer_on_a_pages_only_block_is_asked_whatever_the_model_says(tmp_path: Path, ml: str | None):
    seg, leaf, block = _margined(tmp_path)
    y0, y1 = (y - 2 * 1500 for y in _last_page(seg)[1][0]["rows"])
    res = _run(seg, _decisions(), ml, **_offer(offer.OfferRegion("rows", y0, y1)))
    assert [(q.key_value, q.offered) for q in res.questions] == [(leaf, True)], f"asked as the page of block {block}"
    assert res.status == "waiting"
    assert not _touched(res, LAST, y0, y1)


@budget(load="fs", seconds=4)
def test_a_whole_page_offer_over_a_block_that_contains_junk_is_asked(tmp_path: Path):
    seg, leaf, block = _margined(tmp_path)
    res = _run(seg, _decisions((1, "contains junk", block)), "junk", **_offer(offer.WHOLE_PAGE))
    assert [(q.key_value, q.offered) for q in res.questions] == [(leaf, True)]
    assert not _touched(res, LAST, 0, 1500)


@budget(load="fs", seconds=4)
def test_a_whole_page_offer_over_a_content_block_goes_back_to_the_person(tmp_path: Path):
    """The page is `content` by its block's older decision, so the newer offer conflicts with it."""
    seg, _, block = _margined(tmp_path)
    res = _run(seg, _decisions((1, "content", block)), "junk", **_offer(offer.WHOLE_PAGE))
    assert (res.status, [r.decision_id for r in res.refused_offers]) == ("needs_human", [1])


# ---------------------------------------------------------------- what a page takes from its block


@budget(load="fs", seconds=4)
def test_a_page_takes_only_a_content_decision_and_only_from_its_sole_block(tmp_path: Path):
    def natures(seg: segment.SegmentResult, *keys: Key) -> dict[int, str]:
        found = propose_lookup.lookup_units(seg.units, propose_lookup.PageScanExtras((), (), (), {}), _decisions(*keys))
        return {uid: j.nature for uid, j in found.items()}

    seg, leaf_sig, block_sig = _margined(tmp_path)
    leaf, (block,) = _last_page(seg)
    assert natures(seg, (1, "content", block_sig)) == {block["id"]: "content", leaf["id"]: "content"}
    assert natures(seg, (1, "junk", block_sig)) == {block["id"]: "junk"}
    assert natures(seg, (1, "contains junk", block_sig)) == {block["id"]: "contains junk"}
    own = natures(seg, (1, "content", block_sig), (2, "contains junk", leaf_sig))
    assert own[leaf["id"]] == "contains junk", "its own decision wins"
    seg = _segment(tmp_path, [*FULL, _page(AD_1, AD_2)])
    leaf, blocks = _last_page(seg)
    assert leaf["id"] not in natures(seg, (1, "content", blocks[0]["signature"])), "2 blocks: neither speaks for it"


@budget(load="pure")
@pytest.mark.parametrize(
    ("offers", "judged", "want"),
    [
        ({2: LATER}, (), {1: LATER}),
        ({1: AT, 2: LATER}, (), {1: LATER}),
        ({1: LATER, 2: AT}, (), {1: LATER}),
        ({2: LATER}, (1,), {2: LATER}),
        ({2: LATER}, (2,), {2: LATER}),
    ],
)
def test_an_offer_moves_to_an_undecided_page_and_the_newer_one_wins(offers: dict, judged: tuple, want: dict):
    """Page 1 holds block 2: a decided one of them keeps its own offers."""
    offered = {uid: offer.OfferRow(uid, 1, None, "d", LAST, offer.WHOLE_PAGE, at) for uid, at in offers.items()}
    runner.lift_offers(offered, {1: 2}, judged)
    assert {uid: o.offered_at for uid, o in offered.items()} == want
