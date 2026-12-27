"""Unit tests for Phase 4.2 `runner.py` (2-pass scan + multi-round loop)."""

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from manga_pipeline import images
from manga_pipeline.junk import (
    badges,
    cleanup,
    decision_store,
    determine,
    marks,
    ml_scorer,
    ocr,
    propose,
    propose_lookup,
    runner,
    scan_store,
    segment,
)

from tests.timing import budget

_EMPTY_WORDS: ocr.WordLists = {"keywords": [], "weak": [], "paired": [], "suppress": []}


def _save_page(tmp_path: Path, name: str, arr: np.ndarray) -> tuple[str, str, tuple[int, int]]:
    p = tmp_path / name
    Image.fromarray(arr, "RGB").save(p, "PNG")
    return str(p), name, (arr.shape[1], arr.shape[0])


def _make_art(h: int, w: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(30, 220, size=(h, w, 3), dtype=np.uint8)


def _opts(*, write_nothing: bool = True, max_rounds: int = runner.MAX_ROUNDS) -> runner.RunOptions:
    return runner.RunOptions(
        series_key="s",
        chapter_id=1,
        content_digest="abc",
        decided_at="2026-01-01T00:00:00Z",
        words=_EMPTY_WORDS,
        write_nothing=write_nothing,
        max_rounds=max_rounds,
    )


@budget(load="fs")
def test_runner_two_pass_clean_chapter_done_with_dossier(tmp_path: Path):
    p, n, s = _save_page(tmp_path, "001.png", _make_art(300, 200, seed=1))
    seg = segment.segment_chapter([p], [n], [s], layout="pages", aspects=(1.5,))
    dec = decision_store.Decisions.of_index(decision_store.Index([], []), "s")
    opts = _opts()._replace(series_aspects=(1.5,))
    scan = runner.scan_chapter(seg, dec, opts)
    res = runner.run_chapter(seg, dec, opts, scan=scan)
    assert res.status == "done", f"expected done, got {res.status} ({res.reason})"
    assert res.edit is not None
    assert res.dossier is not None
    assert res.dossier.document["edit"] == {
        "version": res.edit["version"],
        "ops": list(res.edit["ops"]),
    }


@budget(load="fs")
def test_runner_waiting_when_unit_proposed_and_undecided(tmp_path: Path):
    p1, n1, s1 = _save_page(tmp_path, "001.png", _make_art(200, 200, seed=2))
    p2, n2, s2 = _save_page(tmp_path, "002.png", _make_art(200, 200, seed=3))
    seg = segment.segment_chapter([p1, p2], [n1, n2], [s1, s2], layout="pages")
    dec = decision_store.Decisions.of_index(decision_store.Index([], []), "s")
    words: ocr.WordLists = {"keywords": ["discord"], "weak": [], "paired": [], "suppress": []}
    opts = _opts()._replace(
        words=words, ocr_fn=lambda ims: ["join our discord server" for _ in ims], write_nothing=False
    )
    res = runner.run_chapter(seg, dec, opts)
    assert res.status == "waiting"
    assert res.rounds == 1
    assert res.dossier is None
    assert res.edit is None
    assert res.waiting_keys
    assert any(kind == "wording" for kind, _ in res.waiting_keys)
    # write_nothing=True (used by source_sample) returns a partial edit alongside waiting_keys.
    partial = runner.run_chapter(seg, dec, opts._replace(write_nothing=True))
    assert partial.status == "waiting"
    assert partial.edit is not None
    assert partial.waiting_keys == res.waiting_keys


@budget(load="fs")
def test_runner_decided_junk_page_removed_and_keeps_other_page(tmp_path: Path):
    p1, n1, s1 = _save_page(tmp_path, "001.png", _make_art(200, 200, seed=10))
    p2, n2, s2 = _save_page(tmp_path, "002.png", _make_art(200, 200, seed=11))
    seg = segment.segment_chapter([p1, p2], [n1, n2], [s1, s2], layout="pages")
    leaf0 = next(u for u in seg.units if u["kind"] == "leaf" and u["page_index"] == 0)
    row = decision_store.DecisionRow(
        id=9,
        series_key="s",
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
    idx = decision_store.Index([row], [(9, "signature", leaf0["signature"], None)])
    dec = decision_store.Decisions.of_index(idx, "s")
    res = runner.run_chapter(seg, dec, _opts())
    assert res.status == "done", f"expected done, got {res.status} ({res.reason})"
    assert res.edit is not None
    assert any(op["op"] == "remove_page" and op["page"] == 0 for op in res.edit["ops"])
    assert res.dossier is not None
    assert res.dossier.resolutions.get("removed", 0) >= 1


@budget(load="fs")
def test_runner_infill_audit_rendered_skipped_on_removed_and_requires_scratch(tmp_path: Path):
    # Use a controlled `art` paint placement in ScanChapterResult to verify audit lifecycle deterministically.
    # Keep a plain 240 region around the infill box with a dark mark inside and art elsewhere.
    p1_arr = np.full((120, 200, 3), 240, dtype=np.uint8)
    p1_arr[0:20, :] = _make_art(20, 200, seed=20)
    p1_arr[42:50, 82:98] = 20
    p1, n1, s1 = _save_page(tmp_path, "001.png", p1_arr)
    p2, n2, s2 = _save_page(tmp_path, "002.png", _make_art(120, 200, seed=21))
    seg = segment.segment_chapter([p1, p2], [n1, n2], [s1, s2], layout="pages", aspects=(0.6,))
    w, h = 20, 12
    luma = np.full((h, w), 255, dtype=np.uint8)
    mask = np.zeros((h, w), dtype=bool)
    luma[2 : h - 2, 2 : w - 2] = 20
    mask[2 : h - 2, 2 : w - 2] = True
    badge = badges.Badge(luma=luma, mask=mask, width=200, fill=None, shape=False)
    raw_kv = "|".join(badge.key_text().split("|")[:2])
    row = decision_store.DecisionRow(
        id=30,
        series_key="s",
        nature="junk",
        determiner="human",
        subject=None,
        origin=None,
        tags=(),
        command=None,
        found_by="search",
        resolves=None,
        images=None,
        decided_at="2026-01-01T00:00:00Z",
        retired_by=None,
        superseded_by=None,
        active=True,
        geometry=json.dumps({"fill": None, "shape": False, "infill": True}),
    )
    dec = decision_store.Decisions.of_index(
        decision_store.Index([row], [(30, "template", raw_kv, None)]),
        "s",
    )
    tpl = next(iter(dec.search_templates().values()))
    p_box = (78, 38, 102, 54)
    p_mask = images.mask_text(np.ones((16, 24), dtype=bool))
    placement: propose_lookup.Placement = {
        "id": 1_000_100,
        "kind": "placement",
        "template_id": tpl.template_id,
        "decision_id": 30,
        "key_value": raw_kv,
        "page": 0,
        "tight": (80, 40, 100, 52),
        "box": p_box,
        "rows": (40, 52),
        "fill": (240, 240, 240),
        "ring_frac": 0.5,
        "ground": "art",
        "tpl_kind": "paint",
        "pad_top": 0,
        "pad_bottom": 0,
        "shape": False,
        "mask": p_mask,
        "flat": False,
        "infill": True,
        "parent": None,
    }
    extras = propose_lookup.PageScanExtras((placement,), (), (), {})
    scan = runner.ScanChapterResult(
        seg=seg,
        extras=extras,
        evidence={},
        sightings=(),
        repeating=propose_lookup.RepeatingResult((), None, frozenset()),
        skipped_ocr_ids=frozenset(),
    )

    # write_nothing=True skips audit PNG writes.
    base_opts = _opts(write_nothing=True)._replace(series_aspects=(0.6,))
    res_wn = runner.run_chapter(seg, dec, base_opts, scan=scan)
    assert res_wn.status == "done"
    assert res_wn.dossier is not None
    assert res_wn.dossier.infill_audits == ()

    # write_nothing=False without scratch dir fails fast.
    with pytest.raises(ValueError, match="audit_scratch_dir"):
        runner.run_chapter(seg, dec, base_opts._replace(write_nothing=False), scan=scan)

    # write_nothing=False with scratch dir writes before.png / after.png and matching unit_no.
    scratch = tmp_path / "audit-scratch"
    opts_aud = base_opts._replace(write_nothing=False, audit_scratch_dir=scratch, audit_folder_prefix="1-1")
    res_aud = runner.run_chapter(seg, dec, opts_aud, scan=scan)
    assert res_aud.status == "done"
    assert res_aud.dossier is not None
    assert len(res_aud.dossier.infill_audits) == 1
    audit = res_aud.dossier.infill_audits[0]
    assert res_aud.dossier.judged_units[audit.unit_no].resolution == "infilled"
    assert (scratch / f"1-1-{audit.unit_no}" / "before.png").is_file()
    assert (scratch / f"1-1-{audit.unit_no}" / "after.png").is_file()
    # Verify images.paint_blank output was actually saved (after differs from before inside the mask).
    before_arr = np.asarray(Image.open(scratch / f"1-1-{audit.unit_no}" / "before.png").convert("RGB"))
    after_arr = np.asarray(Image.open(scratch / f"1-1-{audit.unit_no}" / "after.png").convert("RGB"))
    assert before_arr.shape == p1_arr.shape == after_arr.shape, "audit crops include clamped surrounding context"
    assert not np.array_equal(before_arr, after_arr), "infill audit after.png must reflect painted pixels"

    # Removing page 0 suppresses the infill audit completely.
    leaf0 = next(u for u in seg.units if u["kind"] == "leaf" and u["page_index"] == 0)
    rm_row = row._replace(id=31, found_by=None, geometry=None)
    dec_rm = decision_store.Decisions.of_index(
        decision_store.Index(
            [row, rm_row], [(30, "template", raw_kv, None), (31, "signature", leaf0["signature"], None)]
        ),
        "s",
    )
    res_rm = runner.run_chapter(seg, dec_rm, opts_aud, scan=scan)
    assert res_rm.status == "done"
    assert res_rm.dossier is not None
    assert res_rm.dossier.infill_audits == ()


@budget(load="pure")
def test_render_infill_audit_pair_pads_clamps_and_matches_full_page_inpaint():
    rng = np.random.default_rng(7)
    arr = rng.integers(30, 230, size=(520, 600, 3), dtype=np.uint8)
    page = Image.fromarray(arr, "RGB")
    pad = runner.INFILL_AUDIT_PAD
    assert pad >= images.INPAINT_CONTEXT

    cases = [
        # interior box: full pad on all 4 sides
        ((220, 200, 280, 240), (60 + 2 * pad, 40 + 2 * pad)),
        # top-left edge box: clamped at (0, 0)
        ((0, 0, 50, 40), (50 + pad, 40 + pad)),
        # bottom-right edge box: clamped at (600, 520)
        ((550, 480, 600, 520), (50 + pad, 40 + pad)),
    ]
    for box, want_size in cases:
        x0, y0, x1, y1 = box
        bw, bh = x1 - x0, y1 - y0
        # Edge-touching mask so OpenCV Telea actually samples INPAINT_CONTEXT pixels outside `box`.
        m = np.ones((bh, bw), dtype=bool)
        mask = images.mask_text(m)
        before, after = runner.render_infill_audit_pair(page, box, mask)
        assert before.size == want_size
        assert after.size == want_size

        cx0 = max(0, x0 - pad)
        cy0 = max(0, y0 - pad)
        cx1 = min(page.width, x1 + pad)
        cy1 = min(page.height, y1 + pad)
        full_painted = images.paint_blank(arr, list(box), [0, 0, 0], mask, flat=False)
        assert np.array_equal(np.asarray(before), arr[cy0:cy1, cx0:cx1])
        assert np.array_equal(np.asarray(after), full_painted[cy0:cy1, cx0:cx1])

        before_arr = np.asarray(before)
        after_arr = np.asarray(after)
        assert not np.array_equal(before_arr, after_arr)
        outside = np.ones((before_arr.shape[0], before_arr.shape[1]), dtype=bool)
        outside[y0 - cy0 : y1 - cy0, x0 - cx0 : x1 - cx0] = False
        assert np.array_equal(before_arr[outside], after_arr[outside])


@budget(load="fs")
def test_runner_prunes_covered_spot_and_keeps_retired_sightings(tmp_path: Path):
    # A spot inside a removed page must be pruned so the chapter finishes done, not stuck waiting.
    p0, n0, s0 = _save_page(tmp_path, "001.png", _make_art(200, 200, seed=61))
    p1, n1, s1 = _save_page(tmp_path, "002.png", _make_art(200, 200, seed=62))
    seg = segment.segment_chapter([p0, p1], [n0, n1], [s0, s1], layout="pages", aspects=(1.0,))
    leaf0 = next(u for u in seg.units if u["kind"] == "leaf" and u["page_index"] == 0)
    rm_row = decision_store.DecisionRow(
        id=60,
        series_key="s",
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
        decision_store.Index([rm_row], [(60, "signature", leaf0["signature"], None)]),
        "s",
    )
    spot_key = _make_spot_key()
    covered_spot: propose_lookup.Spot = {
        "id": 1_000_400,
        "kind": "spot",
        "variant": 0,
        "reps": (spot_key,),
        "page": 0,
        "tight": (40, 40, 80, 80),
        "box": (36, 36, 84, 84),
        "rows": (40, 80),
        "fill": (255, 255, 255),
        "ring_frac": 1.0,
        "template": spot_key,
        "ground": "plain",
        "parent": leaf0["id"],
    }
    extras = propose_lookup.PageScanExtras((), (covered_spot,), ((1_000_400,),), {})
    scan = runner.ScanChapterResult(
        seg=seg,
        extras=extras,
        evidence={},
        sightings=(),
        repeating=propose_lookup.RepeatingResult((), None, frozenset()),
        skipped_ocr_ids=frozenset(),
    )
    res = runner.run_chapter(seg, dec, _opts()._replace(series_aspects=(1.0,)), scan=scan)
    assert res.status == "done", f"covered spot must not stall chapter in waiting, got {res.status}"
    assert any(s.key_kind == "signature" and s.key_value == leaf0["signature"] for s in res.sightings)


@budget(load="fs")
def test_runner_retired_content_block_stays_protected_from_inter_taken(tmp_path: Path, monkeypatch):
    # Strip with a tall content block [0, 460) split by two inner junk cut placements [80, 120) and [130, 170).
    # Keep [120, 130) uniform flat grey (skipped by segment) and [170, 420) >= BESIDE_HEIGHT_MAX so the run
    # finishes `done` while asserting top_block's rows remain in cleanup's protected_ranges.
    arr = np.full((520, 200, 3), 255, dtype=np.uint8)
    arr[0:420, :] = _make_art(420, 200, seed=71)
    arr[80:120, :] = 255
    arr[90:110, 80:120] = 20
    arr[120:130, :] = 128
    arr[130:170, :] = 255
    arr[140:160, 80:120] = 20
    p, n, s = _save_page(tmp_path, "001.png", arr)
    seg = segment.segment_chapter([p], [n], [s], layout="strip")
    top_block = max((u for u in seg.units if u["kind"] == "block"), key=lambda u: u["rows"][1] - u["rows"][0])

    luma = np.full((20, 40), 255, dtype=np.uint8)
    bmask = np.zeros((20, 40), dtype=bool)
    luma[2:18, 2:38] = 20
    bmask[2:18, 2:38] = True
    badge = badges.Badge(luma=luma, mask=bmask, width=200, fill=None, shape=False)
    raw_kv = "|".join(badge.key_text().split("|")[:2])

    content_row = decision_store.DecisionRow(
        id=70,
        series_key="s",
        nature="content",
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
    cut_row = content_row._replace(
        id=71,
        nature="junk",
        found_by="search",
        geometry=json.dumps({"kind": "cut", "pad_top": 10, "pad_bottom": 10}),
    )
    dec = decision_store.Decisions.of_index(
        decision_store.Index(
            [content_row, cut_row],
            [(70, "signature", top_block["signature"], None), (71, "template", raw_kv, None)],
        ),
        "s",
    )
    tpl = next(iter(dec.search_templates().values()))
    p1: propose_lookup.Placement = {
        "id": 1_000_500,
        "kind": "placement",
        "template_id": tpl.template_id,
        "decision_id": 71,
        "key_value": raw_kv,
        "page": 0,
        "tight": (80, 90, 120, 110),
        "box": (80, 90, 120, 110),
        "rows": (80, 120),
        "fill": (255, 255, 255),
        "ring_frac": 1.0,
        "ground": "own",
        "tpl_kind": "cut",
        "pad_top": 10,
        "pad_bottom": 10,
        "shape": False,
        "mask": "",
        "flat": True,
        "infill": False,
        "parent": top_block["id"],
    }
    p2: propose_lookup.Placement = {
        **p1,
        "id": 1_000_501,
        "tight": (80, 140, 120, 160),
        "box": (80, 140, 120, 160),
        "rows": (130, 170),
    }
    extras = propose_lookup.PageScanExtras((p1, p2), (), (), {})
    scan = runner.ScanChapterResult(
        seg=seg,
        extras=extras,
        evidence={},
        sightings=(),
        repeating=propose_lookup.RepeatingResult((), None, frozenset()),
        skipped_ocr_ids=frozenset(),
    )
    seen_protected: list[tuple[int, int]] = []
    real_clean = cleanup.clean

    def _spy_clean(cv, cs, ops, taken, opts=None):
        if opts is not None:
            seen_protected.extend(opts.protected_ranges)
        return real_clean(cv, cs, ops, taken, opts)

    monkeypatch.setattr(cleanup, "clean", _spy_clean)
    res = runner.run_chapter(seg, dec, _opts(), scan=scan)
    assert res.status == "done", f"expected done, got {res.status} ({res.waiting_keys})"
    assert top_block["rows"] in seen_protected, "retired content block must stay in protected_ranges"
    assert res.edit is not None
    inter = [
        op
        for op in res.edit["ops"]
        if op["op"] == "remove_rows" and op["cause"]["kind"] == "cleanup" and op["cause"]["reason"] == "inter_taken"
    ]
    assert inter == [], f"retired content block must stay protected from inter_taken, got {inter}"


@budget(load="fs")
def test_runner_preserves_credit_start_after_retiring_last_zone_junk(tmp_path: Path):
    # Strip whose last zone holds decided junk block A, then a void > BESIDE_GAP_MAX, then undecided block C.
    # Round 1 removes & retires A; Round 2 must still propose C via persisted credit_start (Neon #2).
    arr = np.full((640, 200, 3), 255, dtype=np.uint8)
    arr[0:180, :] = _make_art(180, 200, seed=81)
    # Void [180, 360) -> both blocks below sit squarely in the 'last' zone (midpoint 320).
    arr[360:420, :] = _make_art(60, 200, seed=82)  # block A (decided junk -> anchors credit_start)
    # Void [420, 500) (80 px > BESIDE_GAP_MAX at 200 px width = 16 px)
    arr[500:580, :] = _make_art(80, 200, seed=83)  # block C (undecided)
    p, n, s = _save_page(tmp_path, "001.png", arr)
    seg = segment.segment_chapter([p], [n], [s], layout="strip")
    blocks = sorted((u for u in seg.units if u["kind"] == "block"), key=lambda u: u["rows"][0])
    assert len(blocks) == 3, f"expected 3 strip blocks, got {[(b['id'], b['rows']) for b in blocks]}"
    blk_a, blk_c = blocks[1], blocks[2]
    assert blk_a["zone"] == "last"
    assert blk_c["zone"] == "last"

    junk_row = decision_store.DecisionRow(
        id=80,
        series_key="s",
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
        decision_store.Index([junk_row], [(80, "signature", blk_a["signature"], None)]),
        "s",
    )
    res = runner.run_chapter(seg, dec, _opts())
    assert res.status == "waiting", f"block C must still be proposed via credit_start, got {res.status}"
    assert ("signature", blk_c["signature"]) in res.waiting_keys


@budget(load="fs")
def test_runner_non_convergence_and_max_rounds_return_needs_human(tmp_path: Path, monkeypatch):
    p, n, s = _save_page(tmp_path, "001.png", _make_art(200, 200, seed=31))
    seg = segment.segment_chapter([p], [n], [s], layout="pages")
    dec = decision_store.Decisions.of_index(decision_store.Index([], []), "s")

    def _boom(*_args, **_kwargs):
        msg = "stuck loop"
        raise propose.NonConvergenceError(msg)

    monkeypatch.setattr(propose, "run", _boom)
    res = runner.run_chapter(seg, dec, _opts())
    assert res.status == "needs_human"
    assert "stuck loop" in (res.reason or "")

    # MAX_ROUNDS=0 immediately reports needs_human.
    res_cap = runner.run_chapter(seg, dec, _opts(max_rounds=0))
    assert res_cap.status == "needs_human"
    assert "MAX_ROUNDS" in (res_cap.reason or "")


def _make_spot_key(red: int = 220) -> str:
    rgb = np.full((10, 10, 3), (red, 20, 20), dtype=np.uint8)
    mask = np.ones((10, 10), dtype=bool)
    return marks.Template(rgb, mask).key_text()


@budget(load="fs")
def test_runner_resegments_partial_leaf_and_reparents_overlay(tmp_path: Path):
    # Drive public runner.run_chapter with a remembered cut removing the top band and a spot inside the bottom half.
    arr = np.full((300, 200, 3), 255, dtype=np.uint8)
    arr[10:30, 80:120] = 20
    arr[120:280, 10:190] = _make_art(160, 180, seed=42)
    p, n, s = _save_page(tmp_path, "001.png", arr)
    seg = segment.segment_chapter([p], [n], [s], layout="pages", aspects=(1.5,))
    leaf = next(u for u in seg.units if u["kind"] == "leaf")
    luma = np.full((12, 20), 255, dtype=np.uint8)
    bmask = np.zeros((12, 20), dtype=bool)
    luma[2:10, 2:18] = 20
    bmask[2:10, 2:18] = True
    badge = badges.Badge(luma=luma, mask=bmask, width=200, fill=None, shape=False)
    raw_kv = "|".join(badge.key_text().split("|")[:2])
    cut_row = decision_store.DecisionRow(
        id=40,
        series_key="s",
        nature="junk",
        determiner="human",
        subject=None,
        origin=None,
        tags=(),
        command=None,
        found_by="search",
        resolves=None,
        images=None,
        decided_at="2026-01-01T00:00:00Z",
        retired_by=None,
        superseded_by=None,
        active=True,
        geometry=json.dumps({"kind": "cut", "pad_top": 10, "pad_bottom": 10}),
    )
    dec = decision_store.Decisions.of_index(
        decision_store.Index([cut_row], [(40, "template", raw_kv, None)]),
        "s",
    )
    tpl = next(iter(dec.search_templates().values()))
    cut_p: propose_lookup.Placement = {
        "id": 1_000_200,
        "kind": "placement",
        "template_id": tpl.template_id,
        "decision_id": 40,
        "key_value": raw_kv,
        "page": 0,
        "tight": (80, 10, 120, 30),
        "box": (80, 10, 120, 30),
        "rows": (0, 40),
        "fill": (255, 255, 255),
        "ring_frac": 1.0,
        "ground": "own",
        "tpl_kind": "cut",
        "pad_top": 10,
        "pad_bottom": 10,
        "shape": False,
        "mask": "",
        "flat": True,
        "infill": False,
        "parent": leaf["id"],
    }
    spot_key = _make_spot_key()
    spot: propose_lookup.Spot = {
        "id": 1_000_201,
        "kind": "spot",
        "variant": 0,
        "reps": (spot_key,),
        "page": 0,
        "tight": (50, 150, 70, 170),
        "box": (45, 145, 75, 175),
        "rows": (150, 170),
        "fill": (255, 255, 255),
        "ring_frac": 1.0,
        "template": spot_key,
        "ground": "plain",
        "parent": leaf["id"],
    }
    extras = propose_lookup.PageScanExtras((cut_p,), (spot,), ((1_000_201,),), {})
    scan = runner.ScanChapterResult(
        seg=seg,
        extras=extras,
        evidence={},
        sightings=(),
        repeating=propose_lookup.RepeatingResult((), None, frozenset()),
        skipped_ocr_ids=frozenset(),
    )
    res = runner.run_chapter(seg, dec, _opts()._replace(series_aspects=(1.5,)), scan=scan)
    assert res.status == "waiting"
    assert ("template", spot_key) in res.waiting_keys


@budget(load="fs")
def test_propose_precomputed_extras_prior_judgements_spot_reasons_and_rule2_guard(tmp_path: Path):
    arr = np.full((300, 200, 3), 255, dtype=np.uint8)
    arr[0:60, :] = 20
    arr[120:280, :] = _make_art(160, 200, seed=55)
    p, n, s = _save_page(tmp_path, "001.png", arr)
    seg = segment.segment_chapter([p], [n], [s], layout="pages", aspects=(1.5,))
    dec = decision_store.Decisions.of_index(decision_store.Index([], []), "s")
    spot_key = _make_spot_key()
    spot: propose_lookup.Spot = {
        "id": 1_000_300,
        "kind": "spot",
        "variant": 0,
        "reps": (spot_key,),
        "page": 0,
        "tight": (40, 140, 80, 170),
        "box": (36, 136, 84, 174),
        "rows": (140, 170),
        "fill": (255, 255, 255),
        "ring_frac": 1.0,
        "template": spot_key,
        "ground": "plain",
        "parent": None,
    }
    extras = propose_lookup.PageScanExtras((), (spot,), ((1_000_300,),), {})
    words: ocr.WordLists = {"keywords": ["discord"], "weak": [], "paired": [], "suppress": []}
    p_res = propose.run(
        seg.cv,
        seg.units,
        dec,
        propose.ProposeOptions(
            words=words,
            ocr_fn=lambda ims: ["discord credit" for _ in ims],
            precomputed_extras=extras,
        ),
    )
    assert 1_000_300 in p_res.proposals
    assert propose.REASON_KEYWORD in p_res.proposals[1_000_300].reasons

    # Prior judgement carries through into lookup without re-proposing the unit.
    leaf = next(u for u in seg.units if u["kind"] == "leaf")
    prior = {leaf["id"]: propose_lookup.Judgement("content", "human", 77, "signature", "own")}
    p_prior = propose.run(
        seg.cv,
        seg.units,
        dec,
        propose.ProposeOptions(words=words, precomputed_extras=extras, prior_judgements=prior),
    )
    assert p_prior.lookup.judgements[leaf["id"]].decision_id == 77
    assert leaf["id"] not in p_prior.proposals

    # Determine Rule 2 skips a block that has a content child block.
    det = determine.apply_rules(seg.cv, seg.units, p_prior, words)
    assert det.rule_judgements == {}


@budget(load="fs")
def test_waiting_units_dedupes_cluster_spot_reps_and_keeps_proposal_count(tmp_path: Path):
    arr = np.full((300, 200, 3), 255, dtype=np.uint8)
    arr[120:280, :] = _make_art(160, 200, seed=56)
    p, n, s = _save_page(tmp_path, "001.png", arr)
    seg = segment.segment_chapter([p], [n], [s], layout="pages", aspects=(1.5,))
    dec = decision_store.Decisions.of_index(decision_store.Index([], []), "s")
    rep_a = _make_spot_key(20)
    rep_b = _make_spot_key(60)
    own_a = _make_spot_key(90)
    own_b = _make_spot_key(120)
    s1: propose_lookup.Spot = {
        "id": 1_000_401,
        "kind": "spot",
        "variant": 0,
        "reps": (rep_a, rep_b),
        "page": 0,
        "tight": (10, 10, 30, 30),
        "box": (5, 5, 35, 35),
        "rows": (10, 30),
        "fill": (255, 255, 255),
        "ring_frac": 1.0,
        "template": own_a,
        "ground": "plain",
        "parent": None,
    }
    s2: propose_lookup.Spot = {
        **s1,
        "id": 1_000_402,
        "tight": (50, 10, 70, 30),
        "box": (45, 5, 75, 35),
        "template": own_b,
    }
    extras = propose_lookup.PageScanExtras((), (s1, s2), ((1_000_401, 1_000_402),), {})
    scan = runner.ScanChapterResult(
        seg=seg,
        extras=extras,
        evidence={},
        sightings=(),
        repeating=propose_lookup.RepeatingResult((), None, frozenset()),
        skipped_ocr_ids=frozenset(),
    )
    res = runner.run_chapter(seg, dec, _opts()._replace(series_aspects=(1.5,)), scan=scan)
    assert res.status == "waiting"
    assert res.proposal_count == 2
    assert res.waiting_units == (
        runner.WaitingUnit(unit_kind="spot", spot_template=rep_a),
        runner.WaitingUnit(unit_kind="spot", spot_template=rep_b),
    )
    assert res.waiting_keys == (("template", rep_a), ("template", rep_b))


@budget(load="fs")
def test_waiting_question_carries_d58_chapters_page_end_and_semantic_fields(tmp_path: Path):
    """`WaitingQuestion` populates D58 `chapters` (from sightings), `page_end`, deduped `cited`, and semantic flags."""
    p1, n1, s1 = _save_page(tmp_path, "001.png", _make_art(300, 200, seed=71))
    p2, n2, s2 = _save_page(tmp_path, "002.png", _make_art(300, 200, seed=72))
    seg = segment.segment_chapter([p1, p2], [n1, n2], [s1, s2], layout="pages")
    leaf0 = next(u for u in seg.units if u["kind"] == "leaf" and u["page_index"] == 0)
    dec = decision_store.Decisions.of_index(decision_store.Index([], []), "s")
    sightings = scan_store.SightingIndex(
        [
            ("ch-1", "signature", leaf0["signature"]),
            ("ch-2", "signature", leaf0["signature"]),
        ]
    )

    def _embed(_im: Image.Image) -> np.ndarray:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

    def _sem(_emb: np.ndarray, kind: str) -> ml_scorer.SemanticHit | None:
        if kind == "leaf":
            return ml_scorer.SemanticHit(["CLIP similarity to decision 55 (s)"], [55, 55], own_series=True)
        return None

    opts = _opts()._replace(
        write_nothing=False,
        embed_fn=_embed,
        semantic_fn=_sem,
        sightings=sightings,
        current_identity="ch-3",
    )
    res = runner.run_chapter(seg, dec, opts)
    assert res.status == "waiting"
    q = next(wq for wq in res.questions if wq.key_value == leaf0["signature"])
    assert q.chapters == 3
    assert q.page_end == leaf0["page_end"]
    assert q.cited == (55,)
    assert q.semantic_own_series is True
    assert q.semantic_reasons == ("CLIP similarity to decision 55 (s)",)


@budget(load="fs")
def test_waiting_question_inherits_semantic_fields_from_margined_leaf_block_when_leaf_ev_missing(tmp_path: Path):
    """When a body margined leaf has no own `UnitEvidence`, its lifted semantic question pulls block semantic fields."""
    arr = np.full((1200, 1000, 3), 255, dtype=np.uint8)
    arr[220:680, 100:900] = _make_art(460, 800, seed=88)
    p, n, s = _save_page(tmp_path, "001.png", arr)
    seg = segment.segment_chapter([p], [n], [s], layout="pages")
    leaf = next(u for u in seg.units if u["kind"] == "leaf")
    blk: segment.Unit = {
        "id": 9001,
        "kind": "block",
        "rows": (220, 680),
        "box": (100, 220, 900, 680),
        "pages": [{"page": 0, "y0": 220, "y1": 680}],
        "zone": "body",
        "ground": "own",
        "signature": images.sig_to_str(((0x1234_5678_9ABC_DEF0,), 1.7)),
        "parent": leaf["id"],
        "members": [],
        "page_index": None,
        "page_end": None,
        "seams": [],
    }
    leaf_body: segment.Unit = {**leaf, "zone": "body", "members": [blk["id"]]}
    seg_body = segment.SegmentResult(seg.version, seg.cv, seg.canvas_seams, (leaf_body, blk), seg.extra_splits)
    emb_b64 = ml_scorer.encode_embedding(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32).astype(np.float16).tobytes())
    blk_ev = propose.UnitEvidence(
        ocr_text="",
        wording=None,
        unit_height=460,
        text_hits=(),
        domain_hit=False,
        qr_urls=(),
        qr_junk=False,
        clip_b64=emb_b64,
        semantic_hit=False,
        semantic_reasons=(),
        band_metrics=None,
    )
    scan = runner.ScanChapterResult(
        seg=seg_body,
        extras=propose_lookup.PageScanExtras((), (), (), {}),
        evidence={blk["id"]: blk_ev},
        sightings=(),
        repeating=propose_lookup.RepeatingResult((), None, frozenset()),
        skipped_ocr_ids=frozenset(),
    )
    dec = decision_store.Decisions.of_index(decision_store.Index([], []), "s")
    opts = _opts()._replace(
        write_nothing=False,
        semantic_fn=lambda _emb, kind: (
            ml_scorer.SemanticHit(["CLIP similarity to decision 88 (s)"], [88], own_series=True)
            if kind == "block"
            else None
        ),
    )
    res = runner.run_chapter(seg_body, dec, opts, scan=scan)
    assert res.status == "waiting"
    q = next(wq for wq in res.questions if wq.key_value == leaf_body["signature"])
    assert q.cited == (88,)
    assert q.semantic_own_series is True
    assert q.semantic_reasons == ("CLIP similarity to decision 88 (s)",)


@budget(load="fs", seconds=2)
def test_runner_round2_keeps_retired_junk_child_masked_on_pages_leaf(tmp_path: Path):
    """Round 2 keeps a retired junk child block masked on its pages leaf so removed banner text is not re-read."""
    arr = np.full((780, 400, 3), 255, dtype=np.uint8)
    # Top junk block [10, 110) textured bright red (signable banner) separated by a >= 20 px white void.
    banner = _make_art(100, 360, seed=55)
    banner[:, :, 0] = 220
    banner[:, :, 1] = np.minimum(banner[:, :, 1], 40)
    banner[:, :, 2] = np.minimum(banner[:, :, 2], 40)
    arr[10:110, 20:380] = banner
    # Bottom story art [180, 760) -> after removing top banner + blank gap, [600, 670] covers 600 (1.5 aspect).
    arr[180:760, 20:380] = _make_art(580, 360, seed=77)
    p1, n1, s1 = _save_page(tmp_path, "001.png", arr)
    seg = segment.segment_chapter([p1], [n1], [s1], layout="pages", aspects=(1.5,))
    leaf = next(u for u in seg.units if u["kind"] == "leaf")
    blocks = sorted((u for u in seg.units if u["kind"] == "block"), key=lambda u: u["rows"][0])
    assert len(blocks) == 2
    top_blk = blocks[0]
    junk_row = decision_store.DecisionRow(
        id=501,
        series_key="s",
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
        decision_store.Index([junk_row], [(501, "signature", top_blk["signature"], None)]),
        "s",
    )
    words: ocr.WordLists = {"keywords": ["read at"], "weak": [], "paired": [], "suppress": []}
    seen_top_red: list[float] = []

    def _ocr(ims: Sequence[Image.Image]) -> list[str]:
        out: list[str] = []
        for im in ims:
            rgb = np.asarray(im.convert("RGB"))
            if rgb.shape[0] == leaf["rows"][1] - leaf["rows"][0]:
                top = rgb[10:110, 20:380]
                red_frac = float(((top[:, :, 0] > 180) & (top[:, :, 1] < 60)).mean())
                seen_top_red.append(red_frac)
                out.append("read at example.com" if red_frac > 0.1 else "clean story")
            else:
                red_frac = float(((rgb[:, :, 0] > 180) & (rgb[:, :, 1] < 60)).mean())
                out.append("read at example.com" if red_frac > 0.1 else "clean story")
        return out

    opts = _opts()._replace(words=words, ocr_fn=_ocr, write_nothing=False)
    res = runner.run_chapter(seg, dec, opts)
    assert seen_top_red, "leaf OCR should have run"
    assert all(r < 0.01 for r in seen_top_red), f"Round 2 leaf OCR saw unmasked removed banner pixels: {seen_top_red}"
    assert res.status == "done", f"expected done (no spurious leaf proposal), got {res.status} ({res.reason})"


@budget(load="fs")
def test_runner_round2_does_not_self_mask_already_removed_junk_leaf(tmp_path: Path):
    """A junk leaf removed in Round 1 is not self-masked in Round 2 (keeps own-wording judgement and avoids re-OCR)."""
    p1, n1, s1 = _save_page(tmp_path, "001.png", _make_art(300, 300, seed=91))
    p2, n2, s2 = _save_page(tmp_path, "002.png", _make_art(300, 300, seed=92))
    seg = segment.segment_chapter([p1, p2], [n1, n2], [s1, s2], layout="pages", aspects=(1.0,))
    leaf = next(u for u in seg.units if u["kind"] == "leaf" and u["page_index"] == 0)
    leaf_kept = next(u for u in seg.units if u["kind"] == "leaf" and u["page_index"] == 1)
    wording = "subscribe to our discord server for daily updates"
    own_wording_row = decision_store.DecisionRow(
        id=601,
        series_key="s",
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
    agree_sig_row = decision_store.DecisionRow(
        id=602,
        series_key="other-series",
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
    keep_row = decision_store.DecisionRow(
        id=603,
        series_key="s",
        nature="content",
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
        decision_store.Index(
            [own_wording_row, agree_sig_row, keep_row],
            [
                (601, "wording", wording, 1000),
                (602, "signature", leaf["signature"], None),
                (603, "signature", leaf_kept["signature"], None),
            ],
        ),
        "s",
    )
    leaf_ocr_calls = 0

    def _ocr(ims: Sequence[Image.Image]) -> list[str]:
        nonlocal leaf_ocr_calls
        out: list[str] = []
        for im in ims:
            if im.height == 300:
                leaf_ocr_calls += 1
            arr_im = np.asarray(im.convert("RGB"))
            is_blank = bool((arr_im.max() - arr_im.min()) < 5)
            out.append("" if is_blank else wording)
        return out

    opts = _opts()._replace(ocr_fn=_ocr, write_nothing=False)
    res = runner.run_chapter(seg, dec, opts)
    assert res.status == "done"
    assert res.rounds == 2
    assert res.dossier is not None
    leaf_ju = next(ju for ju in res.dossier.judged_units if ju.key_kind == "wording" and ju.key_value == wording)
    assert leaf_ju.decision_id == 601, f"expected own-wording decision 601, got {leaf_ju}"
    assert leaf_ocr_calls == 1, f"removed junk leaf must reuse Round 1 cached evidence (got {leaf_ocr_calls} OCR calls)"
