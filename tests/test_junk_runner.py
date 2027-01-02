"""Unit tests for `manga_pipeline.junk.runner` (2-pass scan + multi-round loop)."""

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
from PIL import Image

from manga_pipeline import edit, images
from manga_pipeline.junk import (
    badges,
    canvas,
    cleanup,
    decision_store,
    determine,
    marks,
    ml_scorer,
    ocr,
    ocr_stamps,
    offer,
    outcome,
    propose,
    propose_lookup,
    runner,
    scan_store,
    segment,
    subsplit,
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
        ml_audit_keep_every=10,
        ml_audit_junk_every=20,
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


def _infill_audit_fixture(tmp_path: Path):
    """Build a 2-page segmented chapter with 1 art-ground infill placement on page 0."""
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
    dec = decision_store.Decisions.of_index(decision_store.Index([row], [(30, "template", raw_kv, None)]), "s")
    tpl = next(iter(dec.search_templates().values()))
    placement: propose_lookup.Placement = {
        "id": 1_000_100,
        "kind": "placement",
        "template_id": tpl.template_id,
        "decision_id": 30,
        "key_value": raw_kv,
        "page": 0,
        "tight": (80, 40, 100, 52),
        "box": (78, 38, 102, 54),
        "rows": (40, 52),
        "fill": (240, 240, 240),
        "ring_frac": 0.5,
        "ground": "art",
        "tpl_kind": "paint",
        "pad_top": 0,
        "pad_bottom": 0,
        "shape": False,
        "mask": images.mask_text(np.ones((16, 24), dtype=bool)),
        "flat": False,
        "infill": True,
        "parent": None,
    }
    scan = runner.ScanChapterResult(
        seg=seg,
        extras=propose_lookup.PageScanExtras((placement,), (), (), {}),
        evidence={},
        sightings=(),
        repeating=propose_lookup.RepeatingResult((), None, frozenset()),
        skipped_ocr_ids=frozenset(),
    )
    return p1_arr, seg, row, raw_kv, dec, scan


@budget(load="fs")
def test_runner_infill_audit_row_skipped_on_removed_and_requires_folder_prefix(tmp_path: Path):
    """A surviving infill gets a row with its unit, decision and folder; write_nothing or a removed page gives none."""
    _p1_arr, seg, row, raw_kv, dec, scan = _infill_audit_fixture(tmp_path)

    base_opts = _opts(write_nothing=True)._replace(series_aspects=(0.6,))
    res_wn = runner.run_chapter(seg, dec, base_opts, scan=scan)
    assert res_wn.status == "done"
    assert res_wn.dossier is not None
    assert res_wn.dossier.infill_audits == ()

    with pytest.raises(ValueError, match="audit_folder_prefix"):
        runner.run_chapter(seg, dec, base_opts._replace(write_nothing=False), scan=scan)

    opts_aud = base_opts._replace(write_nothing=False, audit_folder_prefix="1-1")
    res_aud = runner.run_chapter(seg, dec, opts_aud, scan=scan)
    assert res_aud.status == "done"
    assert res_aud.dossier is not None
    assert len(res_aud.dossier.infill_audits) == 1
    audit = res_aud.dossier.infill_audits[0]
    assert res_aud.dossier.judged_units[audit.unit_no].resolution == "infilled"
    assert (audit.decision_id, audit.images) == (30, f"infill-audit/1-1-{audit.unit_no}")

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
    # Round 1 removes & retires A; Round 2 must still propose C via persisted credit_start.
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
    """`WaitingQuestion` populates `chapters` (from sightings), `page_end`, deduped `cited`, and semantic flags."""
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


def _pattern_art(h: int, w: int, seed_bias: int = 0) -> np.ndarray:
    rows = np.arange(h, dtype=np.int32)[:, None]
    cols = np.arange(w, dtype=np.int32)[None, :]
    base = ((rows * 17 + cols * 7 + seed_bias * 23) % 140 + 50).astype(np.uint8)
    return np.stack([base, ((base.astype(np.int32) + 25) % 200).astype(np.uint8), base], axis=-1)


def _dec_row(did: int, nature: str, *, series_key: str = "s", determiner: str = "human") -> decision_store.DecisionRow:
    return decision_store.DecisionRow(
        id=did,
        series_key=series_key,
        nature=nature,
        determiner=determiner,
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


def _subsplit_strip_seg(tmp_path: Path, name: str = "001.png") -> segment.SegmentResult:
    # 1000 px wide (at ocr.WIDTH) x 800 px tall with white gutter at [180, 204) -> split_row 192.
    # Use a width=500 image scaled 2x so synthetic PNG stays small & fast.
    arr = _pattern_art(400, 500, seed_bias=3)
    arr[90:102] = 255
    p, n, s = _save_page(tmp_path, name, arr)
    return segment.segment_chapter([p], [n], [s], layout="strip")


def _banner_lines(banner: str) -> Callable[[Image.Image], list[ocr.Line]]:
    """Return a reader of `_subsplit_strip_seg`'s block, or of what lies below its banner."""
    return lambda im: [(20, 40, banner), (200, 220, "story")] if im.height >= 350 else [(100, 120, "story")]


@budget(load="fs")
def test_runner_subsplit_disabled_when_ocr_lines_fn_none(tmp_path: Path):
    seg = _subsplit_strip_seg(tmp_path)
    dec = decision_store.Decisions.of_index(decision_store.Index([], []), "s")
    words: ocr.WordLists = {"keywords": ["discord"], "weak": [], "paired": [], "suppress": []}
    opts = _opts()._replace(words=words, ocr_fn=lambda ims: ["discord" for _ in ims], ocr_lines_fn=None)
    res = runner.run_chapter(seg, dec, opts)
    assert res.status == "waiting"
    assert res.rounds == 1
    assert len(res.questions) == 1
    assert res.questions[0].rows == (0, 400)


@budget(load="fs")
def test_runner_subsplit_strip_asks_about_a_banner_and_handles_claude_junk_or_content(tmp_path: Path):
    seg = _subsplit_strip_seg(tmp_path)
    dec = decision_store.Decisions.of_index(decision_store.Index([], []), "s")
    words: ocr.WordLists = {"keywords": ["discord", "asuracomic.net"], "weak": [], "paired": [], "suppress": []}

    # Neither the banner's junk domain nor a stored junk wording that matches it removes it.
    def _domain_ocr(ims: Sequence[Image.Image]) -> list[str]:
        return [
            "asuracomic.net" if im.height < 120 else ("story" if im.height < 350 else "asuracomic.net story")
            for im in ims
        ]

    opts = _opts(write_nothing=False)._replace(
        words=words,
        ocr_fn=_domain_ocr,
        ocr_lines_fn=_banner_lines("asuracomic.net"),
    )
    for known in (dec, _decided(("junk", "wording", "asuracomic.net", 180))):
        res_domain = runner.run_chapter(seg, known, opts)
        assert res_domain.status == "waiting"
        assert [q.rows for q in res_domain.questions] == [(0, 90)]

    # Run 1 (keyword only, no stored decision): waits on the isolated banner (0, 90), NOT the whole (0, 400) block.
    words_kw: ocr.WordLists = {"keywords": ["discord"], "weak": [], "paired": [], "suppress": []}

    def _kw_ocr(ims: Sequence[Image.Image]) -> list[str]:
        return ["discord" if im.height < 120 else ("story" if im.height < 350 else "discord story") for im in ims]

    opts_kw = _opts(write_nothing=False)._replace(
        words=words_kw,
        ocr_fn=_kw_ocr,
        ocr_lines_fn=_banner_lines("discord"),
    )
    run1 = runner.run_chapter(seg, dec, opts_kw)
    assert run1.status == "waiting"
    assert len(run1.questions) == 1
    assert run1.questions[0].rows == (0, 90)
    banner_sig = run1.questions[0].key_value

    # Run 2 with Claude `junk` decision -> done removing only (0, 90).
    dec_junk = decision_store.Decisions.of_index(
        decision_store.Index([_dec_row(1, "junk")], [(1, "signature", banner_sig, None)]), "s"
    )
    run2_junk = runner.run_chapter(seg, dec_junk, opts_kw)
    assert run2_junk.status == "done", run2_junk.reason
    assert run2_junk.edit is not None
    assert any(op["op"] == "remove_rows" and op["rows"] == [0, 90] for op in run2_junk.edit["ops"])

    # Run 2 with Claude `content` decision (FP case) -> done with 0 removals.
    dec_keep = decision_store.Decisions.of_index(
        decision_store.Index([_dec_row(2, "content")], [(2, "signature", banner_sig, None)]), "s"
    )
    run2_keep = runner.run_chapter(seg, dec_keep, opts_kw)
    assert run2_keep.status == "done", run2_keep.reason
    assert run2_keep.edit is not None
    assert run2_keep.edit["ops"] == []


@budget(load="fs", seconds=2.0)
def test_runner_subsplit_respects_max_rounds_and_max_subsplits_cap(tmp_path: Path):
    seg = _subsplit_strip_seg(tmp_path)
    dec = decision_store.Decisions.of_index(decision_store.Index([], []), "s")
    words: ocr.WordLists = {"keywords": ["asuracomic.net"], "weak": [], "paired": [], "suppress": []}

    def _domain_ocr(ims: Sequence[Image.Image]) -> list[str]:
        return [
            "asuracomic.net" if im.height < 120 else ("story" if im.height < 350 else "asuracomic.net story")
            for im in ims
        ]

    opts = _opts(write_nothing=False, max_rounds=2)._replace(
        words=words,
        ocr_fn=_domain_ocr,
        ocr_lines_fn=_banner_lines("asuracomic.net"),
    )
    # max_rounds=2: round_no=1 > max_rounds - 2 (0) -> skips split cleanly, waits on whole block.
    res_r2 = runner.run_chapter(seg, dec, opts)
    assert res_r2.status == "waiting"
    assert res_r2.questions[0].rows == (0, 400)

    # max_rounds=3: splits on round 1 and asks about the banner alone.
    res_r3 = runner.run_chapter(seg, dec, opts._replace(max_rounds=3))
    assert res_r3.status == "waiting"
    assert [q.rows for q in res_r3.questions] == [(0, 90)]

    # MAX_SUBSPLITS cap: build 13 disjoint end-zone blocks with gutters; only MAX_SUBSPLITS (12) split.
    n_blocks = runner.MAX_SUBSPLITS + 1
    parts: list[np.ndarray] = []
    for i in range(n_blocks):
        blk = _pattern_art(200, 500, seed_bias=i)
        blk[50:62] = 255  # gutter inside each block
        parts.append(blk)
        parts.append(np.full((30, 500, 3), 255, dtype=np.uint8))  # void >= 25 px at width 500
    big_arr = np.concatenate(parts, axis=0)
    bp, bn, bs = _save_page(tmp_path, "many.png", big_arr)
    seg_many = segment.segment_chapter([bp], [bn], [bs], layout="strip")

    def _many_lines(im: Image.Image) -> list[ocr.Line]:
        return [(10, 25, "asuracomic.net"), (120, 140, "story")] if im.height > 160 else [(60, 80, "story")]

    def _many_ocr(ims: Sequence[Image.Image]) -> list[str]:
        return [
            "asuracomic.net" if im.height < 60 else ("story" if im.height < 160 else "asuracomic.net story")
            for im in ims
        ]

    res_many = runner.run_chapter(
        seg_many,
        dec,
        _opts(write_nothing=False)._replace(words=words, ocr_fn=_many_ocr, ocr_lines_fn=_many_lines),
    )
    assert res_many.status == "waiting"
    banners = [q.rows for q in res_many.questions if q.rows[1] - q.rows[0] < 60]
    assert len(banners) == runner.MAX_SUBSPLITS


@budget(load="fs")
def test_runner_edge_split_skips_the_middle_zone(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    words: ocr.WordLists = {"keywords": ["discord"], "weak": [], "paired": [], "suppress": []}
    tried: list[tuple[int, int]] = []
    monkeypatch.setattr(subsplit, "find_subsplit", lambda _ctx, rows, _ev: tried.append(rows))

    # Body-only block [850, 1150) separated by voids (width=100 -> first_end=800, last_start=1200) is zone='body'.
    # Propose it via Hamming-7 near match (undecided!) so _subsplit_target's zone == 'body' guard is truly exercised.
    body_arr = _make_art(2200, 100, seed=21)
    body_arr[820:850] = 255
    body_arr[950:954] = 255  # gutter inside body block [850, 1150)
    body_arr[1150:1180] = 255
    pb, nb, sb = _save_page(tmp_path, "body.png", body_arr)
    seg_body = segment.segment_chapter([pb], [nb], [sb], layout="strip")
    body_u = next(u for u in seg_body.units if u["zone"] == "body")
    tiles, aspect = images.sig_from_str(body_u["signature"])
    near_tiles = (tiles[0] ^ 0x7F, *tiles[1:])
    near_sig = images.sig_to_str((near_tiles, aspect))
    dec_near = decision_store.Decisions.of_index(
        decision_store.Index(
            [_dec_row(11, "junk")],
            [(11, "signature", near_sig, None)],
        ),
        "s",
    )
    bh = body_u["rows"][1] - body_u["rows"][0]
    res_body = runner.run_chapter(
        seg_body,
        dec_near,
        _opts(write_nothing=False)._replace(
            words=words,
            ocr_fn=lambda ims: ["discord" if im.height == bh else "" for im in ims],
            ocr_lines_fn=lambda _im: [],
        ),
    )
    assert res_body.status == "waiting"
    assert any(q.rows == body_u["rows"] for q in res_body.questions)
    assert tried == []


@budget(load="fs", seconds=1.0)
def test_runner_subsplit_pages_childless_and_fp_run3(tmp_path: Path):
    # 2 normal pages (aspect 1.0, 500x500): page 0 has textured art (signable both sides) and white gutter [90, 102).
    a0 = _make_art(500, 500, seed=31)
    a0[90:102] = 255
    a1 = _make_art(500, 500, seed=32)
    p0, n0, s0 = _save_page(tmp_path, "001.png", a0)
    p1, n1, s1 = _save_page(tmp_path, "002.png", a1)
    seg = segment.segment_chapter([p0, p1], [n0, n1], [s0, s1], layout="pages", aspects=(1.0,))
    dec = decision_store.Decisions.of_index(decision_store.Index([], []), "s")
    words: ocr.WordLists = {"keywords": ["discord"], "weak": [], "paired": [], "suppress": []}
    before_members = tuple((u["id"], tuple(u["members"])) for u in seg.units)

    def _ocr(ims: Sequence[Image.Image]) -> list[str]:
        out: list[str] = []
        for im in ims:
            if im.height < 120:
                out.append("discord")
            elif im.height == 500:
                arr_im = np.asarray(im.convert("RGB"))
                # Only page 0 has the banner; page 1 (a1) is clean story art.
                is_page0 = int(arr_im[250, 250, 0]) == int(a0[250, 250, 0])
                top_masked = arr_im[:80].std() < 5
                out.append("discord story" if (is_page0 and not top_masked) else "story")
            else:
                out.append("story")
        return out

    opts = _opts(write_nothing=False)._replace(
        words=words,
        ocr_fn=_ocr,
        ocr_lines_fn=lambda _im: [(20, 40, "discord"), (200, 220, "story")],
    )
    run1 = runner.run_chapter(seg, dec, opts)
    assert run1.status == "waiting"
    # Parent leaf is suppressed while isolated banner child (0, 90) waits.
    assert any(q.rows == (0, 90) and q.unit_kind == "block" for q in run1.questions)
    assert tuple((u["id"], tuple(u["members"])) for u in seg.units) == before_members
    banner_q = next(q for q in run1.questions if q.rows == (0, 90))

    # Pages FP: deciding isolated child `content` causes parent leaf to unsuppress in Run 2 before Run 3 done.
    dec_fp = decision_store.Decisions.of_index(
        decision_store.Index([_dec_row(5, "content")], [(5, "signature", banner_q.key_value, None)]), "s"
    )
    run2 = runner.run_chapter(seg, dec_fp, opts)
    assert run2.status == "waiting"
    assert any(q.unit_kind == "leaf" and q.page == 0 for q in run2.questions)

    # Deciding banner `junk` removes only (0, 90); leaf 0 is judged with the banner masked -> done.
    dec_j = decision_store.Decisions.of_index(
        decision_store.Index([_dec_row(6, "junk")], [(6, "signature", banner_q.key_value, None)]), "s"
    )
    run2_j = runner.run_chapter(seg, dec_j, opts)
    assert run2_j.status == "done", run2_j.reason
    assert run2_j.edit is not None
    assert any(op["op"] == "remove_rows" and op["page"] == 0 and op["rows"] == [0, 90] for op in run2_j.edit["ops"])


@budget(load="fs")
def test_runner_subsplit_margined_leaf_skips_judged_sole_block_and_offered(tmp_path: Path):
    # Page 0 has blank top/bottom margins (60 px each) around a single block (60, 440) with gutter at [150, 162).
    a0 = np.full((500, 500, 3), 255, dtype=np.uint8)
    a0[60:440] = _make_art(380, 500, seed=37)
    a0[150:162] = 255
    p0, n0, s0 = _save_page(tmp_path, "001.png", a0)
    seg = segment.segment_chapter([p0], [n0], [s0], layout="pages", aspects=(1.0,))
    leaf = next(u for u in seg.units if u["kind"] == "leaf")
    sole = next(u for u in seg.units if u["kind"] == "block" and u["parent"] == leaf["id"])
    words: ocr.WordLists = {"keywords": ["discord"], "weak": [], "paired": [], "suppress": []}
    calls = 0

    def ocr_lines_spy(_im: Image.Image) -> list[ocr.Line]:
        nonlocal calls
        calls += 1
        return [(20, 40, "discord"), (180, 200, "story")]

    def _ocr(ims: Sequence[Image.Image]) -> list[str]:
        return ["discord" if im.height < 120 else ("story" if im.height < 350 else "discord story") for im in ims]

    dec_empty = decision_store.Decisions.of_index(decision_store.Index([], []), "s")
    base_opts = _opts(write_nothing=False)._replace(words=words, ocr_fn=_ocr, ocr_lines_fn=ocr_lines_spy)

    # Already-judged sole block (`contains junk`) -> on `pages`, sub-splits into a waiting banner question.
    dec_judged = decision_store.Decisions.of_index(
        decision_store.Index([_dec_row(99, "contains junk")], [(99, "signature", sole["signature"], None)]), "s"
    )
    res_judged = runner.run_chapter(seg, dec_judged, base_opts)
    assert res_judged.status == "waiting"
    assert calls == 1
    assert any(q.unit_kind == "block" and q.rows == (60, 150) for q in res_judged.questions)
    calls = 0

    # Lifted offer on sole block -> never sub-split.
    sole_offer = offer.OfferRow(1, 1, None, "abc", 0, offer.OfferRegion("rows", 60, 440), "2026-01-01T00:00:00Z")
    res_off_sole = runner.run_chapter(seg, dec_empty, base_opts._replace(offers=(sole_offer,)))
    assert res_off_sole.status == "waiting"
    assert calls == 0

    # Direct offer on leaf -> never sub-split.
    leaf_offer = offer.OfferRow(2, 1, None, "abc", 0, offer.OfferRegion("page"), "2026-01-01T00:00:00Z")
    res_off_leaf = runner.run_chapter(seg, dec_empty, base_opts._replace(offers=(leaf_offer,)))
    assert res_off_leaf.status == "waiting"
    assert calls == 0

    # Unjudged margined leaf splits sole block's rows (60, 440) -> opens waiting question on (60, 150).
    res_open = runner.run_chapter(seg, dec_empty, base_opts)
    assert res_open.status == "waiting"
    assert calls == 1
    assert any(q.rows == (60, 150) and q.unit_kind == "block" for q in res_open.questions)


@budget(load="fs")
def test_runner_subsplit_unsignable_child_keeps_original_and_no_oscillation(tmp_path: Path, monkeypatch):
    # Simulate an unsignable child where trial resegment_range yields only 1 block (< 2).
    seg = _subsplit_strip_seg(tmp_path, "unsig.png")
    orig_rows = seg.units[0]["rows"]
    monkeypatch.setattr(segment, "resegment_range", lambda *_a, **_kw: [seg.units[0]])
    words: ocr.WordLists = {"keywords": ["discord"], "weak": [], "paired": [], "suppress": []}
    calls = 0

    def ocr_lines_spy(_im: Image.Image) -> list[ocr.Line]:
        nonlocal calls
        calls += 1
        return [(20, 40, "discord"), (200, 220, "story")]

    res = runner.run_chapter(
        seg,
        decision_store.Decisions.of_index(decision_store.Index([], []), "s"),
        _opts(write_nothing=False)._replace(
            words=words, ocr_fn=lambda ims: ["discord story" for _ in ims], ocr_lines_fn=ocr_lines_spy
        ),
    )
    assert res.status == "waiting"
    assert calls == 2, "the edge split and the carve step each try the block once"
    assert len(res.questions) == 1
    assert res.questions[0].rows == orig_rows


@budget(load="fs", seconds=1.0)
def test_runner_subsplit_lone_junction_block_dedups_and_blocks_false_margined_leaf(tmp_path: Path):
    # A lone_junction multi-page block (0, 1000) overlaps leaf 0 (0, 500) and leaf 1 (500, 1000).
    # Realistic OCR returning "discord story" on block 2 (h=1000) must NOT leave a glued (0, 1000) question.
    a0 = _make_art(500, 500, seed=41)
    a0[90:102] = 255
    a1 = _make_art(500, 500, seed=42)
    p0, n0, s0 = _save_page(tmp_path, "001.png", a0)
    p1, n1, s1 = _save_page(tmp_path, "002.png", a1)
    seg = segment.segment_chapter([p0, p1], [n0, n1], [s0, s1], layout="pages", aspects=(1.0,))
    assert any(u["kind"] == "block" and u["rows"] == (0, 1000) for u in seg.units)
    words: ocr.WordLists = {"keywords": ["discord"], "weak": [], "paired": [], "suppress": []}
    dec = decision_store.Decisions.of_index(decision_store.Index([], []), "s")

    def _ocr_realistic(ims: Sequence[Image.Image]) -> list[str]:
        out: list[str] = []
        for im in ims:
            if im.height < 120:
                out.append("discord")
            elif im.height in (500, 1000):
                arr_im = np.asarray(im.convert("RGB"))
                has_top = int(arr_im[45, 250, 0]) == int(a0[45, 250, 0])
                out.append("discord story" if has_top else "story")
            else:
                out.append("story")
        return out

    def _lines_realistic(im: Image.Image) -> list[ocr.Line]:
        arr_im = np.asarray(im.convert("RGB"))
        has_top = int(arr_im[45, 250, 0]) == int(a0[45, 250, 0])
        return [(20, 40, "discord"), (200, 220, "story")] if has_top else [(200, 220, "story")]

    res = runner.run_chapter(
        seg,
        dec,
        _opts(write_nothing=False)._replace(
            words=words,
            ocr_fn=_ocr_realistic,
            ocr_lines_fn=_lines_realistic,
        ),
    )
    assert res.status == "waiting"
    assert [(q.unit_kind, q.rows) for q in res.questions] == [("block", (0, 90))]

    # Splitting a lone_junction block with a 350 px top banner on page 0 (0.70 of leaf 0, 0.35 of block 2)
    # attaches c1=(0, 350) to leaf 0 while c2=(362, 1000) overlaps leaf 0 with parent=None.
    # find_margined_leaves must NOT classify leaf 0 as a margined leaf.
    b0 = _make_art(500, 500, seed=43)
    b0[350:362] = 255
    b1 = _make_art(500, 500, seed=44)
    q0, m0, t0 = _save_page(tmp_path, "b01.png", b0)
    q1, m1, t1 = _save_page(tmp_path, "b02.png", b1)
    seg2 = segment.segment_chapter([q0, q1], [m0, m1], [t0, t1], layout="pages", aspects=(1.0,))
    leaf0 = next(u for u in seg2.units if u["kind"] == "leaf" and u["page_index"] == 0)
    split_children = segment.resegment_range(segment.with_extra_splits(seg2, [356]), (0, 1000), next_id=10)
    assert any(c["rows"] == (0, 350) and c["parent"] == leaf0["id"] for c in split_children)
    assert any(c["rows"] == (362, 1000) and c["parent"] is None for c in split_children)
    units_after = [u for u in seg2.units if u["rows"] != (0, 1000)] + split_children
    assert leaf0["id"] not in propose_lookup.find_margined_leaves(units_after)


_AD = "read at examplescans dot com"


def _body_strip(tmp_path: Path, blocks: Sequence[tuple[int, int]]) -> segment.SegmentResult:
    """Return a 200 px wide strip (5 px at ocr.WIDTH per row) with art `blocks` (row, height) in a blank middle."""
    arr = _pattern_art(4800, 200)
    arr[1900:2500] = 255
    for i, (y, h) in enumerate(blocks):
        arr[y : y + h] = _pattern_art(h, 200, seed_bias=i + 1)
    p, n, s = _save_page(tmp_path, "001.png", arr)
    seg = segment.segment_chapter([p], [n], [s], layout="strip")
    body = [u["rows"] for u in seg.units if u["zone"] == "body"]
    assert body == [(y, y + h) for y, h in blocks], f"fixture: mid-chapter blocks are {body}"
    return seg


def _ad_decisions() -> decision_store.Decisions:
    return decision_store.Decisions.of_index(
        decision_store.index_of([_dec_row(1, "junk")], [(1, "wording", _AD, 100)]), "s"
    )


def _removed(res: runner.RunResult, rows: tuple[int, int]) -> bool:
    assert res.edit is not None
    return any(
        op["op"] == "remove_rows" and op["rows"][0] < rows[1] and op["rows"][1] > rows[0] for op in res.edit["ops"]
    )


@budget(load="fs")
@pytest.mark.parametrize("old_scan", [False, True], ids=["new", "scan-without-the-text"])
def test_a_mid_chapter_ad_line_goes_by_its_stored_wording(tmp_path: Path, *, old_scan: bool):
    seg = _body_strip(tmp_path, [(2000, 20), (2200, 30)])
    dec = _ad_decisions()
    opts = _opts()._replace(ocr_fn=lambda ims: [_AD if im.height == 20 else "a quiet day" for im in ims])
    scan = runner.scan_chapter(seg, dec, opts) if old_scan else None
    if scan is not None:
        body = {u["id"] for u in seg.units if u["zone"] == "body"}
        scan = scan._replace(evidence={k: v for k, v in scan.evidence.items() if k not in body})
    res = runner.run_chapter(seg, dec, opts, scan=scan)
    assert res.status == "done", res.reason
    assert _removed(res, (2000, 2020)), "the ad line matches a stored junk wording"
    assert not _removed(res, (2200, 2230)), "dialogue in the middle of a chapter stays"


@budget(load="fs")
def test_an_undecided_piece_between_2_removed_mid_chapter_lines_stays(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(ml_scorer, "audited", lambda *_: False)
    seg = _body_strip(tmp_path, [(2000, 20), (2030, 5), (2045, 20)])
    opts = _opts()._replace(
        ocr_fn=lambda ims: [_AD if im.height == 20 else "a quiet day" for im in ims],
        ml_score_fn=lambda _inp: ml_scorer.Score(0.01, "keep"),  # drops the piece's proposal without a resolution
    )
    res = runner.run_chapter(seg, _ad_decisions(), opts)
    assert res.status == "done", res.reason
    assert _removed(res, (2000, 2020))
    assert _removed(res, (2045, 2065))
    assert not _removed(res, (2030, 2035)), "nobody judged the piece between the 2 lines"


def _stamp_words() -> ocr.WordLists:
    return {
        "keywords": ["read at", ".com", ".net", ".org", ".gg", ".io", ".me", "*scans"],
        "weak": [".com", ".net", ".org", ".gg", ".io", ".me", "*scans"],
        "paired": ["read at"],
        "suppress": [],
    }


def _stamp_ev(text: str, height: int) -> propose.UnitEvidence:
    return propose.UnitEvidence(
        ocr_text=text,
        wording=None,
        unit_height=height,
        text_hits=(".com",),
        domain_hit=True,
        qr_urls=(),
        qr_junk=False,
        clip_b64=None,
        semantic_hit=False,
        semantic_reasons=(),
        band_metrics=None,
    )


@budget(load="fs", seconds=1.5)
@pytest.mark.parametrize("drop_ev", [False, True], ids=["with-ev", "body-ev-none"])
def test_runner_ocr_stamps_reactive_resolves_contains_junk_and_audits(tmp_path: Path, *, drop_ev: bool):
    """Reactive ocr_stamps resolves kept contains-junk units (even body ev=None) and emits null-decision audit rows."""
    p1, n1, s1 = _save_page(tmp_path, "001.png", _make_art(1200, 600, seed=55))
    seg = segment.segment_chapter([p1], [n1], [s1], layout="strip")
    u = seg.units[0]
    dec = decision_store.Decisions.of_index(
        decision_store.index_of([_dec_row(40, "contains junk")], [(40, "signature", u["signature"], None)]), "s"
    )
    ev_map = {} if drop_ev else {u["id"]: _stamp_ev("asurascans.com", 1200)}
    scan = runner.ScanChapterResult(
        seg=seg,
        extras=propose_lookup.PageScanExtras((), (), (), {}),
        evidence=ev_map,
        sightings=(),
        repeating=propose_lookup.RepeatingResult((), None, frozenset()),
        skipped_ocr_ids=frozenset(),
    )
    opts = _opts(write_nothing=False)._replace(
        words=_stamp_words(),
        audit_folder_prefix="s1-1",
        ocr_boxes_fn=lambda _im: [((350, 200, 520, 232), "asurascans.com")],
    )
    if drop_ev:
        # Leave evidence_cache truly empty (no placeholder OCR) to mimic body-zone skip.
        u["zone"] = "body"
        res = runner.run_chapter(seg, dec, opts, scan=scan)
    else:
        res = runner.run_chapter(seg, dec, opts, scan=scan)
    assert res.status == "done", res.reason
    assert res.dossier is not None
    assert res.edit is not None
    assert any(op["op"] == "infill" for op in res.edit["ops"])
    parents = [j for j in res.dossier.judged_units if j.nature == "contains junk"]
    assert len(parents) == 1
    assert parents[0].resolution is None
    rules = [j for j in res.dossier.judged_units if j.determiner == "rule" and j.rule == "ocr_stamp:asura"]
    assert len(rules) == 1
    assert rules[0].decision_id is None
    assert rules[0].resolution == "infilled"
    assert len(res.dossier.infill_audits) == 1
    assert res.dossier.infill_audits[0].decision_id is None


@budget(load="fs", seconds=1.5)
def test_runner_ocr_stamps_reactive_skips_qr_and_empty_ev(tmp_path: Path):
    """Reactive ocr_stamps skips units with qr_junk or empty cached ocr_text."""
    p1, n1, s1 = _save_page(tmp_path, "001.png", _make_art(1200, 600, seed=56))
    seg = segment.segment_chapter([p1], [n1], [s1], layout="strip")
    u = seg.units[0]
    dec = decision_store.Decisions.of_index(
        decision_store.index_of([_dec_row(41, "contains junk")], [(41, "signature", u["signature"], None)]), "s"
    )
    base_opts = _opts(write_nothing=True)._replace(
        words=_stamp_words(),
        ocr_boxes_fn=lambda _im: [((350, 200, 520, 232), "asurascans.com")],
    )
    qr_ev = _stamp_ev("asurascans.com", 1200)._replace(qr_junk=True)
    empty_ev = _stamp_ev("", 1200)
    for ev_obj in (qr_ev, empty_ev):
        scan = runner.ScanChapterResult(
            seg=seg,
            extras=propose_lookup.PageScanExtras((), (), (), {}),
            evidence={u["id"]: ev_obj},
            sightings=(),
            repeating=propose_lookup.RepeatingResult((), None, frozenset()),
            skipped_ocr_ids=frozenset(),
        )
        res = runner.run_chapter(seg, dec, base_opts, scan=scan)
        assert res.edit is not None
        assert not any(op["op"] == "infill" for op in res.edit["ops"])
        assert res.dossier is not None
        assert any(j.nature == "contains junk" and j.resolution == "kept" for j in res.dossier.judged_units)


@budget(load="fs", seconds=4.0)
def test_runner_ocr_stamps_proactive_blocks_short_recurring_offered_and_protects_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Proactive ocr_stamps skips <800 px, recurring, and offered units; stamp_rows protects resolved rows."""
    monkeypatch.setattr(ml_scorer, "audited", lambda *_: False)
    empty_dec = decision_store.Decisions.of_index(decision_store.index_of([], []), "s")
    p_short, n_short, s_short = _save_page(tmp_path, "short.png", _make_art(600, 600, seed=71))
    seg_short = segment.segment_chapter([p_short], [n_short], [s_short], layout="pages")
    u_short = seg_short.units[0]
    opts = _opts(write_nothing=True)._replace(
        words=_stamp_words(),
        ml_score_fn=lambda _inp: ml_scorer.Score(0.05, "keep"),
        ocr_boxes_fn=lambda _im: [((350, 200, 520, 232), "asurascans.com")],
    )
    scan_short = runner.ScanChapterResult(
        seg=seg_short,
        extras=propose_lookup.PageScanExtras((), (), (), {}),
        evidence={u_short["id"]: _stamp_ev("asurascans.com", 600)},
        sightings=(),
        repeating=propose_lookup.RepeatingResult((), None, frozenset()),
        skipped_ocr_ids=frozenset(),
    )
    assert runner.run_chapter(seg_short, empty_dec, opts, scan=scan_short).status == "waiting"

    p_leaf, n_leaf, s_leaf = _save_page(tmp_path, "leaf2.png", _make_art(1000, 600, seed=72))
    seg_leaf = segment.segment_chapter([p_leaf], [n_leaf], [s_leaf], layout="pages")
    u_leaf = seg_leaf.units[0]
    scan_leaf = runner.ScanChapterResult(
        seg=seg_leaf,
        extras=propose_lookup.PageScanExtras((), (), (), {}),
        evidence={u_leaf["id"]: _stamp_ev("asurascans.com", 1000)},
        sightings=(),
        repeating=propose_lookup.RepeatingResult((), None, frozenset()),
        skipped_ocr_ids=frozenset(),
    )
    rec_opts = opts._replace(
        sightings=scan_store.SightingIndex([(f"ch-{i}", "signature", u_leaf["signature"]) for i in range(4)]),
        current_identity="ch-cur",
    )
    assert runner.run_chapter(seg_leaf, empty_dec, rec_opts, scan=scan_leaf).status == "waiting"

    off_opts = opts._replace(
        offers=[offer.OfferRow(1, 1, None, opts.content_digest, 0, offer.WHOLE_PAGE, "2026-01-01T00:00:00Z")]
    )
    assert runner.run_chapter(seg_leaf, empty_dec, off_opts, scan=scan_leaf).status == "waiting"

    # Strip with [junk_top 0:200, stamped_short 230:245, junk_bot 275:475, story 600:2200]:
    # inter-taken gap is 75 px (< wedge 78 px at width 600), so cleanup._step_inter_taken deletes 230:245
    # once reactive contains-junk clears its parent resolution=None unless state.stamp_rows protects it.
    arr = np.full((2200, 600, 3), 255, dtype=np.uint8)
    arr[0:200] = _make_art(200, 600, seed=81)
    arr[230:245, 290:580] = _make_art(15, 290, seed=82)  # inside the stamp's mask: no ink crosses its edge
    arr[275:475] = _make_art(200, 600, seed=83)
    arr[600:2200] = _make_art(1600, 600, seed=84)
    p_st, n_st, s_st = _save_page(tmp_path, "strip_guard.png", arr)
    seg_st = segment.segment_chapter([p_st], [n_st], [s_st], layout="strip")
    u_top = next(u for u in seg_st.units if u["rows"] == (0, 200))
    u_mid = next(u for u in seg_st.units if u["rows"] == (230, 245))
    u_bot = next(u for u in seg_st.units if u["rows"] == (275, 475))
    dec_st = decision_store.Decisions.of_index(
        decision_store.index_of(
            [_dec_row(50, "junk"), _dec_row(51, "junk"), _dec_row(52, "contains junk")],
            [
                (50, "signature", u_top["signature"], None),
                (51, "signature", u_bot["signature"], None),
                (52, "signature", u_mid["signature"], None),
            ],
        ),
        "s",
    )
    scan_st = runner.ScanChapterResult(
        seg=seg_st,
        extras=propose_lookup.PageScanExtras((), (), (), {}),
        evidence={u_mid["id"]: _stamp_ev("asurascans.com", 15)},
        sightings=(),
        repeating=propose_lookup.RepeatingResult((), None, frozenset()),
        skipped_ocr_ids=frozenset(),
    )
    guard_opts = opts._replace(ocr_boxes_fn=lambda _im: [((350, 4, 520, 11), "asurascans.com")])
    res_st = runner.run_chapter(seg_st, dec_st, guard_opts, scan=scan_st)
    assert res_st.status == "done", res_st.reason
    assert res_st.edit is not None
    assert any(op["op"] == "infill" for op in res_st.edit["ops"])
    assert not _removed(res_st, (230, 245)), "stamp_rows must shield short stamped unit from cleanup.inter_taken"


@budget(load="fs", seconds=1.5)
def test_runner_ocr_stamps_proactive_respects_ml_and_proposal_gates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Proactive ocr_stamps resolves tall unscored blocks and low-prob leaves, and skips gated proposals."""
    monkeypatch.setattr(ml_scorer, "audited", lambda *_: False)
    # Tall strip block (>1600 px) — ML does not score it, proactive still resolves it cleanly.
    p_tall, n_tall, s_tall = _save_page(tmp_path, "tall.png", _make_art(2400, 600, seed=61))
    seg_tall = segment.segment_chapter([p_tall], [n_tall], [s_tall], layout="strip")
    u_tall = seg_tall.units[0]
    ev_tall = {u_tall["id"]: _stamp_ev("asurascans.com", 2400)}
    scan_tall = runner.ScanChapterResult(
        seg=seg_tall,
        extras=propose_lookup.PageScanExtras((), (), (), {}),
        evidence=ev_tall,
        sightings=(),
        repeating=propose_lookup.RepeatingResult((), None, frozenset()),
        skipped_ocr_ids=frozenset(),
    )
    empty_dec = decision_store.Decisions.of_index(decision_store.index_of([], []), "s")
    base_opts = _opts(write_nothing=True)._replace(
        words=_stamp_words(),
        ml_score_fn=lambda _inp: ml_scorer.Score(0.05, "keep"),
        ocr_boxes_fn=lambda _im: [((350, 200, 520, 232), "asurascans.com")],
    )
    res_tall = runner.run_chapter(seg_tall, empty_dec, base_opts, scan=scan_tall)
    assert res_tall.status == "done", res_tall.reason
    assert res_tall.edit is not None
    assert any(op["op"] == "infill" for op in res_tall.edit["ops"])

    # When ocr_boxes_fn is None (junk sweep invariant), unit stays waiting with 0 ops.
    res_none = runner.run_chapter(seg_tall, empty_dec, base_opts._replace(ocr_boxes_fn=None), scan=scan_tall)
    assert res_none.status == "waiting"

    # Scored leaf with prob >= 0.20 must NOT be resolved proactively.
    res_hi = runner.run_chapter(
        seg_tall,
        empty_dec,
        base_opts._replace(ml_score_fn=lambda _inp: ml_scorer.Score(0.95, "keep")),
        scan=scan_tall,
    )
    # Note: tall non-page_end block (>1600) is unscored so test high prob on a <=1600 leaf.
    assert res_hi.status == "done"
    p_leaf, n_leaf, s_leaf = _save_page(tmp_path, "leaf.png", _make_art(1000, 600, seed=62))
    seg_leaf = segment.segment_chapter([p_leaf], [n_leaf], [s_leaf], layout="pages")
    u_leaf = seg_leaf.units[0]
    scan_leaf = runner.ScanChapterResult(
        seg=seg_leaf,
        extras=propose_lookup.PageScanExtras((), (), (), {}),
        evidence={u_leaf["id"]: _stamp_ev("asurascans.com", 1000)},
        sightings=(),
        repeating=propose_lookup.RepeatingResult((), None, frozenset()),
        skipped_ocr_ids=frozenset(),
    )
    assert runner.run_chapter(seg_leaf, empty_dec, base_opts, scan=scan_leaf).status == "done"
    assert (
        runner.run_chapter(
            seg_leaf,
            empty_dec,
            base_opts._replace(ml_score_fn=lambda _inp: ml_scorer.Score(0.50, "keep")),
            scan=scan_leaf,
        ).status
        == "waiting"
    )
    assert (
        runner.run_chapter(
            seg_leaf,
            empty_dec,
            base_opts._replace(has_open_question_fn=lambda _sig: True),
            scan=scan_leaf,
        ).status
        == "waiting"
    )


def _two_block_page_seg(tmp_path: Path, name: str = "twoblk.png") -> segment.SegmentResult:
    """Build a 1-page unsplit `pages` chapter with 1 leaf containing 2 separated child blocks."""
    arr = np.full((1000, 800, 3), 255, dtype=np.uint8)
    arr[40:440] = _make_art(400, 800, seed=101)
    arr[500:960] = _make_art(460, 800, seed=102)
    p, n, s = _save_page(tmp_path, name, arr)
    return segment.segment_chapter([p], [n], [s], layout="pages")


@budget(load="fs", seconds=5.0)
def test_runner_ocr_stamps_pass1_clears_parent_leaf_only_when_no_sibling_unresolved(tmp_path: Path):
    """Pass (1) runs block before leaf; parent leaf clears only when no sibling stays unresolved."""
    seg = _two_block_page_seg(tmp_path)
    leaf = next(u for u in seg.units if u["kind"] == "leaf")
    b0, b1 = sorted((u for u in seg.units if u["kind"] == "block"), key=lambda u: u["rows"])
    dec_both = decision_store.Decisions.of_index(
        decision_store.index_of(
            [_dec_row(60, "contains junk"), _dec_row(61, "contains junk"), _dec_row(62, "contains junk")],
            [
                (60, "signature", leaf["signature"], None),
                (61, "signature", b0["signature"], None),
                (62, "signature", b1["signature"], None),
            ],
        ),
        "s",
    )
    ev_both = {
        leaf["id"]: _stamp_ev("asurascans.com", 1000),
        b0["id"]: _stamp_ev("asurascans.com", 400),
        b1["id"]: _stamp_ev("asurascans.com", 460),
    }
    scan = runner.ScanChapterResult(
        seg=seg,
        extras=propose_lookup.PageScanExtras((), (), (), {}),
        evidence=ev_both,
        sightings=(),
        repeating=propose_lookup.RepeatingResult((), None, frozenset()),
        skipped_ocr_ids=frozenset(),
    )

    def box_by_height(im: Image.Image) -> list[ocr.TextBox]:
        if im.height > 700:
            return [((300, 100, 440, 130), "asurascans.com"), ((300, 560, 440, 590), "asurascans.com")]
        return [((300, 60, 440, 90), "asurascans.com")]

    opts = _opts(write_nothing=True)._replace(words=_stamp_words(), ocr_boxes_fn=box_by_height)
    res_both = runner.run_chapter(seg, dec_both, opts, scan=scan)
    assert res_both.status == "done", res_both.reason
    assert res_both.dossier is not None
    assert not any(j.nature == "contains junk" and j.resolution == "kept" for j in res_both.dossier.judged_units)

    ev_one = {
        leaf["id"]: _stamp_ev("asurascans.com", 1000),
        b0["id"]: _stamp_ev("asurascans.com", 400),
        b1["id"]: _stamp_ev("", 460),
    }

    def boxes_one(im: Image.Image) -> list[ocr.TextBox]:
        if im.height > 700:
            return [((300, 100, 440, 130), "asurascans.com")]
        return [((300, 60, 440, 90), "asurascans.com")] if im.height == 400 else []

    opts_one = opts._replace(ocr_boxes_fn=boxes_one)
    res_one = runner.run_chapter(seg, dec_both, opts_one, scan=scan._replace(evidence=ev_one))
    assert res_one.dossier is not None
    kept_sigs = {
        j.key_value for j in res_one.dossier.judged_units if j.nature == "contains junk" and j.resolution == "kept"
    }
    assert leaf["signature"] in kept_sigs
    assert b1["signature"] in kept_sigs
    assert b0["signature"] not in kept_sigs

    # Cached parent leaf OCR missing the stamp still runs boxes_fn + residual_clean once a child clears.
    ev_missed = {
        leaf["id"]: _stamp_ev("", 1000)._replace(text_hits=(), domain_hit=False),
        b0["id"]: _stamp_ev("asurascans.com", 400),
        b1["id"]: _stamp_ev("asurascans.com", 460),
    }

    def boxes_clean_leaf(im: Image.Image) -> list[ocr.TextBox]:
        return [] if im.height > 700 else [((300, 60, 440, 90), "asurascans.com")]

    res_missed = runner.run_chapter(
        seg, dec_both, opts._replace(ocr_boxes_fn=boxes_clean_leaf), scan=scan._replace(evidence=ev_missed)
    )
    assert res_missed.dossier is not None
    assert not any(j.nature == "contains junk" and j.resolution == "kept" for j in res_missed.dossier.judged_units)

    # Residual junk text on the parent leaf keeps the leaf `kept` even after both children clear.
    def boxes_dirty_leaf(im: Image.Image) -> list[ocr.TextBox]:
        return (
            [((100, 300, 260, 330), "join our discord")]
            if im.height > 700
            else [((300, 60, 440, 90), "asurascans.com")]
        )

    res_dirty = runner.run_chapter(
        seg,
        dec_both,
        opts._replace(
            words={**_stamp_words(), "keywords": [*_stamp_words()["keywords"], "discord"]},
            ocr_boxes_fn=boxes_dirty_leaf,
        ),
        scan=scan._replace(evidence=ev_missed),
    )
    assert res_dirty.dossier is not None
    dirty_kept = {
        j.key_value for j in res_dirty.dossier.judged_units if j.nature == "contains junk" and j.resolution == "kept"
    }
    assert leaf["signature"] in dirty_kept


@budget(load="fs", seconds=5.0)
def test_runner_ocr_stamps_pass2_margined_leaf_and_multi_member_guards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Pass (2) clears a proposed margined leaf after Pass (1) clears its sole block, and guards multi-member leaves."""
    monkeypatch.setattr(ml_scorer, "audited", lambda *_: False)
    arr = np.full((1200, 800, 3), 255, dtype=np.uint8)
    arr[40:1140] = _make_art(1100, 800, seed=105)
    p, n, s = _save_page(tmp_path, "margined.png", arr)
    seg = segment.segment_chapter([p], [n], [s], layout="pages")
    leaf = next(u for u in seg.units if u["kind"] == "leaf")
    sole = next(u for u in seg.units if u["kind"] == "block")
    dec = decision_store.Decisions.of_index(
        decision_store.index_of([_dec_row(65, "contains junk")], [(65, "signature", sole["signature"], None)]), "s"
    )
    scan = runner.ScanChapterResult(
        seg=seg,
        extras=propose_lookup.PageScanExtras((), (), (), {}),
        evidence={leaf["id"]: _stamp_ev("asurascans.com", 1200), sole["id"]: _stamp_ev("asurascans.com", 1100)},
        sightings=(),
        repeating=propose_lookup.RepeatingResult((), None, frozenset()),
        skipped_ocr_ids=frozenset(),
    )

    def margined_boxes(im: Image.Image) -> list[ocr.TextBox]:
        y0 = 140 if im.height > 1150 else 100
        return [((300, y0, 440, y0 + 30), "asurascans.com")]

    opts = _opts(write_nothing=True)._replace(
        words=_stamp_words(),
        ml_score_fn=lambda _inp: ml_scorer.Score(0.05, "keep"),
        ocr_boxes_fn=margined_boxes,
    )
    res = runner.run_chapter(seg, dec, opts, scan=scan)
    assert res.status == "done", res.reason
    assert res.edit is not None
    assert sum(1 for op in res.edit["ops"] if op["op"] == "infill") == 1

    arr_mm = np.full((1200, 800, 3), 255, dtype=np.uint8)
    arr_mm[40:300] = _make_art(260, 800, seed=101)
    arr_mm[360:1160] = _make_art(800, 800, seed=102)
    p_mm, n_mm, s_mm = _save_page(tmp_path, "multimem.png", arr_mm)
    seg2 = segment.segment_chapter([p_mm], [n_mm], [s_mm], layout="pages")
    leaf2 = next(u for u in seg2.units if u["kind"] == "leaf")
    b0, b1 = sorted((u for u in seg2.units if u["kind"] == "block"), key=lambda u: u["rows"])
    dec2 = decision_store.Decisions.of_index(
        decision_store.index_of([_dec_row(66, "content")], [(66, "signature", b0["signature"], None)]), "s"
    )
    scan2 = runner.ScanChapterResult(
        seg=seg2,
        extras=propose_lookup.PageScanExtras((), (), (), {}),
        evidence={
            leaf2["id"]: _stamp_ev("asurascans.com", 1200),
            b0["id"]: _stamp_ev("", 260),
            b1["id"]: _stamp_ev("asurascans.com", 800),
        },
        sightings=(),
        repeating=propose_lookup.RepeatingResult((), None, frozenset()),
        skipped_ocr_ids=frozenset(),
    )

    def multi_boxes(im: Image.Image) -> list[ocr.TextBox]:
        y0 = 420 if im.height > 1100 else 60
        return [((300, y0, 440, y0 + 30), "asurascans.com")]

    res2 = runner.run_chapter(seg2, dec2, opts._replace(ocr_boxes_fn=multi_boxes), scan=scan2)
    assert res2.status == "done", res2.reason
    assert res2.edit is not None
    assert any(op["op"] == "infill" for op in res2.edit["ops"])

    # Proposed multi-member leaf (no child proposed) with a `content` descendant must stay waiting.
    scan2_leaf_only = scan2._replace(
        evidence={
            leaf2["id"]: _stamp_ev("asurascans.com", 1200)._replace(text_hits=("discord",), domain_hit=False),
            b0["id"]: _stamp_ev("", 260)._replace(text_hits=(), domain_hit=False),
            b1["id"]: _stamp_ev("", 800)._replace(text_hits=(), domain_hit=False),
        }
    )
    res2_content_guard = runner.run_chapter(
        seg2,
        dec2,
        opts._replace(
            words={**_stamp_words(), "keywords": [*_stamp_words()["keywords"], "discord"]},
            ocr_boxes_fn=multi_boxes,
        ),
        scan=scan2_leaf_only,
    )
    assert res2_content_guard.status == "waiting"
    assert res2_content_guard.edit is not None
    assert not any(op["op"] == "infill" for op in res2_content_guard.edit["ops"])

    # Offered margined leaf whose sole block cleared in Pass (1) must stay waiting (never pop offer).
    off_opts = opts._replace(
        offers=[offer.OfferRow(1, 1, None, opts.content_digest, 0, offer.WHOLE_PAGE, "2026-01-01T00:00:00Z")]
    )
    res_offered = runner.run_chapter(seg, dec, off_opts, scan=scan)
    assert res_offered.status == "waiting"

    # Recurring margined leaf whose sole block cleared in Pass (1) must also stay waiting.
    rec_opts = opts._replace(
        sightings=scan_store.SightingIndex([(f"ch-{i}", "signature", leaf["signature"]) for i in range(4)]),
        current_identity="ch-cur",
    )
    res_rec = runner.run_chapter(seg, dec, rec_opts, scan=scan)
    assert res_rec.status == "waiting"

    # Open question on the sole block's signature must also block Pass (2) on the margined leaf.
    res_sole_oq = runner.run_chapter(
        seg,
        dec,
        opts._replace(has_open_question_fn=lambda sig: sig == sole["signature"]),
        scan=scan,
    )
    assert res_sole_oq.status == "waiting"


@budget(load="fs", seconds=2.0)
def test_runner_ocr_stamps_pass2_unproposed_lazy_ml_and_qr_blocked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Pass (2) resolves unproposed cached-evidence units with lazy ML < 0.20 and skips qr_junk."""
    monkeypatch.setattr(ml_scorer, "audited", lambda *_: False)
    p, n, s = _save_page(tmp_path, "unprop.png", _make_art(1000, 600, seed=111))
    seg = segment.segment_chapter([p], [n], [s], layout="pages")
    u = seg.units[0]
    empty_dec = decision_store.Decisions.of_index(decision_store.index_of([], []), "s")
    scan = runner.ScanChapterResult(
        seg=seg,
        extras=propose_lookup.PageScanExtras((), (), (), {}),
        evidence={u["id"]: _stamp_ev("asurascans.com", 1000)._replace(text_hits=(), domain_hit=False)},
        sightings=(),
        repeating=propose_lookup.RepeatingResult((), None, frozenset()),
        skipped_ocr_ids=frozenset(),
    )
    ml_calls: list[ml_scorer.ScoreInput] = []

    def fake_score(inp: ml_scorer.ScoreInput) -> ml_scorer.Score:
        ml_calls.append(inp)
        return ml_scorer.Score(0.05, "keep")

    opts = _opts(write_nothing=True)._replace(
        words={"keywords": [], "weak": [], "paired": [], "suppress": []},
        ml_score_fn=fake_score,
        ocr_boxes_fn=lambda _im: [((300, 120, 440, 150), "asurascans.com")],
    )
    res = runner.run_chapter(seg, empty_dec, opts, scan=scan)
    assert res.status == "done", res.reason
    assert len(ml_calls) == 1
    assert res.edit is not None
    assert any(op["op"] == "infill" for op in res.edit["ops"])

    scan_qr = scan._replace(
        evidence={u["id"]: _stamp_ev("asurascans.com", 1000)._replace(text_hits=(), domain_hit=False, qr_junk=True)}
    )
    res_qr = runner.run_chapter(seg, empty_dec, opts, scan=scan_qr)
    assert res_qr.edit is not None
    assert not any(op["op"] == "infill" for op in res_qr.edit["ops"])


def _eight_page_body_seg(tmp_path: Path, prefix: str) -> segment.SegmentResult:
    specs: list[tuple[str, str, tuple[int, int]]] = []
    for i in range(8):
        arr = _make_art(1000, 600, seed=120 + i)
        if i == 3:
            arr[0:300] = _make_art(300, 600, seed=201)
            arr[300:360] = 255
            arr[360:660] = _make_art(300, 600, seed=202)
            arr[660:860] = 255
            arr[860:960] = _make_art(100, 600, seed=203)
            arr[960:1000] = 255
        p, n, s = _save_page(tmp_path, f"{prefix}{i:02d}.png", arr)
        specs.append((p, n, s))
    return segment.segment_chapter([x[0] for x in specs], [x[1] for x in specs], [x[2] for x in specs], layout="pages")


@budget(load="fs", seconds=15.0)
def test_runner_ocr_stamps_pass3_pages_body_scan_and_gates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Pass (3) Branch A scans unsplit middle pages independently and honours open questions and decided overlaps."""
    monkeypatch.setattr(ml_scorer, "audited", lambda *_: False)
    seg = _eight_page_body_seg(tmp_path, "p")
    empty_dec = decision_store.Decisions.of_index(decision_store.index_of([], []), "s")
    p3_cap = next(
        u for u in seg.units if any(sp["page"] == 3 for sp in u["pages"]) and (u["rows"][1] - u["rows"][0]) == 100
    )
    p3_top = next(
        u for u in seg.units if any(sp["page"] == 3 for sp in u["pages"]) and (u["rows"][1] - u["rows"][0]) == 300
    )
    seen_texts: list[str] = []

    def score_by_page(inp: ml_scorer.ScoreInput) -> ml_scorer.Score:
        seen_texts.append(inp.text)
        return ml_scorer.Score(0.05 if "p3mark" in inp.text else 0.50, "keep")

    calls = 0

    def boxes_by_page(im: Image.Image) -> list[ocr.TextBox]:
        nonlocal calls
        if im.height != 1000:
            return []
        calls += 1
        mark = "p3mark" if calls == 1 else "p4mark"
        return [((260, 400, 400, 430), "asurascans.com"), ((100, 200, 200, 230), mark)]

    scan = runner.ScanChapterResult(
        seg=seg,
        extras=propose_lookup.PageScanExtras((), (), (), {}),
        evidence={p3_cap["id"]: _stamp_ev("", 100)._replace(text_hits=(), domain_hit=False)},
        sightings=(),
        repeating=propose_lookup.RepeatingResult((), None, frozenset()),
        skipped_ocr_ids=frozenset(),
    )
    opts = _opts(write_nothing=True)._replace(
        words=_stamp_words(),
        series_has_ocr_stamp=True,
        ml_score_fn=score_by_page,
        ocr_boxes_fn=boxes_by_page,
    )
    res = runner.run_chapter(seg, empty_dec, opts, scan=scan)
    assert res.status == "done", res.reason
    assert res.edit is not None
    assert [op["page"] for op in res.edit["ops"] if op["op"] == "infill"] == [3]
    assert len(seen_texts) == 2

    calls = 0
    res_oq = runner.run_chapter(
        seg, empty_dec, opts._replace(has_open_question_fn=lambda sig: sig == p3_cap["signature"]), scan=scan
    )
    assert res_oq.edit is not None
    assert 3 not in [op["page"] for op in res_oq.edit["ops"] if op["op"] == "infill"]

    dec_content = decision_store.Decisions.of_index(
        decision_store.index_of([_dec_row(70, "content")], [(70, "signature", p3_top["signature"], None)]), "s"
    )
    calls = 0
    res_ov = runner.run_chapter(seg, dec_content, opts, scan=scan)
    assert res_ov.edit is not None
    assert 3 not in [op["page"] for op in res_ov.edit["ops"] if op["op"] == "infill"]


@budget(load="fs", seconds=15.0)
def test_runner_ocr_stamps_pass3_trigger_rules(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Pass (3) runs 0 OCR calls when untriggered or junk-only, and triggers on content-decided stamp evidence."""
    monkeypatch.setattr(ml_scorer, "audited", lambda *_: False)
    seg = _eight_page_body_seg(tmp_path, "t")
    empty_dec = decision_store.Decisions.of_index(decision_store.index_of([], []), "s")
    p4_unit = next(u for u in seg.units if any(sp["page"] == 4 for sp in u["pages"]))
    scan = runner.ScanChapterResult(
        seg=seg,
        extras=propose_lookup.PageScanExtras((), (), (), {}),
        evidence={},
        sightings=(),
        repeating=propose_lookup.RepeatingResult((), None, frozenset()),
        skipped_ocr_ids=frozenset(),
    )
    ocr_calls = 0

    def count_boxes(_im: Image.Image) -> list[ocr.TextBox]:
        nonlocal ocr_calls
        ocr_calls += 1
        return []

    opts = _opts(write_nothing=True)._replace(
        words=_stamp_words(),
        series_has_ocr_stamp=False,
        ocr_boxes_fn=count_boxes,
    )
    res_clean = runner.run_chapter(seg, empty_dec, opts, scan=scan)
    assert res_clean.status == "done"
    assert ocr_calls == 0

    dec_c = decision_store.Decisions.of_index(
        decision_store.index_of([_dec_row(71, "content")], [(71, "signature", p4_unit["signature"], None)]), "s"
    )
    dec_j = decision_store.Decisions.of_index(
        decision_store.index_of([_dec_row(72, "junk")], [(72, "signature", p4_unit["signature"], None)]), "s"
    )
    scan_trig = scan._replace(evidence={p4_unit["id"]: _stamp_ev("asurascans.com", 1000)})
    ocr_calls = 0
    runner.run_chapter(seg, dec_c, opts, scan=scan_trig)
    assert ocr_calls > 0
    ocr_calls = 0
    runner.run_chapter(seg, dec_j, opts, scan=scan_trig)
    assert ocr_calls == 0


@budget(load="fs", seconds=20.0)
def test_runner_ocr_stamps_pass3_strip_body_and_pass2_evaluated_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Pass (3) Branch B passes ocr_text to ML; Pass (2) evaluated guard blocks Branch A retry."""
    monkeypatch.setattr(ml_scorer, "audited", lambda *_: False)
    arr = np.full((12000, 600, 3), 255, dtype=np.uint8)
    arr[0:4000] = _make_art(4000, 600, seed=131)
    arr[4900:5600] = _make_art(700, 600, seed=132)
    arr[6000:12000] = _make_art(6000, 600, seed=133)
    p, n, s = _save_page(tmp_path, "strip_body.png", arr)
    seg = segment.segment_chapter([p], [n], [s], layout="strip")
    body_blk = next(u for u in seg.units if u["zone"] == "body")
    empty_dec = decision_store.Decisions.of_index(decision_store.index_of([], []), "s")
    seen_texts: list[str] = []

    def score_body(inp: ml_scorer.ScoreInput) -> ml_scorer.Score:
        seen_texts.append(inp.text)
        return ml_scorer.Score(0.50 if "promo" in inp.text else 0.05, "keep")

    scan = runner.ScanChapterResult(
        seg=seg,
        extras=propose_lookup.PageScanExtras((), (), (), {}),
        evidence={},
        sightings=(),
        repeating=propose_lookup.RepeatingResult((), None, frozenset()),
        skipped_ocr_ids=frozenset(),
    )
    opts = _opts(write_nothing=True)._replace(
        words=_stamp_words(),
        series_has_ocr_stamp=True,
        ml_score_fn=score_body,
        ocr_boxes_fn=lambda im: (
            [((260, 80, 400, 110), "asurascans.com"), ((60, 200, 180, 230), "promo")] if im.height == 700 else []
        ),
    )
    res_promo = runner.run_chapter(seg, empty_dec, opts, scan=scan)
    assert any("promo" in t for t in seen_texts)
    assert res_promo.edit is not None
    assert not any(op["op"] == "infill" for op in res_promo.edit["ops"])

    seen_texts.clear()
    res_art = runner.run_chapter(
        seg,
        empty_dec,
        opts._replace(
            ocr_boxes_fn=lambda im: (
                [((260, 80, 400, 110), "asurascans.com"), ((60, 200, 180, 230), "dialogue")] if im.height == 700 else []
            )
        ),
        scan=scan,
    )
    assert any("dialogue" in t for t in seen_texts)
    assert res_art.edit is not None
    assert any(op["op"] == "infill" for op in res_art.edit["ops"])
    assert body_blk["zone"] == "body"

    specs = [_save_page(tmp_path, f"evg{i}.png", _make_art(1000, 600, seed=140 + i)) for i in range(8)]
    seg_p = segment.segment_chapter([x[0] for x in specs], [x[1] for x in specs], [x[2] for x in specs], layout="pages")
    mid_u = next(u for u in seg_p.units if any(sp["page"] == 3 for sp in u["pages"]))
    scan_p = runner.ScanChapterResult(
        seg=seg_p,
        extras=propose_lookup.PageScanExtras((), (), (), {}),
        evidence={mid_u["id"]: _stamp_ev("asurascans.com", 1000)._replace(text_hits=(), domain_hit=False)},
        sightings=(),
        repeating=propose_lookup.RepeatingResult((), None, frozenset()),
        skipped_ocr_ids=frozenset(),
    )
    res_gated = runner.run_chapter(
        seg_p,
        empty_dec,
        opts._replace(
            ml_score_fn=lambda inp: ml_scorer.Score(0.50 if inp.key == mid_u["signature"] else 0.05, "keep"),
            ocr_boxes_fn=lambda im: [((260, 80, 400, 110), "asurascans.com")] if im.height == 1000 else [],
        ),
        scan=scan_p,
    )
    assert res_gated.edit is not None
    assert 3 not in [op["page"] for op in res_gated.edit["ops"] if op["op"] == "infill"]


def _run_stamp_on_page_3(tmp_path: Path, route: str, *, crossed: bool, asked: bool = False) -> runner.RunResult:
    """Run 8 pages with an asura line on plain ground in page 3; `crossed`: a dark stroke crosses its mask's edge."""
    pages = [_make_art(1000, 600, seed=150 + i) for i in range(8)]
    pages[3][:60] = pages[3][940:] = 255  # makes the art between them a body block of its own
    pages[3][340:520, 150:510] = 255
    if crossed:
        pages[3][436:500, 300:340] = 20
    specs = [_save_page(tmp_path, f"edge{i}.png", arr) for i, arr in enumerate(pages)]
    seg = segment.segment_chapter([x[0] for x in specs], [x[1] for x in specs], [x[2] for x in specs], layout="pages")
    unit = next(u for u in seg.units if u["rows"] == (3060, 3940))
    evidence = _stamp_ev("asurascans.com", 880)
    if route == "cached":
        evidence = evidence._replace(text_hits=(), domain_hit=False)
    decided = [(80, "signature", unit["signature"], None)] if route == "kept" else []
    dec = decision_store.Decisions.of_index(
        decision_store.index_of([_dec_row(80, "contains junk")] if route == "kept" else [], decided), "s"
    )
    scan = runner.ScanChapterResult(
        seg=seg,
        extras=propose_lookup.PageScanExtras((), (), (), {}),
        evidence={} if route == "body" else {unit["id"]: evidence},
        sightings=(),
        repeating=propose_lookup.RepeatingResult((), None, frozenset()),
        skipped_ocr_ids=frozenset(),
    )

    def boxes(im: Image.Image) -> list[ocr.TextBox]:
        rgb = np.asarray(im)
        if np.array_equal(rgb, pages[3]):
            return [((260, 400, 400, 430), "asurascans.com")]
        return [((260, 340, 400, 370), "asurascans.com")] if np.array_equal(rgb, pages[3][60:940]) else []

    opts = _opts(write_nothing=True)._replace(
        words=_stamp_words(),
        series_has_ocr_stamp=True,
        ml_score_fn=lambda _inp: ml_scorer.Score(0.05, "keep"),
        ocr_boxes_fn=boxes,
        has_open_question_fn=lambda _sig: asked,
    )
    return runner.run_chapter(seg, dec, opts, scan=scan)


def _infilled_pages(res: runner.RunResult) -> list[int]:
    assert res.edit is not None
    return [op["page"] for op in res.edit["ops"] if op["op"] == "infill"]


@budget(load="fs", seconds=5.0)
@pytest.mark.parametrize("route", ["kept", "cached", "proposed", "body"])
def test_runner_paints_a_stamp_with_a_clean_mask_edge_by_each_route(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, route: str
):
    """The kept, cached, proposed and body-scan routes each paint page 3's stamp when no ink crosses its mask's edge."""
    monkeypatch.setattr(ml_scorer, "audited", lambda *_: False)
    assert _infilled_pages(_run_stamp_on_page_3(tmp_path, route, crossed=False)) == [3]


@budget(load="fs", seconds=5.0)
@pytest.mark.parametrize(
    ("route", "status", "kept"),
    [("kept", "done", 1), ("cached", "done", 0), ("proposed", "waiting", 0), ("body", "done", 0)],
    ids=["kept", "cached", "proposed", "body"],
)
def test_runner_no_pass_paints_a_stamp_refused_for_its_mask_edge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, route: str, status: str, kept: int
):
    """A stamp refused for ink across its mask's edge is painted by no pass: `kept` stays, a proposal stays open."""
    monkeypatch.setattr(ml_scorer, "audited", lambda *_: False)
    res = _run_stamp_on_page_3(tmp_path, route, crossed=True)
    assert _infilled_pages(res) == []
    assert res.status == status, res.reason
    judged = res.dossier.judged_units if res.dossier is not None else ()
    assert sum(j.resolution == "kept" for j in judged) == kept


@budget(load="fs")
def test_runner_pages_subsplit_runs_with_empty_final_proposals(tmp_path: Path):
    """On pages, an undecided glued-card leaf with weak-only OCR splits even when final_proposals is empty."""
    # Plain white 120px header with small textured LIKEMANGA.NET logo (signable, plain_frac >= 0.75); gutter [120, 136).
    a0 = _make_art(900, 600, seed=71)
    a0[:120] = 255
    a0[30:85, 220:380] = _make_art(55, 160, seed=79)
    a0[120:136] = 255
    a0[116:120] = 30
    p0, n0, s0 = _save_page(tmp_path, "001.png", a0)
    seg = segment.segment_chapter([p0], [n0], [s0], layout="pages", aspects=(1.5,))
    words: ocr.WordLists = {"keywords": [".net"], "weak": [".net"], "paired": [], "suppress": []}
    opts = _opts(write_nothing=False)._replace(
        words=words,
        ocr_fn=lambda ims: ["LIKEMANGA.NET\nStory" if im.height > 300 else "LIKEMANGA.NET" for im in ims],
        ocr_lines_fn=lambda _im: [(40, 75, "LIKEMANGA.NET"), (300, 340, "Story")],
    )
    dec_empty = decision_store.Decisions.of_index(decision_store.Index([], []), "s")
    res = runner.run_chapter(seg, dec_empty, opts)
    assert res.status == "waiting"
    assert any(q.unit_kind == "block" and q.rows[1] <= 120 for q in res.questions)
    assert not any(q.rows[0] >= 136 for q in res.questions)


@budget(load="fs")
def test_runner_pages_subsplit_cj_clears_when_banner_removed_and_remainder_clean(tmp_path: Path):
    """CJ leaf splits on pages; banner removed + clean remainder suppresses remainder and clears kept note."""
    a0 = _make_art(800, 500, seed=72)
    a0[160:180] = 255
    p0, n0, s0 = _save_page(tmp_path, "001.png", a0)
    seg = segment.segment_chapter([p0], [n0], [s0], layout="pages", aspects=(1.6,))
    leaf = next(u for u in seg.units if u["kind"] == "leaf")
    words: ocr.WordLists = {"keywords": ["discord"], "weak": [], "paired": [], "suppress": []}

    def _ocr(ims: Sequence[Image.Image]) -> list[str]:
        return ["discord" if im.height < 220 else ("hello" if im.height < 700 else "discord\nhello") for im in ims]

    def _lines(_im: Image.Image) -> list[ocr.Line]:
        return [(40, 80, "discord"), (350, 390, "hello")]

    base_opts = _opts(write_nothing=False)._replace(words=words, ocr_fn=_ocr, ocr_lines_fn=_lines)
    dec_cj = decision_store.Decisions.of_index(
        decision_store.Index([_dec_row(201, "contains junk")], [(201, "signature", leaf["signature"], None)]), "s"
    )
    res_wait = runner.run_chapter(seg, dec_cj, base_opts)
    assert res_wait.status == "waiting"
    banner_q = next(q for q in res_wait.questions if q.rows == (0, 160))
    assert not any(q.rows == (180, 800) for q in res_wait.questions)

    dec_both = decision_store.Decisions.of_index(
        decision_store.Index(
            [_dec_row(201, "contains junk"), _dec_row(202, "junk")],
            [(201, "signature", leaf["signature"], None), (202, "signature", banner_q.key_value, None)],
        ),
        "s",
    )
    res_done = runner.run_chapter(seg, dec_both, base_opts)
    assert res_done.status == "done", res_done.reason
    assert res_done.kept_notes == ()
    assert res_done.dossier is not None
    cj_ju = [ju for ju in res_done.dossier.judged_units if ju.nature == "contains junk"]
    assert cj_ju
    assert all(ju.resolution is None for ju in cj_ju)


@budget(load="fs", seconds=1.5)
def test_runner_pages_subsplit_cj_keeps_when_remainder_not_clean(tmp_path: Path):
    """Out-of-band remainders are classified; constant 'discord' mock marks (180, 1100) dirty and keeps CJ parent."""
    # Width=500, height=1100 -> 2200 norm-px (exceeds PAGES_EDGE_OCR_PX=1800).
    a0 = _make_art(1100, 500, seed=73)
    a0[160:180] = 255
    p0, n0, s0 = _save_page(tmp_path, "001.png", a0)
    seg = segment.segment_chapter([p0], [n0], [s0], layout="pages", aspects=(2.2,))
    leaf = next(u for u in seg.units if u["kind"] == "leaf")
    words: ocr.WordLists = {"keywords": ["discord"], "weak": [], "paired": [], "suppress": []}

    def _ocr(ims: Sequence[Image.Image]) -> list[str]:
        return ["discord" if im.height < 220 else ("story" if im.height < 1000 else "discord\nstory") for im in ims]

    def _lines(_im: Image.Image) -> list[ocr.Line]:
        return [(40, 80, "discord"), (350, 390, "story")]

    base_opts = _opts(write_nothing=False)._replace(words=words, ocr_fn=_ocr, ocr_lines_fn=_lines)
    dec_cj = decision_store.Decisions.of_index(
        decision_store.Index([_dec_row(211, "contains junk")], [(211, "signature", leaf["signature"], None)]), "s"
    )
    res_wait = runner.run_chapter(seg, dec_cj, base_opts)
    assert res_wait.status == "waiting"
    banner_q = next(q for q in res_wait.questions if q.rows == (0, 160))

    dec_both = decision_store.Decisions.of_index(
        decision_store.Index(
            [_dec_row(211, "contains junk"), _dec_row(212, "junk")],
            [(211, "signature", leaf["signature"], None), (212, "signature", banner_q.key_value, None)],
        ),
        "s",
    )
    res_rem = runner.run_chapter(seg, dec_both, base_opts)
    assert res_rem.status == "waiting"
    rem_q = next(q for q in res_rem.questions if q.rows == (180, 1100))
    # Deciding the uncovered remainder `contains junk` keeps the parent `contains junk` (`kept`) too.
    dec_rem_cj = decision_store.Decisions.of_index(
        decision_store.Index(
            [_dec_row(211, "contains junk"), _dec_row(212, "junk"), _dec_row(213, "contains junk")],
            [
                (211, "signature", leaf["signature"], None),
                (212, "signature", banner_q.key_value, None),
                (213, "signature", rem_q.key_value, None),
            ],
        ),
        "s",
    )
    res_rem_done = runner.run_chapter(seg, dec_rem_cj, base_opts)
    assert res_rem_done.status == "done"
    assert res_rem_done.dossier is not None
    assert any(
        ju.decision_id == 211 and ju.nature == "contains junk" and ju.resolution == "kept"
        for ju in res_rem_done.dossier.judged_units
    )


@budget(load="fs", seconds=2.0)
def test_runner_pages_subsplit_cascading_top_and_bottom_clears_parent(tmp_path: Path):
    """A >1800 norm-px CJ leaf with both top and bottom glued cards cascades both splits and clears parent."""
    # Width=500, height=1050 -> 2100 norm-px. Top gutter [150, 170), bottom gutter [880, 900).
    # After top card [0, 170) removed, remaining (170, 1050) is 880 px = 1760 norm-px <= 1800 norm-px.
    a0 = _make_art(1050, 500, seed=74)
    a0[0:150, :, 0] = 200
    a0[150:170] = 255
    a0[880:900] = 255
    a0[900:1050, :, 2] = 200
    p0, n0, s0 = _save_page(tmp_path, "001.png", a0)
    seg = segment.segment_chapter([p0], [n0], [s0], layout="pages", aspects=(2.2,))
    leaf = next(u for u in seg.units if u["kind"] == "leaf")
    words: ocr.WordLists = {"keywords": ["discord"], "weak": [], "paired": [], "suppress": []}

    def _ocr(ims: Sequence[Image.Image]) -> list[str]:
        out: list[str] = []
        for im in ims:
            arr = np.asarray(im.convert("RGB"))
            top_hit = bool((arr[:40, :, 0] == 200).all())
            bot_hit = bool((arr[-40:, :, 2] == 200).all())
            parts = [p for p, ok in (("discord top", top_hit), ("story", True), ("discord bot", bot_hit)) if ok]
            out.append("\n".join(parts))
        return out

    def _lines_ctx(im: Image.Image) -> list[ocr.Line]:
        arr = np.asarray(im.convert("RGB"))
        lines: list[ocr.Line] = []
        if bool((arr[:40, :, 0] == 200).all()):
            lines.append((30, 70, "discord top"))
        lines.append((im.height // 2 - 20, im.height // 2 + 20, "story"))
        if bool((arr[-40:, :, 2] == 200).all()):
            lines.append((im.height - 90, im.height - 50, "discord bot"))
        return lines

    base_opts = _opts(write_nothing=False)._replace(words=words, ocr_fn=_ocr, ocr_lines_fn=_lines_ctx)
    dec_cj = decision_store.Decisions.of_index(
        decision_store.Index([_dec_row(221, "contains junk")], [(221, "signature", leaf["signature"], None)]), "s"
    )
    res_1 = runner.run_chapter(seg, dec_cj, base_opts)
    assert res_1.status == "waiting"
    top_qs = [q for q in res_1.questions if q.rows == (0, 150)]
    assert top_qs, f"expected top banner (0, 150), got {[(q.unit_kind, q.rows) for q in res_1.questions]}"
    top_q = top_qs[0]

    dec_2 = decision_store.Decisions.of_index(
        decision_store.Index(
            [_dec_row(221, "contains junk"), _dec_row(222, "junk")],
            [(221, "signature", leaf["signature"], None), (222, "signature", top_q.key_value, None)],
        ),
        "s",
    )
    res_2 = runner.run_chapter(seg, dec_2, base_opts)
    assert res_2.status == "waiting"
    bot_q = next(q for q in res_2.questions if q.rows == (900, 1050))

    dec_3 = decision_store.Decisions.of_index(
        decision_store.Index(
            [_dec_row(221, "contains junk"), _dec_row(222, "junk"), _dec_row(223, "junk")],
            [
                (221, "signature", leaf["signature"], None),
                (222, "signature", top_q.key_value, None),
                (223, "signature", bot_q.key_value, None),
            ],
        ),
        "s",
    )
    res_done = runner.run_chapter(seg, dec_3, base_opts)
    assert res_done.status == "done", [(q.unit_kind, q.rows, q.reasons) for q in res_done.questions]
    assert res_done.kept_notes == ()
    assert res_done.dossier is not None
    assert all(ju.resolution is None for ju in res_done.dossier.judged_units if ju.nature == "contains junk")


_CARD = "please read our translation of this series on discord asuracomic.net"
_CARD_WORDS: ocr.WordLists = {"keywords": ["discord"], "weak": [], "paired": [], "suppress": []}


def _bands(
    tmp_path: Path,
    bands: Sequence[tuple[int, str]],
    *,
    width: int = 500,
    gaps: Sequence[int] = (),
    tall: Sequence[str] = (),
):
    """Build a 1-page strip of art bands `(height, text)` with white rows between them, and its text readers.

    Bands of the same text are the same picture. A reader finds the picture it is given in the page by its first row
    of art, and returns the texts inside it: 1 line each, 10 rows high, or as high as its band for a text of `tall`.
    """
    gaps = gaps or (14,) * (len(bands) - 1)
    arr = _make_art(sum(h for h, _ in bands) + sum(gaps), width, seed=91)
    spans: list[tuple[int, int]] = []
    top = 0
    for (h, text), gap in zip(bands, (*gaps, 0), strict=True):
        spans.append((top, top + h))
        twin = next((i for i, (_, other) in enumerate(bands[: len(spans) - 1]) if text and other == text), None)
        if twin is not None:
            arr[top : top + h] = arr[slice(*spans[twin])]
        arr[top + h : top + h + gap] = 255
        top += h + gap
    path, name, size = _save_page(tmp_path, "bands.png", arr)
    seg = segment.segment_chapter([path], [name], [size], layout="strip")
    texts = [
        ((a + b) // 2, (b - a) // 2 - 10 if text in tall else 5, text)
        for (a, b), (_, text) in zip(spans, bands, strict=True)
        if text
    ]

    def lines(im: Image.Image) -> list[ocr.Line]:
        got = np.asarray(im.convert("RGB"))
        first = next((i for i, row in enumerate(got) if row.std() > 0), None)
        if first is None:
            return []
        lo = int(np.flatnonzero((arr == got[first]).all(axis=(1, 2)))[0]) - first
        return [(mid - half - lo, mid + half - lo, text) for mid, half, text in texts if lo <= mid < lo + im.height]

    opts = _opts(write_nothing=False)._replace(
        words=_CARD_WORDS,
        ocr_fn=lambda ims: ["\n".join(t for *_, t in lines(im)) for im in ims],
        ocr_lines_fn=lines,
    )
    return seg, spans, opts


def _decided(*rows: tuple[str, str, str, int | None]) -> decision_store.Decisions:
    """Return decisions of `(nature, key kind, key, height)`."""
    index = decision_store.index_of(
        [_dec_row(300 + i, nature) for i, (nature, *_) in enumerate(rows)],
        [(300 + i, kind, key, height) for i, (_, kind, key, height) in enumerate(rows)],
    )
    return decision_store.Decisions.of_index(index, "s")


_MIDDLE = [(130, "hello there"), (200, _CARD), (130, "go away")]


@budget(load="fs", seconds=2.0)
def test_a_card_inside_a_contains_junk_strip_block_is_carved_off_and_asked_about(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(ml_scorer, "audited", lambda *_: False)
    seg, spans, opts = _bands(tmp_path, _MIDDLE)
    block = seg.units[0]
    mixed = ("contains junk", "signature", block["signature"], None)
    certain = opts._replace(
        ml_score_fn=lambda _inp: ml_scorer.Score(0.99, "junk"),
        ml_auto_junk=True,
    )
    for run_opts in (opts, certain):
        res = runner.run_chapter(seg, _decided(mixed), run_opts)
        assert res.status == "waiting", "neither the domain rule nor the ML gate removes a split-off piece"
        assert [q.rows for q in res.questions] == [spans[1]]
        assert not res.ml_decisions
    again = runner.run_chapter(seg, _decided(mixed), opts)
    card = again.questions[0].key_value
    assert again.waiting_keys == runner.run_chapter(seg, _decided(mixed), opts).waiting_keys

    done = runner.run_chapter(seg, _decided(mixed, ("junk", "signature", card, None)), opts)
    assert done.status == "done", done.reason
    assert _removed(done, spans[1])
    assert not _removed(done, spans[0])
    assert not _removed(done, spans[2])
    assert done.kept_notes == (), "the rest is clean, so nothing is left for the resolver"


@budget(load="fs", seconds=1.0)
@pytest.mark.parametrize("rest", ["asurascans.com", "see mangadot.net/x"])
def test_a_carved_block_stays_kept_while_its_rest_holds_a_stamp_or_address(tmp_path: Path, rest: str):
    seg, spans, opts = _bands(tmp_path, [(130, rest), *_MIDDLE[1:]])
    mixed = ("contains junk", "signature", seg.units[0]["signature"], None)
    card = runner.run_chapter(seg, _decided(mixed), opts).questions[0].key_value
    done = runner.run_chapter(seg, _decided(mixed, ("junk", "signature", card, None)), opts)
    assert done.status == "done", done.reason
    assert _removed(done, spans[1])
    assert done.kept_notes


@budget(load="fs", seconds=2.0)
def test_no_stored_wording_removes_a_split_off_piece(tmp_path: Path):
    seg, spans, opts = _bands(tmp_path, _MIDDLE)
    mixed = ("contains junk", "signature", seg.units[0]["signature"], None)
    wording = ("junk", "wording", _CARD, 400)
    res = runner.run_chapter(seg, _decided(mixed, wording), opts)
    assert res.status == "waiting"
    question = res.questions[0]
    assert (question.rows, question.wording, question.extra_keys) == (spans[1], None, ())
    assert res.waiting_units
    assert [unit.wording for unit in res.waiting_units] == [None], (
        "a stored wording that ended the wait would have the chapter ask again without end"
    )
    answered = _decided(mixed, wording, ("junk", "signature", question.key_value, None))
    assert _removed(runner.run_chapter(seg, answered, opts), spans[1])


@budget(load="fs", seconds=1.0)
def test_thin_art_between_2_removed_cards_stays(tmp_path: Path):
    bands = [(200, "hello there"), (100, _CARD), (30, ""), (100, _CARD), (200, "go away")]
    seg, spans, opts = _bands(tmp_path, bands)
    # `write_nothing` returns the edit so far while questions are open.
    cards = [q.key_value for q in runner.run_chapter(seg, _decided(), opts).questions]
    assert len(cards) == 2
    decided = _decided(*(("junk", "signature", card, None) for card in cards))
    res = runner.run_chapter(seg, decided, opts._replace(write_nothing=True))
    assert spans[2] in [q.rows for q in res.questions]
    assert _removed(res, spans[1])
    assert _removed(res, spans[3])
    assert not _removed(res, spans[2]), "an open piece is not cleaned away as a sliver between 2 cuts"


@budget(load="fs", seconds=2.0)
def test_what_is_not_carved(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    seg, _, opts = _bands(tmp_path, _MIDDLE)
    whole = seg.units[0]["rows"]
    mixed = _decided(("contains junk", "signature", seg.units[0]["signature"], None))
    late = runner.run_chapter(seg, mixed, opts._replace(max_rounds=2))
    assert late.status == "done", "no split in the last 2 rounds"
    assert late.kept_notes
    empty = _decided()
    held = offer.OfferRow(1, 1, None, "abc", 0, offer.WHOLE_PAGE, "2026-01-01T00:00:00Z")
    assert [q.rows for q in runner.run_chapter(seg, empty, opts._replace(offers=(held,))).questions] == [whole]
    monkeypatch.setattr(runner, "MAX_SUBSPLITS", 0)
    assert [q.rows for q in runner.run_chapter(seg, empty, opts).questions] == [whole]


@budget(load="fs", seconds=1.0)
def test_pages_and_clean_strips_never_enter_the_carve_step(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    tried: list[tuple[int, int]] = []
    monkeypatch.setattr(subsplit, "carve", lambda _ctx, rows, _ev: tried.append(rows))
    seg, _, opts = _bands(tmp_path, [(130, "hello there"), (200, "how are you"), (130, "go away")])
    assert runner.run_chapter(seg, _decided(), opts).status == "done"
    assert tried == [], "a strip with no question and no `contains junk` block"

    path, name, size = _save_page(tmp_path, "page.png", _make_art(700, 500, seed=92))
    pages = segment.segment_chapter([path], [name], [size], layout="pages", aspects=(1.4,))
    no_text = opts._replace(ocr_fn=lambda ims: ["" for _ in ims], ocr_lines_fn=lambda _im: [])
    mixed = _decided(*(("contains junk", "signature", u["signature"], None) for u in pages.units if u["signature"]))
    assert runner.run_chapter(pages, mixed, no_text).kept_notes
    assert tried == [], "a `pages` chapter"


@budget(load="fs", seconds=1.0)
def test_the_carve_step_leaves_the_edge_splits_card_whole(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    seg, spans, opts = _bands(tmp_path, [(100, _CARD), (60, "hot deals"), (100, _CARD), (400, "go away")])
    tried: list[tuple[int, int]] = []
    real = subsplit.carve

    def spy(ctx, rows, ev):
        tried.append(rows)
        return real(ctx, rows, ev)

    monkeypatch.setattr(subsplit, "carve", spy)
    res = runner.run_chapter(seg, _decided(), opts)
    assert [q.rows for q in res.questions] == [(0, spans[2][1])]
    assert tried == []


@budget(load="fs", seconds=1.0)
def test_a_mid_chapter_block_is_carved(tmp_path: Path):
    bands = [(900, ""), (90, "hello"), (90, _CARD), (90, "go"), (900, "")]
    seg, spans, opts = _bands(tmp_path, bands, width=100, gaps=(30, 4, 4, 30))
    body = [u for u in seg.units if u["zone"] == "body"]
    mixed = _decided(*(("contains junk", "signature", u["signature"], None) for u in body))
    res = runner.run_chapter(seg, mixed, opts)
    assert [q.rows for q in res.questions] == [spans[2]]


@budget(load="fs", seconds=2.0)
def test_a_card_the_ml_gate_removed_elsewhere_is_still_asked_about_beside_art(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(ml_scorer, "audited", lambda *_: False)
    card = "join our group on discord"
    bands = [(200, card), (130, "hello there"), (200, card), (130, "go away")]
    seg, spans, opts = _bands(tmp_path, bands, gaps=(100, 14, 14))
    alone, block = sorted(seg.units, key=lambda u: u["rows"])
    assert alone["rows"] == spans[0]
    scored = opts._replace(ml_score_fn=lambda _inp: ml_scorer.Score(0.99, "junk"), ml_auto_junk=True)
    res = runner.run_chapter(seg, _decided(("contains junk", "signature", block["signature"], None)), scored)
    assert [d.rows for d in res.ml_decisions] == [spans[0]]
    assert spans[2] in [q.rows for q in res.questions]


@budget(load="fs", seconds=1.0)
def test_the_edge_split_leaves_a_carved_piece_whole(tmp_path: Path):
    stamp, more = "asurascans.com", "tonight only"
    bands = [(130, stamp), (150, _CARD), (150, more), (130, stamp)]
    seg, spans, opts = _bands(tmp_path, bands, tall=(_CARD, more))
    mixed = _decided(("contains junk", "signature", seg.units[0]["signature"], None))
    res = runner.run_chapter(seg, mixed, opts)
    assert [q.rows for q in res.questions] == [(spans[1][0], spans[2][1])]


@budget(load="fs", seconds=2.0)
def test_a_carved_block_is_cleared_once_its_stamped_piece_is_painted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    seg, spans, opts = _bands(tmp_path, _MIDDLE)
    mixed = ("contains junk", "signature", seg.units[0]["signature"], None)
    card = runner.run_chapter(seg, _decided(mixed), opts).questions[0].key_value
    decided = _decided(mixed, ("contains junk", "signature", card, None))
    assert len(runner.run_chapter(seg, decided, opts).kept_notes) == 2, "the block and its piece"

    box = (100, spans[1][0] + 50, 120, spans[1][0] + 60)
    match = ocr_stamps.StampMatch("asura", 0, box, images.mask_text(np.ones((10, 20), dtype=bool)), spans[1])
    found = ocr_stamps.StampResult((match,), None)
    monkeypatch.setattr(ocr_stamps, "might_contain_stamp", lambda text: _CARD in text)
    monkeypatch.setattr(ocr_stamps, "find_stamps", lambda *_: found)
    done = runner.run_chapter(seg, decided, opts._replace(ocr_boxes_fn=lambda _im: [], write_nothing=True))
    assert done.status == "done", done.reason
    assert done.kept_notes == ()


@budget(load="fs", seconds=2.0)
def test_a_painted_stamp_never_replaces_the_question_on_a_junk_piece(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    seg, spans, opts = _bands(tmp_path, [_MIDDLE[0], (900, _CARD), _MIDDLE[2]])
    box = (100, spans[1][0] + 50, 120, spans[1][0] + 60)
    match = ocr_stamps.StampMatch("asura", 0, box, images.mask_text(np.ones((10, 20), dtype=bool)), spans[1])
    monkeypatch.setattr(ocr_stamps, "might_contain_stamp", lambda text: _CARD in text)
    monkeypatch.setattr(ocr_stamps, "find_stamps", lambda *_: ocr_stamps.StampResult((match,), None))
    res = runner.run_chapter(seg, _decided(), opts._replace(ocr_boxes_fn=lambda _im: [], write_nothing=True))
    assert spans[1] in [q.rows for q in res.questions]


@budget(load="fs", seconds=1.0)
def test_each_part_of_a_card_split_again_is_asked_about(tmp_path: Path):
    more = "tonight only"
    bands = [(130, "hello there"), (150, _CARD), (150, more), (130, "go away")]
    seg, spans, opts = _bands(tmp_path, bands, tall=(_CARD, more))
    mixed = _decided(("contains junk", "signature", seg.units[0]["signature"], None))
    asked = [q.rows for q in runner.run_chapter(seg, mixed, opts).questions]
    assert asked == [spans[0], spans[1]], "a part without a junk word may be the rest of the ad"


@budget(load="fs", seconds=2.0)
def test_both_parts_of_a_known_edge_card_are_asked_about(tmp_path: Path):
    more = "tonight only"
    seg, spans, opts = _bands(tmp_path, [(150, _CARD), (150, more), (900, "hello there")])
    known = ("junk", "wording", f"{_CARD} {more}", 2 * spans[1][1])
    asked = [q.rows for q in runner.run_chapter(seg, _decided(known), opts).questions]
    assert asked == [spans[0], spans[1]], "the part without a junk word would be published"


@budget(load="fs", seconds=3.0)
def test_what_the_edge_split_leaves_of_an_undecided_block_is_proposed_as_any_unit(tmp_path: Path):
    seg, spans, opts = _bands(tmp_path, [(200, _CARD), (1200, "hello there")])
    im = canvas.render_rows(seg.cv, *spans[1])
    sig = images.sig_to_str(images.signature(im))
    near = f"{int(sig[:16], 16) ^ 0xFF:016x}{sig[16:]}"
    res = runner.run_chapter(seg, _decided(("contains junk", "signature", near, None)), opts)
    assert [q.rows for q in res.questions] == [spans[0], spans[1]], "a mark no text names would be published"


@budget(load="fs", seconds=2.0)
def test_an_undecided_block_is_carved_only_when_its_rest_is_clean(tmp_path: Path):
    seg, spans, opts = _bands(tmp_path, _MIDDLE)
    assert [q.rows for q in runner.run_chapter(seg, _decided(), opts).questions] == [spans[1]]
    seg_dirty, _, opts_dirty = _bands(tmp_path, [(130, "see mangadot.net/x"), *_MIDDLE[1:]])
    res_dirty = runner.run_chapter(seg_dirty, _decided(), opts_dirty)
    assert [q.rows for q in res_dirty.questions] == [seg_dirty.units[0]["rows"]], "nobody would hear of the rest"
    # A short stamped remainder (260 norm px < 800) stays whole so card headers are not shredded.
    seg_st, _, opts_st = _bands(tmp_path, [(130, "asurascans.com"), *_MIDDLE[1:]])
    res_st = runner.run_chapter(seg_st, _decided(), opts_st)
    assert [q.rows for q in res_st.questions] == [seg_st.units[0]["rows"]]


@budget(load="fs", seconds=2.0)
def test_a_junk_answer_never_takes_the_thin_art_beside_its_card(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    carvings: list[subsplit.Carving | None] = []
    real_carve = subsplit.carve

    def spy(
        ctx: subsplit.SubsplitContext,
        rows: tuple[int, int],
        ev: propose.UnitEvidence | None,
    ) -> subsplit.Carving | None:
        got = real_carve(ctx, rows, ev)
        carvings.append(got)
        return got

    monkeypatch.setattr(subsplit, "carve", spy)
    for height, whole in ((500, False), (900, True)):
        seg, spans, opts = _bands(tmp_path, [(700, "hello there"), (10, ""), (height, _CARD)], gaps=(100, 8))
        rows = (spans[1][0], spans[2][1]) if whole else spans[2]
        assert rows in [q.rows for q in runner.run_chapter(seg, _decided(), opts).questions], (
            "only a card whose picture could match the block is shown with its art"
        )
    assert len(carvings) == 2
    assert all(c is not None for c in carvings)


@budget(load="fs", seconds=2.0)
@pytest.mark.parametrize(("rest", "kept"), [("hello there", 0), ("asurascans.com", 1), ("hello raws", 1)])
def test_a_contains_junk_block_split_at_its_edge_clears_only_with_a_clean_rest(tmp_path: Path, rest: str, kept: int):
    seg, spans, opts = _bands(tmp_path, [(900, rest), (200, _CARD)])
    opts = opts._replace(words={**_CARD_WORDS, "keywords": ["discord", "raws"], "weak": ["raws"]})
    mixed = ("contains junk", "signature", seg.units[0]["signature"], None)
    card = runner.run_chapter(seg, _decided(mixed), opts).questions[0]
    assert card.rows == spans[1]
    done = runner.run_chapter(seg, _decided(mixed, ("junk", "signature", card.key_value, None)), opts)
    assert done.status == "done", done.reason
    assert len(done.kept_notes) == kept


@budget(load="fs", seconds=2.0)
def test_stamped_remainder_under_800px_never_auto_deleted_by_rule1_wording_or_ml(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # On `pages`, a <800 norm px stamped remainder enters split_protected and is never auto-deleted.
    monkeypatch.setattr(ml_scorer, "audited", lambda *_: False)
    a0 = _make_art(600, 1000, seed=90)
    a0[:150] = 255
    for y in range(0, 146, 16):
        a0[y : min(y + 6, 150), 120:420] = 30
    a0[144:150, 120:420] = 30
    a0[150:170] = 255
    p0, n0, s0 = _save_page(tmp_path, "001.png", a0)
    seg = segment.segment_chapter([p0], [n0], [s0], layout="pages", aspects=(0.6,))
    words: ocr.WordLists = {"keywords": ["discord"], "weak": [], "paired": [], "suppress": []}

    def _lines(im: Image.Image) -> list[ocr.Line]:
        if im.height <= 160:
            return [(30, 60, "JOIN OUR DISCORD")]
        if im.height == 600:
            return [(30, 60, "JOIN OUR DISCORD"), (350, 390, "ASURACOMIC.NET"), (410, 440, "Story")]
        return [(150, 190, "ASURACOMIC.NET"), (210, 240, "Story")]

    def _ocr(ims: Sequence[Image.Image]) -> list[str]:
        return ["\n".join(t for *_, t in _lines(im)) for im in ims]

    dec = _decided(("junk", "wording", "asuracomic.net", 430))
    run_opts = _opts(write_nothing=False)._replace(
        words=words,
        ocr_fn=_ocr,
        ocr_lines_fn=_lines,
        ml_score_fn=lambda _inp: ml_scorer.Score(0.99, "junk"),
        ml_auto_junk=True,
    )
    res = runner.run_chapter(seg, dec, run_opts)
    assert res.status == "waiting"
    # On `pages`, the hard-seam banner (0, 150) may be auto-deleted by ML, while the <800 px
    # stamped remainder (170, 600) is protected via split_protected (lifted onto leaf (0, 600)).
    assert [m.rows for m in res.ml_decisions] == [(0, 150)]
    assert [q.rows for q in res.questions] == [(0, 600)]


@budget(load="fs", seconds=2.0)
def test_stamped_remainder_over_800px_cleared_by_proactive_ocr_stamps(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # Width=500, height=450 -> 900 norm px (>= 800 px proactive ocr_stamps threshold).
    seg, spans, opts = _bands(tmp_path, [(450, "ASURASCANS.COM"), (200, _CARD)])
    box = (100, spans[0][0] + 50, 140, spans[0][0] + 70)
    match = ocr_stamps.StampMatch("asura", 0, box, images.mask_text(np.ones((20, 40), dtype=bool)), spans[0])
    monkeypatch.setattr(ocr_stamps, "might_contain_stamp", lambda text: "asura" in text.lower())
    monkeypatch.setattr(ocr_stamps, "find_stamps", lambda *_: ocr_stamps.StampResult((match,), None))
    res = runner.run_chapter(seg, _decided(), opts._replace(ocr_boxes_fn=lambda _im: [], write_nothing=True))
    assert [q.rows for q in res.questions] == [spans[1]]


@budget(load="fs", seconds=2.0)
def test_dirty_split_protected_remainder_not_popped_by_proactive_ocr_stamps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # Two-ended tall pages (> 1800 norm px): top card peels off; out-of-band remainder holds promo phrase + stamp.
    a0 = _make_art(1200, 500, seed=91)
    a0[150:170] = 255
    p0, n0, s0 = _save_page(tmp_path, "001.png", a0)
    seg = segment.segment_chapter([p0], [n0], [s0], layout="pages", aspects=(2.4,))
    words: ocr.WordLists = {"keywords": ["discord"], "weak": [], "paired": [], "suppress": []}

    def _lines(im: Image.Image) -> list[ocr.Line]:
        if im.height <= 180:
            return [(30, 60, "JOIN OUR DISCORD")]
        if im.height == 1030:
            return [(200, 230, "ASURASCANS.COM"), (400, 430, "thanks for reading this chapter")]
        if im.height == 900:
            return [(30, 60, "JOIN OUR DISCORD"), (400, 430, "Story")]
        return [
            (30, 60, "JOIN OUR DISCORD"),
            (400, 430, "ASURASCANS.COM"),
            (700, 730, "thanks for reading this chapter"),
        ]

    def _ocr(ims: Sequence[Image.Image]) -> list[str]:
        return ["\n".join(t for *_, t in _lines(im)) for im in ims]

    match = ocr_stamps.StampMatch(
        "asura", 0, (100, 200, 140, 220), images.mask_text(np.ones((20, 40), dtype=bool)), (170, 1200)
    )
    monkeypatch.setattr(ocr_stamps, "might_contain_stamp", lambda text: "asura" in text.lower())
    monkeypatch.setattr(ocr_stamps, "find_stamps", lambda *_: ocr_stamps.StampResult((match,), None))
    opts = _opts(write_nothing=True)._replace(
        words=words, ocr_fn=_ocr, ocr_lines_fn=_lines, ocr_boxes_fn=lambda _im: []
    )
    res = runner.run_chapter(seg, _decided(), opts)
    assert res.status == "waiting"
    assert (170, 1200) in [q.rows for q in res.questions]


@budget(load="fs", seconds=2.0)
def test_pages_two_ended_over_1800px_and_stamp_header_footer_both_peel(tmp_path: Path):
    # >1800 norm px undecided pages leaf with cards at BOTH ends peels both cards.
    a0 = _make_art(1100, 500, seed=92)
    a0[140:160] = 255
    a0[940:960] = 255
    p0, n0, s0 = _save_page(tmp_path, "001.png", a0)
    seg = segment.segment_chapter([p0], [n0], [s0], layout="pages", aspects=(2.2,))
    words: ocr.WordLists = {"keywords": ["discord"], "weak": [], "paired": [], "suppress": []}

    def _lines(im: Image.Image) -> list[ocr.Line]:
        arr_im = np.asarray(im.convert("RGB"))
        has_top = int(arr_im[45, 250, 0]) == int(a0[45, 250, 0])
        if im.height <= 160:
            return [(30, 60, "JOIN OUR DISCORD")]
        if im.height == 1100:
            return [(30, 60, "JOIN OUR DISCORD"), (500, 530, "Story"), (1000, 1030, "JOIN OUR DISCORD")]
        if im.height == 940:
            return [(300, 330, "Story"), (850, 880, "JOIN OUR DISCORD")]
        if im.height == 900 and has_top:
            return [(30, 60, "JOIN OUR DISCORD"), (400, 430, "Story")]
        if im.height == 900:
            return [(300, 330, "Story"), (800, 830, "JOIN OUR DISCORD")]
        return [(300, 330, "Story")]

    def _ocr(ims: Sequence[Image.Image]) -> list[str]:
        return ["\n".join(t for *_, t in _lines(im)) for im in ims]

    res = runner.run_chapter(
        seg, _decided(), _opts(write_nothing=False)._replace(words=words, ocr_fn=_ocr, ocr_lines_fn=_lines)
    )
    assert res.status == "waiting"
    q_rows = sorted(q.rows for q in res.questions)
    assert (0, 140) in q_rows
    assert (960, 1100) in q_rows


@budget(load="fs", seconds=2.0)
def test_pages_paired_url_enters_split_off_and_is_not_auto_deleted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(ml_scorer, "audited", lambda *_: False)
    a0 = _make_art(600, 1000, seed=93)
    a0[:180] = 255
    for y in range(0, 176, 16):
        a0[y : min(y + 6, 180), 120:420] = 30
    a0[174:180, 120:420] = 30
    a0[180:200] = 255
    p0, n0, s0 = _save_page(tmp_path, "001.png", a0)
    seg = segment.segment_chapter([p0], [n0], [s0], layout="pages", aspects=(0.6,))
    words: ocr.WordLists = {
        "keywords": ["discord", "support us", "*scans"],
        "weak": ["*scans"],
        "paired": ["support us"],
        "suppress": [],
    }

    def _lines(im: Image.Image) -> list[ocr.Line]:
        if im.height <= 200:
            return [(30, 60, "READ AT VIOLETSCANS.ORG"), (70, 100, "TO SUPPORT US")]
        if im.height == 600:
            return [(30, 60, "READ AT VIOLETSCANS.ORG"), (70, 100, "TO SUPPORT US"), (350, 390, "Story")]
        return [(150, 190, "Story")]

    def _ocr(ims: Sequence[Image.Image]) -> list[str]:
        return ["\n".join(t for *_, t in _lines(im)) for im in ims]

    opts = _opts(write_nothing=False)._replace(
        words=words,
        ocr_fn=_ocr,
        ocr_lines_fn=_lines,
        ml_score_fn=lambda _inp: ml_scorer.Score(0.99, "junk"),
        ml_auto_junk=True,
    )
    res = runner.run_chapter(seg, _decided(), opts)
    assert res.status == "waiting"
    assert not res.ml_decisions
    assert (0, 180) in [q.rows for q in res.questions]


@budget(load="fs", seconds=2.0)
def test_pages_in_band_weak_keyword_remainder_is_proposed_as_dirty(tmp_path: Path):
    a0 = _make_art(600, 500, seed=94)
    a0[140:160] = 255
    p0, n0, s0 = _save_page(tmp_path, "001.png", a0)
    seg = segment.segment_chapter([p0], [n0], [s0], layout="pages", aspects=(1.2,))
    words: ocr.WordLists = {"keywords": ["discord", "*scans"], "weak": ["*scans"], "paired": [], "suppress": []}

    def _lines(im: Image.Image) -> list[ocr.Line]:
        if im.height <= 160:
            return [(30, 60, "JOIN OUR DISCORD")]
        if im.height == 600:
            return [(30, 60, "JOIN OUR DISCORD"), (350, 390, "Brought by NightScans")]
        return [(200, 240, "Brought by NightScans")]

    def _ocr(ims: Sequence[Image.Image]) -> list[str]:
        return ["\n".join(t for *_, t in _lines(im)) for im in ims]

    res = runner.run_chapter(
        seg, _decided(), _opts(write_nothing=False)._replace(words=words, ocr_fn=_ocr, ocr_lines_fn=_lines)
    )
    assert res.status == "waiting"
    assert (160, 600) in [q.rows for q in res.questions]


@budget(load="fs", seconds=2.0)
def test_retire_and_resegment_carries_split_protected_without_downgrading_dirty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # Top card peels off leaving (170, 1200) dirty; injected Round 2 removal of (1050, 1200)
    # retires (170, 1200) and carries dirty onto (170, 1030) so proactive ocr_stamps cannot pop it.
    a0 = _make_art(1200, 500, seed=95)
    a0[150:170] = 255
    a0[1030:1050] = 255
    p0, n0, s0 = _save_page(tmp_path, "001.png", a0)
    seg = segment.segment_chapter([p0], [n0], [s0], layout="pages", aspects=(2.4,))
    luma = np.full((20, 40), 120, dtype=np.uint8)
    luma[:10, :20] = 200
    bmask = np.ones((20, 40), dtype=bool)
    badge = badges.Badge(luma=luma, mask=bmask, width=200, fill=None, shape=False)
    raw_kv = "|".join(badge.key_text().split("|")[:2])
    cut_row = decision_store.DecisionRow(
        id=99,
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
        geometry=json.dumps({"kind": "cut", "pad_top": 0, "pad_bottom": 0}),
    )
    dec = decision_store.Decisions.of_index(
        decision_store.Index([cut_row], [(99, "template", raw_kv, None)]),
        "s",
    )
    tpl = next(iter(dec.search_templates().values()))
    p_bot: propose_lookup.Placement = {
        "id": 1_000_999,
        "kind": "placement",
        "template_id": tpl.template_id,
        "decision_id": 99,
        "key_value": raw_kv,
        "page": 0,
        "tight": (0, 1050, 500, 1200),
        "box": (0, 1050, 500, 1200),
        "rows": (1050, 1200),
        "fill": (255, 255, 255),
        "ring_frac": 1.0,
        "ground": "own",
        "tpl_kind": "cut",
        "pad_top": 0,
        "pad_bottom": 0,
        "shape": False,
        "mask": "",
        "flat": True,
        "infill": False,
        "parent": None,
    }
    extras = propose_lookup.PageScanExtras((p_bot,), (), (), {})
    scan = runner.ScanChapterResult(
        seg=seg,
        extras=extras,
        evidence={},
        sightings=(),
        repeating=propose_lookup.RepeatingResult((), None, frozenset()),
        skipped_ocr_ids=frozenset(),
    )
    words: ocr.WordLists = {"keywords": ["discord"], "weak": [], "paired": [], "suppress": []}

    def _lines(im: Image.Image) -> list[ocr.Line]:
        if im.height <= 160:
            return [(30, 60, "JOIN OUR DISCORD")]
        if im.height == 900:
            return [(30, 60, "JOIN OUR DISCORD"), (400, 430, "Story")]
        if im.height in (1030, 860):
            return [(200, 230, "ASURASCANS.COM"), (400, 430, "thanks for reading this chapter")]
        return [(30, 60, "JOIN OUR DISCORD"), (400, 430, "Story")]

    def _ocr(ims: Sequence[Image.Image]) -> list[str]:
        return ["\n".join(t for *_, t in _lines(im)) for im in ims]

    fired = False
    real_resolve = outcome.resolve

    def _wrapped_resolve(
        cv: canvas.Canvas,
        units: Sequence[segment.Unit],
        ex: propose_lookup.PageScanExtras,
        judgements: Mapping[int, propose_lookup.Judgement],
        opts: outcome.ResolveOptions | None = None,
    ) -> outcome.OutcomeResult:
        nonlocal fired
        res = real_resolve(cv, units, ex, judgements, opts)
        if not fired and any(u["rows"] == (170, 1200) for u in units):
            fired = True
            op: edit.RemoveRowsOp = {
                "op": "remove_rows",
                "page": 0,
                "rows": [1050, 1200],
                "cause": {"kind": "unit", "unit": 1_000_999, "decision": 99, "rule": None},
            }
            inj = outcome.UnitResolution(
                unit_id=1_000_999,
                key_kind="template",
                key_value=raw_kv,
                nature="junk",
                determiner="human",
                decision_id=99,
                rule=None,
                resolution="removed",
                note=None,
                ops=(op,),
            )
            resolutions = {**res.resolutions, 1_000_999: inj}
            return res._replace(
                ops=[*res.ops, op],
                resolutions=resolutions,
                taken_ranges=[*res.taken_ranges, (1050, 1200)],
                non_repeating_taken=[*res.non_repeating_taken, (1050, 1200)],
            )
        if not fired and 1_000_999 in res.resolutions:
            return res._replace(
                ops=[o for o in res.ops if not (o["cause"]["kind"] == "unit" and o["cause"]["unit"] == 1_000_999)],
                resolutions={k: v for k, v in res.resolutions.items() if k != 1_000_999},
                taken_ranges=[r for r in res.taken_ranges if r != (1050, 1200)],
                non_repeating_taken=[r for r in res.non_repeating_taken if r != (1050, 1200)],
            )
        return res

    monkeypatch.setattr(outcome, "resolve", _wrapped_resolve)
    match = ocr_stamps.StampMatch(
        "asura", 0, (100, 200, 140, 220), images.mask_text(np.ones((20, 40), dtype=bool)), (170, 1030)
    )
    monkeypatch.setattr(ocr_stamps, "might_contain_stamp", lambda text: "asura" in text.lower())
    monkeypatch.setattr(ocr_stamps, "find_stamps", lambda *_: ocr_stamps.StampResult((match,), None))
    opts = _opts(write_nothing=True)._replace(
        words=words, ocr_fn=_ocr, ocr_lines_fn=_lines, ocr_boxes_fn=lambda _im: []
    )
    res = runner.run_chapter(seg, dec, opts, scan=scan)
    assert fired
    assert res.status == "waiting"
    assert (170, 1030) in [q.rows for q in res.questions]


@budget(load="fs", seconds=2.0)
def test_proactive_ocr_stamps_does_not_pop_promo_phrase_proposal(tmp_path: Path):
    a0 = _make_art(1000, 500, seed=96)
    p0, n0, s0 = _save_page(tmp_path, "001.png", a0)
    seg = segment.segment_chapter([p0], [n0], [s0], layout="pages", aspects=(2.0,))
    words: ocr.WordLists = {"keywords": ["discord", ".com"], "weak": [".com"], "paired": [], "suppress": []}
    stamp_box: ocr.TextBox = ((200, 300, 320, 320), "ASURASCANS.COM")
    promo_box: ocr.TextBox = ((20, 800, 460, 840), "THANKS FOR READING THIS CHAPTER")
    # Control: without the promo box, the exact same stamp box matches cleanly.
    ctrl = ocr_stamps.find_stamps(seg.cv, seg.units[0], [stamp_box], ocr_stamps.StampContext(words=words, domains=()))
    assert len(ctrl.matches) == 1
    assert ctrl.refused is None

    promo_text = "ASURASCANS.COM\nTHANKS FOR READING THIS CHAPTER"
    opts = _opts(write_nothing=True)._replace(
        words=words,
        ocr_fn=lambda ims: [promo_text for _ in ims],
        ocr_boxes_fn=lambda _im: [stamp_box, promo_box],
    )
    res = runner.run_chapter(seg, _decided(), opts)
    assert res.status == "waiting"
    assert any(q.rows == (0, 1000) for q in res.questions)
    assert not any(
        r.rule is not None and r.rule.startswith("ocr_stamp:")
        for r in (res.dossier.judged_units if res.dossier is not None else ())
    )


@budget(load="fs", seconds=2.0)
def test_stitched_pages_lone_junction_split_off_and_body_remainder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(ml_scorer, "audited", lambda *_: False)
    # Two stitched pages stacked with an identical-color junction (lone_junction) separating a 160 px junk header
    # from a tall remainder that extends into zone="body".
    p0_arr = _make_art(1000, 500, seed=97)
    p0_arr[:160] = 200
    p0_arr[160:180] = 40
    p1_arr = _make_art(1000, 500, seed=98)
    p1_arr[:1000] = 40
    p1_arr[200:900, 40:460] = _make_art(700, 420, seed=99)
    p0, n0, s0 = _save_page(tmp_path, "001.png", p0_arr)
    p1, n1, s1 = _save_page(tmp_path, "002.png", p1_arr)
    base_seg = segment.segment_chapter([p0, p1], [n0, n1], [s0, s1], layout="pages", aspects=(2.0, 2.0))
    # Force a stitched canvas whose end zone covers only the top banner (so the remainder lies in zone="body")
    # and mark row 160 as a lone_junction seam.
    cv = replace(
        base_seg.cv,
        split=canvas.Split("stitched", 2),
        end_zones=canvas.EndZones(first_end=160, last_start=1950, first_pages=(0,), last_pages=(1,)),
    )
    junction_seam: dict[str, object] = {
        "row": 160,
        "start": 160,
        "end": 160,
        "kinds": frozenset({"lone_junction"}),
        "score": 0.1,
    }
    monkeypatch.setattr(
        subsplit.seams,
        "interior_seams",
        lambda *_args, **_kw: [junction_seam],
    )
    # Build a single outer block spanning [0, 1800) with zone="first" so it is eligible and its remainder enters body.
    blk: segment.Unit = {
        "id": 0,
        "kind": "block",
        "page_index": 0,
        "pages": [{"page": 0, "y0": 0, "y1": 1000}, {"page": 1, "y0": 0, "y1": 800}],
        "rows": (0, 1800),
        "box": (0, 0, 500, 1800),
        "zone": "first",
        "page_end": None,
        "ground": "own",
        "parent": None,
        "members": [],
        "seams": [],
        "signature": images.sig_to_str(images.signature(Image.fromarray(p0_arr[:200]))),
    }
    seg = replace(base_seg, cv=cv, units=[blk])
    words: ocr.WordLists = {"keywords": ["discord"], "weak": [], "paired": [], "suppress": []}

    def _lines(im: Image.Image) -> list[ocr.Line]:
        if im.height <= 180:
            return [(30, 60, "JOIN OUR DISCORD")]
        if im.height in (900, 1800):
            return [(30, 60, "JOIN OUR DISCORD"), (500, 540, "Story line")]
        return [(300, 340, "Story line")]

    def _ocr(ims: Sequence[Image.Image]) -> list[str]:
        return ["\n".join(t for *_, t in _lines(im)) for im in ims]

    real_reseg = segment.resegment_range

    def _fake_reseg(
        s: segment.SegmentResult,
        rng: tuple[int, int],
        *,
        next_id: int,
        taken: Sequence[tuple[int, int]] = (),
        cache: dict[str, Image.Image] | None = None,
    ) -> list[segment.Unit]:
        if rng == (0, 1800) and 160 in s.extra_splits:
            top: segment.Unit = {
                **blk,
                "id": next_id,
                "pages": [{"page": 0, "y0": 0, "y1": 160}],
                "rows": (0, 160),
                "zone": "first",
                "signature": images.sig_to_str(images.signature(Image.fromarray(p0_arr[:160]))),
            }
            rem: segment.Unit = {
                **blk,
                "id": next_id + 1,
                "pages": [{"page": 0, "y0": 160, "y1": 1000}, {"page": 1, "y0": 0, "y1": 800}],
                "rows": (160, 1800),
                "zone": "body",
                "signature": images.sig_to_str(images.signature(Image.fromarray(p1_arr[200:900]))),
            }
            return [top, rem]
        return real_reseg(s, rng, next_id=next_id, taken=taken, cache=cache)

    monkeypatch.setattr(segment, "resegment_range", _fake_reseg)
    opts = _opts(write_nothing=False)._replace(
        words=words,
        ocr_fn=_ocr,
        ocr_lines_fn=_lines,
        ml_score_fn=lambda _inp: ml_scorer.Score(0.99, "junk"),
        ml_auto_junk=True,
    )
    res = runner.run_chapter(seg, _decided(), opts)
    assert res.status == "waiting"
    assert not res.ml_decisions, "lone_junction banner must enter split_off and resist ML Auto-JUNK"
    assert (0, 160) in [q.rows for q in res.questions]
    assert (0, 1800) not in [q.rows for q in res.questions], "body remainder must not fail bad_zone"


@budget(load="fs", seconds=2.0)
def test_strip_undecided_carve_long_stamped_remainder_stays_protected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(ml_scorer, "audited", lambda *_: False)
    # Strip block: top card [0, 160), gutter [160, 180), >= 800 px stamped remainder [180, 1100).
    a0 = _make_art(1100, 1000, seed=101)
    a0[160:180] = 255
    p0, n0, s0 = _save_page(tmp_path, "001.png", a0)
    seg = segment.segment_chapter([p0], [n0], [s0], layout="strip")
    words: ocr.WordLists = {"keywords": ["discord", ".net"], "weak": [".net"], "paired": [], "suppress": []}
    junk_row = decision_store.DecisionRow(
        id=701,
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
        decision_store.index_of(
            [junk_row],
            [(701, "wording", "fooscans.net", 920)],
        ),
        "s",
    )

    def _lines(im: Image.Image) -> list[ocr.Line]:
        if im.height <= 180:
            return [(30, 60, "JOIN OUR DISCORD FOR MORE")]
        if im.height == 1100:
            return [(30, 60, "JOIN OUR DISCORD FOR MORE"), (400, 440, "FOOSCANS.NET"), (600, 640, "Story")]
        return [(200, 240, "FOOSCANS.NET"), (400, 440, "Story")]

    def _ocr(ims: Sequence[Image.Image]) -> list[str]:
        return ["\n".join(t for *_, t in _lines(im)) for im in ims]

    scores = iter([0.99, 0.01])

    def _score(_inp: ml_scorer.ScoreInput) -> ml_scorer.Score:
        prob = next(scores, 0.01)
        return ml_scorer.Score(prob, "junk" if prob > 0.5 else "keep")

    opts = _opts(write_nothing=False)._replace(
        words=words,
        ocr_fn=_ocr,
        ocr_lines_fn=_lines,
        ocr_boxes_fn=None,
        ml_score_fn=_score,
        ml_auto_junk=True,
    )
    res = runner.run_chapter(seg, dec, opts)
    assert res.status == "waiting"
    q_by_rows = {q.rows: q for q in res.questions}
    assert (180, 1100) in q_by_rows, "long stamped carved remainder must stay proposed and resist ML Auto-JUNK/KEEP"
    assert not any(k.key_kind == "wording" for k in q_by_rows[(180, 1100)].extra_keys), (
        "stamped carved remainder wording must be scrubbed"
    )
    assert not res.ml_decisions


@budget(load="fs", seconds=2.0)
def test_pages_paired_url_under_cj_parent_leaf_skips_split_protected(tmp_path: Path):
    # 2-block `pages` leaf decided `contains junk` (`kept`); child block 0 splits via `paired_url`, leaving a
    # >= 800 norm px non-PURE_JUNK_DOMAINS stamped remainder (so weak `.net` does not propose it either).
    # On that first split, `_from_cj` must see the parent leaf and set `skip_protect = True`.
    a0 = _make_art(1400, 1000, seed=102)
    a0[:180] = 255
    for y in range(0, 180, 18):
        a0[y : y + 3, 80:720] = 160
    a0[20:160, 120:260] = 20
    a0[180:200] = 255
    a0[1050:1070] = 255
    p0, n0, s0 = _save_page(tmp_path, "001.png", a0)
    base_seg = segment.segment_chapter([p0], [n0], [s0], layout="pages", aspects=(1.4,))
    leaf = next(u for u in base_seg.units if u["kind"] == "leaf")
    blk0: segment.Unit = {
        **leaf,
        "id": 10,
        "kind": "block",
        "rows": (0, 1050),
        "box": (0, 0, 1000, 1050),
        "pages": [{"page": 0, "y0": 0, "y1": 1050}],
        "parent": leaf["id"],
        "members": [],
        "signature": images.sig_to_str(images.signature(Image.fromarray(a0[:1050]))),
    }
    blk1: segment.Unit = {
        **leaf,
        "id": 11,
        "kind": "block",
        "rows": (1070, 1400),
        "box": (0, 1070, 1000, 1400),
        "pages": [{"page": 0, "y0": 1070, "y1": 1400}],
        "parent": leaf["id"],
        "members": [],
        "signature": images.sig_to_str(images.signature(Image.fromarray(a0[1070:1400]))),
    }
    leaf_u: segment.Unit = {**leaf, "members": [10, 11]}
    seg = replace(base_seg, units=[leaf_u, blk0, blk1])
    cj_row = decision_store.DecisionRow(
        id=801,
        series_key="s",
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
    )
    dec = decision_store.Decisions.of_index(
        decision_store.Index([cj_row], [(801, "signature", leaf_u["signature"], None)]),
        "s",
    )
    words: ocr.WordLists = {
        "keywords": ["support us", ".net", "*scans"],
        "weak": [".net", "*scans"],
        "paired": ["support us"],
        "suppress": [],
    }

    def _lines(im: Image.Image) -> list[ocr.Line]:
        if im.height <= 200:
            return [(30, 60, "READ AT FOOSCANS.NET"), (70, 100, "TO SUPPORT US")]
        if im.height == 1050:
            return [
                (30, 60, "READ AT FOOSCANS.NET"),
                (70, 100, "TO SUPPORT US"),
                (500, 540, "FOOSCANS.NET"),
                (700, 740, "Story"),
            ]
        if im.height in (850, 888):
            return [(300, 340, "FOOSCANS.NET"), (500, 540, "Story")]
        return [(100, 140, "Story")]

    def _ocr(ims: Sequence[Image.Image]) -> list[str]:
        return ["\n".join(t for *_, t in _lines(im)) for im in ims]

    res = runner.run_chapter(
        seg, dec, _opts(write_nothing=False)._replace(words=words, ocr_fn=_ocr, ocr_lines_fn=_lines)
    )
    assert res.status == "waiting"
    q_by_rows = {q.rows: q for q in res.questions}
    assert (0, 160) in q_by_rows
    assert (162, 1050) in q_by_rows
    assert propose.REASON_KEYWORD not in q_by_rows[(162, 1050)].reasons, (
        "stamped remainder under CJ parent leaf must skip split_protected on first split"
    )


def _dirty_sibling_lines(im: Image.Image) -> list[ocr.Line]:
    if im.height <= 160:
        return [(30, 60, "JOIN OUR DISCORD")]
    if im.height == 900:
        arr_im = np.asarray(im.convert("RGB"))
        if int(arr_im[155, 250, 0]) == 255:
            return [(30, 60, "JOIN OUR DISCORD"), (400, 430, "Brought by NightScans")]
        return [(200, 230, "ASURASCANS.COM"), (400, 430, "Story"), (780, 810, "JOIN OUR DISCORD")]
    by_h: dict[int, list[ocr.Line]] = {
        1050: [(30, 60, "JOIN OUR DISCORD"), (400, 430, "Brought by NightScans")],
        1000: [(200, 230, "ASURASCANS.COM"), (400, 430, "Story"), (860, 885, "JOIN OUR DISCORD")],
        830: [(200, 230, "ASURASCANS.COM"), (400, 430, "Brought by NightScans")],
    }
    return by_h.get(im.height, [(400, 430, "Story")])


@budget(load="fs", seconds=2.0)
def test_pages_subsplit_does_not_downgrade_existing_dirty_sibling(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # Split 1 on block 10 marks overlapping sibling (200, 1030) "dirty" in split_protected;
    # split 2 on block 11 yields (200, 1030) again among `children` as "stamped".
    # `new_children` + `_mark_split_protected` must preserve "dirty" so proactive ocr_stamps cannot pop (200, 1030).
    a0 = _make_art(1200, 500, seed=103)
    a0[150:170] = 255
    a0[1030:1050] = 255
    p0, n0, s0 = _save_page(tmp_path, "001.png", a0)
    base_seg = segment.segment_chapter([p0], [n0], [s0], layout="pages", aspects=(2.4,))
    leaf = next(u for u in base_seg.units if u["kind"] == "leaf")
    blk10: segment.Unit = {
        **leaf,
        "id": 10,
        "kind": "block",
        "rows": (0, 1050),
        "box": (0, 0, 500, 1050),
        "pages": [{"page": 0, "y0": 0, "y1": 1050}],
        "parent": leaf["id"],
        "members": [],
        "signature": images.sig_to_str(images.signature(Image.fromarray(a0[:1050]))),
    }
    blk11: segment.Unit = {
        **leaf,
        "id": 11,
        "kind": "block",
        "rows": (200, 1200),
        "box": (0, 200, 500, 1200),
        "pages": [{"page": 0, "y0": 200, "y1": 1200}],
        "parent": leaf["id"],
        "members": [],
        "signature": images.sig_to_str(images.signature(Image.fromarray(a0[200:1200]))),
    }
    seg = replace(base_seg, units=[{**leaf, "members": [10, 11]}, blk10, blk11])
    words: ocr.WordLists = {"keywords": ["discord", "*scans"], "weak": ["*scans"], "paired": [], "suppress": []}
    real_reseg = segment.resegment_range

    def _unit(base: segment.Unit, uid: int, y0: int, y1: int) -> segment.Unit:
        return {
            **base,
            "id": uid,
            "rows": (y0, y1),
            "box": (0, y0, 500, y1),
            "pages": [{"page": 0, "y0": y0, "y1": y1}],
            "signature": images.sig_to_str(images.signature(Image.fromarray(a0[y0:y1]))),
        }

    def _fake_reseg(
        s: segment.SegmentResult,
        rng: tuple[int, int],
        *,
        next_id: int,
        taken: Sequence[tuple[int, int]] = (),
        cache: dict[str, Image.Image] | None = None,
    ) -> list[segment.Unit]:
        if rng == (0, 1050):
            return [_unit(blk10, next_id, 0, 150), _unit(blk10, next_id + 1, 200, 1030)]
        if rng == (200, 1200):
            return [_unit(blk11, next_id, 200, 1030), _unit(blk11, next_id + 1, 1050, 1200)]
        return real_reseg(s, rng, next_id=next_id, taken=taken, cache=cache)

    monkeypatch.setattr(segment, "resegment_range", _fake_reseg)
    match = ocr_stamps.StampMatch(
        "asura", 0, (100, 200, 140, 220), images.mask_text(np.ones((20, 40), dtype=bool)), (200, 1030)
    )
    monkeypatch.setattr(ocr_stamps, "might_contain_stamp", lambda text: "asura" in text.lower())
    monkeypatch.setattr(ocr_stamps, "find_stamps", lambda *_: ocr_stamps.StampResult((match,), None))
    opts = _opts(write_nothing=True)._replace(
        words=words,
        ocr_fn=lambda ims: ["\n".join(t for *_, t in _dirty_sibling_lines(im)) for im in ims],
        ocr_lines_fn=_dirty_sibling_lines,
        ocr_boxes_fn=lambda _im: [],
    )
    res = runner.run_chapter(seg, _decided(), opts)
    assert res.status == "waiting"
    q_rows = [q.rows for q in res.questions]
    assert (0, 150) in q_rows
    assert (1050, 1200) in q_rows, "second split on blk11 must execute"
    assert (200, 1030) in q_rows, "dirty sibling must not be downgraded to stamped"


def _run_two_stamped_pages(
    tmp_path: Path, *, crossed: bool = False, decided: bool = False, asked: bool = False, prob: float = 0.05
) -> runner.RunResult:
    """Run 8 pages where 1 block spans pages 3 and 4, each with a stamp; a content block fills the rest of page 4."""
    pages = [_make_art(1000, 600, seed=170 + i) for i in range(8)]
    pages[3][:60] = 255
    pages[4][600:660] = pages[4][960:] = 255
    pages[3][340:520, 150:510] = pages[4][340:520, 150:510] = 255
    if crossed:
        pages[3][436:500, 300:340] = 20
    specs = [_save_page(tmp_path, f"two{i}.png", arr) for i, arr in enumerate(pages)]
    seg = segment.segment_chapter([x[0] for x in specs], [x[1] for x in specs], [x[2] for x in specs], layout="pages")
    assert {(3060, 4600), (4660, 4960)} <= {u["rows"] for u in seg.units}
    dec = decision_store.Decisions.of_index(
        decision_store.index_of(
            [_dec_row(81, "content")] if decided else [],
            [(81, "signature", next(u for u in seg.units if u["rows"] == (4660, 4960))["signature"], None)]
            if decided
            else [],
        ),
        "s",
    )
    scan = runner.ScanChapterResult(
        seg=seg,
        extras=propose_lookup.PageScanExtras((), (), (), {}),
        evidence={},
        sightings=(),
        repeating=propose_lookup.RepeatingResult((), None, frozenset()),
        skipped_ocr_ids=frozenset(),
    )
    page_sigs = [images.sig_to_str(images.signature(Image.fromarray(pages[i]))) for i in (3, 4)]
    line: ocr.TextBox = ((260, 400, 400, 430), "asurascans.com")
    low: ocr.TextBox = ((260, 750, 400, 780), "asurascans.com")

    def boxes(im: Image.Image) -> list[ocr.TextBox]:
        rgb = np.asarray(im)
        if np.array_equal(rgb, pages[4]):
            return [line, low] if decided else [line]
        return [line] if np.array_equal(rgb, pages[3]) else []

    opts = _opts(write_nothing=True)._replace(
        words=_stamp_words(),
        series_has_ocr_stamp=True,
        ml_score_fn=lambda _inp: ml_scorer.Score(prob, "keep"),
        ocr_boxes_fn=boxes,
        has_open_question_fn=lambda sig: asked and sig in page_sigs,
    )
    return runner.run_chapter(seg, dec, opts, scan=scan)


def _unpainted(res: runner.RunResult) -> list[dict[str, Any]]:
    assert res.dossier is not None
    assert not [j for j in res.dossier.judged_units if j.resolution == "kept" and j.determiner == "rule"]
    return cast("list[dict[str, Any]]", res.dossier.document.get("unpainted_stamps", []))


@budget(load="fs", seconds=5.0)
def test_runner_records_a_refused_stamp_after_painting_the_blocks_other_page(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """A block over 2 pages is recorded for page 3's refused stamp and page 4's clean one is painted all the same."""
    monkeypatch.setattr(ml_scorer, "audited", lambda *_: False)
    res = _run_two_stamped_pages(tmp_path, crossed=True)
    assert _infilled_pages(res) == [4]
    assert _unpainted(res) == [
        {"page": 3, "rows": [400, 430], "reason": "asura stamp edge crosses ink on plain ground"}
    ]
    assert res.kept_notes == ()


@budget(load="fs", seconds=5.0)
def test_runner_records_a_stamp_the_ml_gate_stops(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """The stamp of each page the ML gate does not clear is listed once."""
    monkeypatch.setattr(ml_scorer, "audited", lambda *_: False)
    res = _run_two_stamped_pages(tmp_path, prob=0.5)
    assert _infilled_pages(res) == []
    assert [(x["page"], x["reason"]) for x in _unpainted(res)] == [
        (3, "the ML gate did not clear the unit"),
        (4, "the ML gate did not clear the unit"),
    ]


@budget(load="fs", seconds=5.0)
def test_runner_records_the_stamps_of_a_page_left_for_its_decided_unit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Page 4 is not painted because 1 of its stamps lies on a decided block: only its other stamp is listed."""
    monkeypatch.setattr(ml_scorer, "audited", lambda *_: False)
    scored: list[str] = []

    def passes(*_args: object, ocr_text: str) -> bool:
        scored.append(ocr_text)
        return True

    monkeypatch.setattr(runner, "_proactive_ml_passes", passes)
    res = _run_two_stamped_pages(tmp_path, decided=True)
    assert scored == ["asurascans.com"], "page 4 is left before the ML gate"
    assert _infilled_pages(res) == [3]
    assert _unpainted(res) == [{"page": 4, "rows": [400, 430], "reason": "a stamp of the page lies on a decided unit"}]


@budget(load="fs", seconds=5.0)
def test_runner_names_a_refusal_before_an_open_question_on_the_page(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Both pages have an open question: page 3's stamp is listed as refused, page 4's for the question."""
    monkeypatch.setattr(ml_scorer, "audited", lambda *_: False)
    res = _run_two_stamped_pages(tmp_path, crossed=True, asked=True)
    assert _infilled_pages(res) == []
    assert [(x["page"], x["reason"]) for x in _unpainted(res)] == [
        (3, "asura stamp edge crosses ink on plain ground"),
        (4, "a question on the unit is open"),
    ]


@budget(load="fs", seconds=5.0)
@pytest.mark.parametrize(
    ("route", "expected"),
    [
        ("cached", ["asura stamp edge crosses ink on plain ground"]),
        ("body", ["asura stamp edge crosses ink on plain ground"]),
        ("kept", []),
        ("proposed", None),
    ],
)
def test_runner_lists_a_refused_stamp_unless_its_unit_is_decided_or_proposed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, route: str, expected: list[str] | None
):
    """A refused stamp is listed for the cached and the body route; a kept unit's is its own record."""
    monkeypatch.setattr(ml_scorer, "audited", lambda *_: False)
    res = _run_stamp_on_page_3(tmp_path, route, crossed=True)
    if expected is None:
        assert res.dossier is None, "the chapter waits for its question"
        return
    assert res.dossier is not None
    listed = cast("list[dict[str, Any]]", res.dossier.document.get("unpainted_stamps", []))
    assert [x["reason"] for x in listed] == expected
    assert all(x["page"] == 3 and x["rows"] == [400, 430] for x in listed)


@budget(load="fs", seconds=5.0)
@pytest.mark.parametrize("covered", [False, True], ids=["bare", "painted-by-a-template"])
def test_runner_lists_a_stamp_the_ml_gate_stops_in_a_cached_unit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, covered: bool
):
    """A cached stamp the ML gate stops is listed; one that a remembered template painted before is not."""
    monkeypatch.setattr(ml_scorer, "audited", lambda *_: False)
    monkeypatch.setattr(runner, "_proactive_ml_passes", lambda *_, **_k: False)
    if covered:
        monkeypatch.setattr(runner, "_existing_overlay_boxes", lambda _state: {3: [(250, 390, 410, 440)]})
    res = _run_stamp_on_page_3(tmp_path, "cached", crossed=False)
    assert _infilled_pages(res) == []
    assert [x["reason"] for x in _unpainted(res)] == ([] if covered else ["the ML gate did not clear the unit"])


@budget(load="fs", seconds=5.0)
def test_runner_lists_a_stamp_in_a_cached_unit_no_pass_may_paint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A cached stamp in a unit every pass skips is listed after 1 reading of the unit."""
    monkeypatch.setattr(ml_scorer, "audited", lambda *_: False)
    monkeypatch.setattr(runner, "PROACTIVE_MIN_NORM_HEIGHT", 5000)
    res = _run_stamp_on_page_3(tmp_path, "cached", crossed=False)
    assert [x["reason"] for x in _unpainted(res)] == ["no stamp pass may paint in this unit"]


@budget(load="fs", seconds=5.0)
def test_runner_lists_a_refused_stamp_of_a_strip_body_block(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A strip's body block whose stamp touches other text is not painted: the stamp is listed by its page's rows."""
    monkeypatch.setattr(ml_scorer, "audited", lambda *_: False)
    arr = np.full((12000, 600, 3), 255, dtype=np.uint8)
    arr[0:4000] = _make_art(4000, 600, seed=131)
    arr[4900:5600] = _make_art(700, 600, seed=132)
    arr[6000:12000] = _make_art(6000, 600, seed=133)
    path, name, size = _save_page(tmp_path, "strip_refused.png", arr)
    seg = segment.segment_chapter([path], [name], [size], layout="strip")
    assert [u["rows"] for u in seg.units if u["zone"] == "body"] == [(4900, 5600)]
    scan = runner.ScanChapterResult(
        seg=seg,
        extras=propose_lookup.PageScanExtras((), (), (), {}),
        evidence={},
        sightings=(),
        repeating=propose_lookup.RepeatingResult((), None, frozenset()),
        skipped_ocr_ids=frozenset(),
    )
    lines: list[ocr.TextBox] = [((260, 80, 400, 110), "asurascans.com"), ((300, 112, 420, 140), "dialogue")]
    opts = _opts(write_nothing=True)._replace(
        words=_stamp_words(),
        series_has_ocr_stamp=True,
        ml_score_fn=lambda _inp: ml_scorer.Score(0.05, "keep"),
        ocr_boxes_fn=lambda im: lines if im.height == 700 else [],
    )
    res = runner.run_chapter(
        seg, decision_store.Decisions.of_index(decision_store.index_of([], []), "s"), opts, scan=scan
    )
    assert _infilled_pages(res) == []
    assert _unpainted(res) == [{"page": 0, "rows": [4980, 5010], "reason": "asura stamp overlaps non-stamp OCR text"}]


@budget(load="fs", seconds=5.0)
def test_runner_leaves_out_a_leafs_stamp_that_lies_on_a_decided_block(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """An undecided leaf holds 2 stamps, 1 on a block decided `content`: only the other is listed."""
    monkeypatch.setattr(ml_scorer, "audited", lambda *_: False)
    pages = [_make_art(1000, 600, seed=150 + i) for i in range(8)]
    pages[1][:60] = pages[1][340:420] = pages[1][940:] = 255  # 2 blocks inside the page's leaf
    specs = [_save_page(tmp_path, f"leaf{i}.png", arr) for i, arr in enumerate(pages)]
    seg = segment.segment_chapter([x[0] for x in specs], [x[1] for x in specs], [x[2] for x in specs], layout="pages")
    leaf = next(u for u in seg.units if u["rows"] == (1000, 2000))
    block = next(u for u in seg.units if u["rows"] == (1060, 1340))
    assert block["id"] in leaf["members"]
    dec = decision_store.Decisions.of_index(
        decision_store.index_of([_dec_row(82, "content")], [(82, "signature", block["signature"], None)]), "s"
    )
    scan = runner.ScanChapterResult(
        seg=seg,
        extras=propose_lookup.PageScanExtras((), (), (), {}),
        evidence={leaf["id"]: _stamp_ev("asurascans.com", 1000)._replace(text_hits=(), domain_hit=False)},
        sightings=(),
        repeating=propose_lookup.RepeatingResult((), None, frozenset()),
        skipped_ocr_ids=frozenset(),
    )
    lines: list[ocr.TextBox] = [((260, 160, 400, 190), "asurascans.com"), ((260, 600, 400, 630), "asurascans.com")]
    opts = _opts(write_nothing=True)._replace(
        words=_stamp_words(),
        series_has_ocr_stamp=True,
        ml_score_fn=lambda _inp: ml_scorer.Score(0.05, "keep"),
        ocr_boxes_fn=lambda im: lines if np.array_equal(np.asarray(im), pages[1]) else [],
    )
    res = runner.run_chapter(seg, dec, opts, scan=scan)
    assert _infilled_pages(res) == []
    assert [(x["page"], x["rows"]) for x in _unpainted(res)] == [(1, [600, 630])]


@budget(load="fs", seconds=5.0)
def test_runner_lists_a_stamp_in_a_cached_unit_with_an_open_question(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A cached stamp left for the question on its unit is listed with that reason."""
    monkeypatch.setattr(ml_scorer, "audited", lambda *_: False)
    res = _run_stamp_on_page_3(tmp_path, "cached", crossed=False, asked=True)
    assert _infilled_pages(res) == []
    assert [x["reason"] for x in _unpainted(res)] == ["a question on the unit is open"]


@budget(load="fs", seconds=5.0)
def test_runner_lists_a_stamp_of_a_leaf_and_its_block_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A leaf and the block in it both hold the stamp in cached text: it is listed once, as the block's refusal."""
    monkeypatch.setattr(ml_scorer, "audited", lambda *_: False)
    pages = [_make_art(1000, 600, seed=150 + i) for i in range(8)]
    pages[1][:60] = pages[1][620:680] = pages[1][940:] = 255
    specs = [_save_page(tmp_path, f"both{i}.png", arr) for i, arr in enumerate(pages)]
    seg = segment.segment_chapter([x[0] for x in specs], [x[1] for x in specs], [x[2] for x in specs], layout="pages")
    leaf = next(u for u in seg.units if u["rows"] == (1000, 2000))
    block = next(u for u in seg.units if u["rows"] == (1060, 1620))
    assert block["id"] in leaf["members"]
    ev = _stamp_ev("asurascans.com", 933)._replace(text_hits=(), domain_hit=False)
    scan = runner.ScanChapterResult(
        seg=seg,
        extras=propose_lookup.PageScanExtras((), (), (), {}),
        evidence={leaf["id"]: ev, block["id"]: ev},
        sightings=(),
        repeating=propose_lookup.RepeatingResult((), None, frozenset()),
        skipped_ocr_ids=frozenset(),
    )

    def boxes(im: Image.Image) -> list[ocr.TextBox]:
        rgb = np.asarray(im)
        if np.array_equal(rgb, pages[1]):
            return [((260, 160, 400, 190), "asurascans.com")]
        if np.array_equal(rgb, pages[1][60:620]):
            return [((260, 100, 400, 130), "asurascans.com"), ((300, 132, 420, 160), "dialogue")]
        return []

    opts = _opts(write_nothing=True)._replace(
        words=_stamp_words(),
        series_has_ocr_stamp=True,
        ml_score_fn=lambda _inp: ml_scorer.Score(0.05, "keep"),
        ocr_boxes_fn=boxes,
    )
    dec = decision_store.Decisions.of_index(decision_store.index_of([], []), "s")
    res = runner.run_chapter(seg, dec, opts, scan=scan)
    assert _infilled_pages(res) == []
    assert _unpainted(res) == [{"page": 1, "rows": [160, 190], "reason": "asura stamp overlaps non-stamp OCR text"}]


def _run_line_over_a_seam(
    tmp_path: Path, middle: list[np.ndarray], rows: tuple[int, int], *, cover: bool
) -> runner.RunResult:
    """Run 4 pages, `middle` and 4 more pages with an asura line at canvas `rows`, read in 1 cached block."""
    pages = [_make_art(1000, 600, seed=190 + i) for i in range(8)]
    pages[3][:60] = 255
    pages[4:4] = middle
    names = [f"seam{i:02}.png" for i in range(len(pages))]
    if cover:
        pages.insert(0, _make_art(1000, 600, seed=199))
        names.insert(0, "000_cover.png")
    specs = [_save_page(tmp_path, name, arr) for name, arr in zip(names, pages, strict=True)]
    seg = segment.segment_chapter([x[0] for x in specs], [x[1] for x in specs], [x[2] for x in specs], layout="pages")
    block = next(u for u in seg.units if u["kind"] == "block" and u["rows"][0] == 3060 and u["rows"][1] >= rows[1])
    top, end = block["rows"]
    line: ocr.TextBox = ((260, rows[0] - top, 400, rows[1] - top), "asurascans.com")
    ev = _stamp_ev("asurascans.com", end - top)._replace(text_hits=(), domain_hit=False)
    scan = runner.ScanChapterResult(
        seg=seg,
        extras=propose_lookup.PageScanExtras((), (), (), {}),
        evidence={block["id"]: ev},
        sightings=(),
        repeating=propose_lookup.RepeatingResult((), None, frozenset()),
        skipped_ocr_ids=frozenset(),
    )
    opts = _opts(write_nothing=True)._replace(
        words=_stamp_words(),
        series_has_ocr_stamp=True,
        ml_score_fn=lambda _inp: ml_scorer.Score(0.05, "keep"),
        ocr_boxes_fn=lambda im: [line] if im.height == end - top else [],
    )
    dec = decision_store.Decisions.of_index(decision_store.index_of([], []), "s")
    return runner.run_chapter(seg, dec, opts, scan=scan)


@budget(load="fs", seconds=5.0)
@pytest.mark.parametrize("cover", [False, True], ids=["pages", "cover-first"])
def test_runner_lists_a_line_over_a_seam_on_the_page_that_holds_more_of_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, cover: bool
):
    """20 of the line's 32 rows lie on the 4th page and 12 on the next: the 4th is named, by its archive index."""
    monkeypatch.setattr(ml_scorer, "audited", lambda *_: False)
    res = _run_line_over_a_seam(tmp_path, [], (3980, 4012), cover=cover)
    assert _unpainted(res) == [{"page": 3 + cover, "rows": [980, 1000], "reason": "stamp anchor spans multiple pages"}]


@budget(load="fs", seconds=5.0)
def test_runner_lists_a_line_no_page_holds_a_fifth_of(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A line over 8 slices of 5 rows each is listed on the first of them."""
    monkeypatch.setattr(ml_scorer, "audited", lambda *_: False)
    slices = [_make_art(5, 600, seed=200 + i) for i in range(8)]
    res = _run_line_over_a_seam(tmp_path, slices, (4000, 4040), cover=False)
    assert _unpainted(res) == [{"page": 4, "rows": [0, 5], "reason": "stamp anchor spans multiple pages"}]


@budget(load="fs", seconds=5.0)
@pytest.mark.parametrize(
    ("phrase", "expect_infilled"),
    [
        ("YOU CAN READ THE CHAPTER ON:", True),
        ("READ THIS SERIES ON:", False),
    ],
    ids=["opaque-thunder-painted", "translucent-thunder-ignored"],
)
def test_runner_pass3_thunder_opaque_requires_its_companion_across_boxes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, phrase: str, *, expect_infilled: bool
):
    """Pass 3 joins box texts so `thunder_opaque` paints on a body page while translucent Thunder leaves no noise."""
    monkeypatch.setattr(ml_scorer, "audited", lambda *_: False)
    pages = [_make_art(1200, 800, seed=220 + i) for i in range(8)]
    pages[3][300:600, 150:650] = 255
    specs = [_save_page(tmp_path, f"th{i}.png", arr) for i, arr in enumerate(pages)]
    seg = segment.segment_chapter([x[0] for x in specs], [x[1] for x in specs], [x[2] for x in specs], layout="pages")
    scan = runner.ScanChapterResult(
        seg=seg,
        extras=propose_lookup.PageScanExtras((), (), (), {}),
        evidence={},
        sightings=(),
        repeating=propose_lookup.RepeatingResult((), None, frozenset()),
        skipped_ocr_ids=frozenset(),
    )
    page3_boxes: list[ocr.TextBox] = [
        ((300, 420, 500, 442), phrase),
        ((300, 448, 500, 470), "EN-THUNDERSCANS.COM"),
    ]
    opts = _opts(write_nothing=True)._replace(
        words=_stamp_words(),
        series_has_ocr_stamp=True,
        ml_score_fn=lambda _inp: ml_scorer.Score(0.05, "keep"),
        ocr_boxes_fn=lambda im: page3_boxes if np.array_equal(np.asarray(im), pages[3]) else [],
    )
    dec = decision_store.Decisions.of_index(decision_store.index_of([], []), "s")
    res = runner.run_chapter(seg, dec, opts, scan=scan)
    assert _infilled_pages(res) == ([3] if expect_infilled else [])
    assert _unpainted(res) == []


@budget(load="fs", seconds=5.0)
@pytest.mark.parametrize(
    ("phrase", "expect_infilled"),
    [
        ("YOU CAN READ THE CHAPTER ON:", True),
        ("READ THIS SERIES ON:", False),
    ],
    ids=["opaque-thunder-painted", "translucent-thunder-ignored"],
)
def test_runner_pass3_strip_body_block_thunder_opaque_requires_companion_across_boxes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, phrase: str, *, expect_infilled: bool
):
    """Pass 3 body-block branch joins box texts on `strip` chapters for `thunder_opaque`."""
    monkeypatch.setattr(ml_scorer, "audited", lambda *_: False)
    arr = _make_art(20000, 800, seed=230)
    arr[8900:9000, :] = 255
    arr[10000:10100, :] = 255
    arr[9300:9600, 150:650] = 255
    spec = _save_page(tmp_path, "strip0.png", arr)
    seg = segment.segment_chapter([spec[0]], [spec[1]], [spec[2]], layout="strip")
    body = next(
        u for u in seg.units if u["zone"] == "body" and u["kind"] == "block" and u["rows"][0] <= 9500 <= u["rows"][1]
    )
    top, end = body["rows"]
    blk_boxes: list[ocr.TextBox] = [
        ((300, 9420 - top, 500, 9442 - top), phrase),
        ((300, 9448 - top, 500, 9470 - top), "EN-THUNDERSCANS.COM"),
    ]
    scan = runner.ScanChapterResult(
        seg=seg,
        extras=propose_lookup.PageScanExtras((), (), (), {}),
        evidence={},
        sightings=(),
        repeating=propose_lookup.RepeatingResult((), None, frozenset()),
        skipped_ocr_ids=frozenset(),
    )
    opts = _opts(write_nothing=True)._replace(
        words=_stamp_words(),
        series_has_ocr_stamp=True,
        ml_score_fn=lambda _inp: ml_scorer.Score(0.05, "keep"),
        ocr_boxes_fn=lambda im: blk_boxes if im.height == end - top else [],
    )
    dec = decision_store.Decisions.of_index(decision_store.index_of([], []), "s")
    res = runner.run_chapter(seg, dec, opts, scan=scan)
    assert _infilled_pages(res) == ([0] if expect_infilled else [])
    assert _unpainted(res) == []
