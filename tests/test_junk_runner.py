"""Unit tests for Phase 4.2 `runner.py` (2-pass scan + multi-round loop)."""

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from manga_pipeline import images
from manga_pipeline.junk import badges, decision_store, determine, marks, ocr, propose, propose_lookup, runner, segment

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
    opts = _opts()._replace(words=words, ocr_fn=lambda _im: "join our discord server")
    res = runner.run_chapter(seg, dec, opts)
    assert res.status == "waiting"
    assert res.dossier is None
    assert res.edit is None
    assert res.waiting_keys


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
        written_by=None,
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
    # Keep a plain 240 region around the infill box while adding art elsewhere so page 0 is NOT dropped as blank_end.
    p1_arr = np.full((120, 200, 3), 240, dtype=np.uint8)
    p1_arr[0:20, :] = _make_art(20, 200, seed=20)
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
        written_by=None,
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


def _make_spot_key() -> str:
    rgb = np.full((10, 10, 3), (220, 20, 20), dtype=np.uint8)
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
        written_by=None,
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
            ocr_fn=lambda _im: "discord credit",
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
