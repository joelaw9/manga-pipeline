"""Offline unit tests for scripts/ocr_benchmark.py."""

import json
from pathlib import Path

import pytest
from PIL import Image

from manga_pipeline.junk import ocr
from scripts import ocr_benchmark

from tests import base_cfg
from tests.timing import budget


def _make_item(tmp_path: Path, meta: ocr_benchmark.DecisionMeta, text: str, uh: int | None) -> ocr_benchmark.LoadedItem:
    img_path = tmp_path / f"{meta.id}.png"
    if not img_path.exists():
        Image.new("RGB", (1000, max(10, uh or 20)), "white").save(img_path)
    return ocr_benchmark.LoadedItem(
        meta=meta,
        info_text=text,
        unit_height=uh,
        image_path=img_path,
    )


@budget(load="fs")
def test_stratify_applies_buckets_and_per_series_caps(tmp_path):
    dm = ocr_benchmark.DecisionMeta
    items = [
        _make_item(tmp_path, dm(1, "S1", "junk", "i1"), "", 24),
        *[_make_item(tmp_path, dm(10 + i, "S1", "junk", f"i{10 + i}"), "", 24) for i in range(8)],
        _make_item(tmp_path, dm(30, "S2", "contains junk", "i30"), "", 120),
        _make_item(tmp_path, dm(40, "S2", "junk", "i40"), "short", 30),
        _make_item(tmp_path, dm(41, "S2", "junk", "i41"), "long enough wording text", 30),
        *[_make_item(tmp_path, dm(50 + i, "S3", "content", f"i{50 + i}"), "", 10) for i in range(6)],
    ]
    buckets = ocr_benchmark.stratify(items, {1}, limit=10, limit_bad_text=5)
    assert [x.meta.id for x in buckets["bad_text"]] == [1]
    assert 1 not in [x.meta.id for x in buckets["thin_empty"]], "bad_text items are not duplicated into other buckets"
    assert len(buckets["thin_empty"]) == 6, "thin_empty capped at 6 per series"
    assert [x.meta.id for x in buckets["tall_empty"]] == [30]
    assert [x.meta.id for x in buckets["short_text"]] == [40], "short_text excludes >= WORDING_MIN_CHARS"
    assert len(buckets["sliver_ctrl"]) == 4, "sliver_ctrl capped at 4 per series"


@budget(load="fs")
def test_load_infos_skips_and_counts_missing_or_malformed(tmp_path):
    decided = tmp_path / "decided"
    good = decided / "good"
    good.mkdir(parents=True)
    (good / "info.json").write_text(json.dumps({"text": "", "unit_height": 22}), encoding="utf-8")
    Image.new("RGB", (20, 22), "white").save(good / "unit.png")

    bad_json = decided / "bad"
    bad_json.mkdir(parents=True)
    (bad_json / "info.json").write_text("{broken", encoding="utf-8")
    Image.new("RGB", (20, 22), "white").save(bad_json / "unit.png")

    rows = [
        ocr_benchmark.DecisionMeta(1, "S", "junk", "good"),
        ocr_benchmark.DecisionMeta(1, "S", "junk", "good"),  # duplicate id deduped
        ocr_benchmark.DecisionMeta(2, "S", "junk", "missing"),
        ocr_benchmark.DecisionMeta(3, "S", "junk", "bad"),
    ]
    loaded, skipped = ocr_benchmark.load_infos(decided, rows)
    assert [x.meta.id for x in loaded] == [1]
    assert skipped == 2


@budget(load="fs")
def test_run_benchmark_formats_summary_and_diffs(tmp_path):
    cfg = base_cfg()
    dm = ocr_benchmark.DecisionMeta
    items = [
        _make_item(tmp_path, dm(1, "S1", "junk", "i1"), "", 24),
        _make_item(tmp_path, dm(2, "S1", "content", "i2"), "", 10),
    ]
    opts = ocr_benchmark.BenchmarkOptions(
        limits={"limit": 5, "limit_bad_text": 5},
        skipped_missing=3,
        baseline_fn=lambda _im: "",
        candidate_fn=lambda im: "JOIN OUR DISCORD" if im.height == 24 else "",
    )
    records, report = ocr_benchmark.run_benchmark(cfg, items, set(), opts)
    assert len(records) == 2
    assert "skipped_missing=3" in report
    assert "candidate: nonempty= 1/ 1" in report
    assert "kw_hit= 1" in report
    assert "[thin_empty] #1 sh=24: '' -> 'JOIN OUR DISCORD'" in report


@budget(load="fs")
def test_resolve_model_paths_defaults_single_candidate_flag_and_checks_existence(tmp_path):
    cfg = base_cfg()
    base_dir = tmp_path / "base"
    base_dir.mkdir()
    (base_dir / ocr.DET_MEDIUM_NAME).write_bytes(b"det")
    (base_dir / ocr.REC_MEDIUM_NAME).write_bytes(b"rec")
    cand_det = tmp_path / "cand_det.onnx"
    cand_det.write_bytes(b"cdet")

    args = ocr_benchmark.parse_args(["--model-dir", str(base_dir), "--det", str(cand_det)])
    resolved_base, cand = ocr_benchmark.resolve_model_paths(args, cfg)
    assert resolved_base == base_dir
    assert cand == (cand_det, base_dir / ocr.REC_MEDIUM_NAME)

    missing_args = ocr_benchmark.parse_args(["--model-dir", str(base_dir), "--rec", str(tmp_path / "nope.onnx")])
    with pytest.raises(FileNotFoundError, match="candidate OCR model missing"):
        ocr_benchmark.resolve_model_paths(missing_args, cfg)
