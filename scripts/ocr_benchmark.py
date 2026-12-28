"""Stratified read-only OCR benchmark harness over live `decided/` unit images.

Evaluates the configured primary OCR (`ocr.text`) and an optional candidate `(det, rec)` ONNX pair using the exact
same `ocr.text_with_reader` pipeline across 5 deterministic buckets (`bad_text`, `thin_empty`, `tall_empty`,
`short_text`, `sliver_ctrl`).

    python -m scripts.ocr_benchmark [--config PATH] [--device cpu|dml|cuda] [--model-dir DIR]
                                    [--det PATH] [--rec PATH] [--limit N] [--limit-bad-text N] [--out PATH]

Exit codes: 0 ok, 2 usage/invalid path error.
"""

import argparse
import json
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple, TypedDict, cast

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from manga_pipeline import config, db, settings
from manga_pipeline.junk import keys, ocr

WORKERS = 16
THIN_MIN_PX = 15
THIN_MAX_PX = 60
BUCKETS: tuple[str, ...] = ("bad_text", "thin_empty", "tall_empty", "short_text", "sliver_ctrl")
CAPS: dict[str, int | None] = {
    "bad_text": None,
    "thin_empty": 6,
    "tall_empty": 3,
    "short_text": 3,
    "sliver_ctrl": 4,
}
BAD_TEXT_SQL = """
    SELECT d.id, d.series_key, d.nature, d.images
    FROM decision d
    WHERE d.active AND 'bad-text' = ANY(d.tags) AND d.images IS NOT NULL
    ORDER BY d.id DESC
    LIMIT %s
"""
WORDINGLESS_SQL = """
    SELECT d.id, d.series_key, d.nature, d.images
    FROM decision d
    WHERE d.active
      AND d.images IS NOT NULL
      AND d.nature IN ('junk', 'contains junk')
      AND NOT EXISTS (
          SELECT 1 FROM decision_key k
          WHERE k.decision_id = d.id AND k.key_kind = 'wording'
      )
    ORDER BY d.id DESC
    LIMIT %s
"""
SLIVER_SQL = """
    SELECT d.id, d.series_key, d.nature, d.images
    FROM decision d
    WHERE d.active AND d.images IS NOT NULL
    ORDER BY d.id DESC
    LIMIT %s
"""


class DecisionMeta(NamedTuple):
    """Minimal database fields for 1 benchmark decision row."""

    id: int
    series_key: str
    nature: str
    images: str


class LoadedItem(NamedTuple):
    """1 decision whose `info.json` and `unit.png` were both readable."""

    meta: DecisionMeta
    info_text: str
    unit_height: int | None
    image_path: Path


class Sample(NamedTuple):
    """1 bucketed benchmark item with its decoded image loaded."""

    bucket: str
    item: LoadedItem
    image: Image.Image


class RunStat(TypedDict):
    """OCR result for 1 run on 1 unit."""

    text: str
    ms: float


class Record(TypedDict):
    """Benchmark output record for 1 sampled unit."""

    bucket: str
    id: int
    series: str
    nature: str
    info_text: str
    unit_height: int | None
    scaled_height: int
    baseline: RunStat
    candidate: RunStat | None


class BucketSummary(TypedDict):
    """Aggregated metrics for 1 bucket and 1 run."""

    n: int
    nonempty: int
    wording_ok: int
    kw_hit: int
    avg_ms: float
    med_ms: float


def _read_info_entry(decided_dir: Path, meta: DecisionMeta) -> LoadedItem | None:
    folder = decided_dir / meta.images
    info_path = folder / "info.json"
    img_path = folder / "unit.png"
    if not info_path.is_file() or not img_path.is_file():
        return None
    try:
        raw: object = json.loads(info_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(raw, dict):
        return None
    data = cast("dict[str, object]", raw)
    text_val = data.get("text")
    uh_val = data.get("unit_height")
    info_text = text_val if isinstance(text_val, str) else ""
    unit_height = uh_val if type(uh_val) is int else None
    return LoadedItem(meta=meta, info_text=info_text, unit_height=unit_height, image_path=img_path)


def load_infos(decided_dir: Path, rows: Sequence[DecisionMeta]) -> tuple[list[LoadedItem], int]:
    """Read `info.json` and check `unit.png` in parallel; return `(loaded, skipped_count)`."""
    unique: list[DecisionMeta] = []
    seen: set[int] = set()
    for row in rows:
        if row.id not in seen:
            seen.add(row.id)
            unique.append(row)

    def read_one(meta: DecisionMeta) -> LoadedItem | None:
        return _read_info_entry(decided_dir, meta)

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        results = list(pool.map(read_one, unique))
    loaded = [r for r in results if r is not None]
    return loaded, len(unique) - len(loaded)


def _bucket_match(bucket: str, item: LoadedItem, bad_ids: set[int]) -> bool:
    txt = item.info_text.strip()
    uh = item.unit_height
    is_junk = item.meta.nature in {"junk", "contains junk"}
    if bucket == "bad_text":
        return item.meta.id in bad_ids
    if uh is None:
        return False
    checks = {
        "thin_empty": is_junk and not txt and THIN_MIN_PX <= uh <= THIN_MAX_PX,
        "tall_empty": is_junk and not txt and uh > THIN_MAX_PX,
        "short_text": is_junk and bool(txt) and 1 <= len(ocr.normalize(txt)) < keys.WORDING_MIN_CHARS,
        "sliver_ctrl": not txt and uh < THIN_MIN_PX,
    }
    return checks.get(bucket, False)


def stratify(
    loaded: Sequence[LoadedItem],
    bad_ids: set[int],
    *,
    limit: int,
    limit_bad_text: int,
) -> dict[str, list[LoadedItem]]:
    """Assign loaded items into the 5 deterministic buckets with per-series caps."""
    out: dict[str, list[LoadedItem]] = {b: [] for b in BUCKETS}
    per_series: dict[str, dict[str, int]] = {b: {} for b in BUCKETS}
    limits: dict[str, int] = {
        "bad_text": limit_bad_text,
        "thin_empty": limit,
        "tall_empty": limit,
        "short_text": limit,
        "sliver_ctrl": limit,
    }
    for item in loaded:
        sk = item.meta.series_key
        for b in BUCKETS:
            if len(out[b]) >= limits[b]:
                continue
            cap = CAPS[b]
            if cap is not None and per_series[b].get(sk, 0) >= cap:
                continue
            if _bucket_match(b, item, bad_ids):
                out[b].append(item)
                per_series[b][sk] = per_series[b].get(sk, 0) + 1
                break
    return out


def _read_all(reader: ocr.Reader, chunks: Sequence[NDArray[np.uint8]]) -> list[str]:
    out: list[str] = []
    for chunk in chunks:
        out += [txt for _, txt in reader(chunk)]
    return out


def _run_samples(
    samples: Sequence[Sample],
    baseline_fn: Callable[[Image.Image], str],
    candidate_fn: Callable[[Image.Image], str] | None,
) -> list[Record]:
    if samples:
        warmup = Image.new("RGB", (64, 64), "white")
        baseline_fn(warmup)
        if candidate_fn is not None:
            candidate_fn(warmup)
    records: list[Record] = []
    for sample in samples:
        scaled_h = ocr.scale(sample.image, ocr.WIDTH).height
        t0 = time.perf_counter()
        base_txt = baseline_fn(sample.image)
        base_ms = round((time.perf_counter() - t0) * 1000, 1)
        cand_stat: RunStat | None = None
        if candidate_fn is not None:
            t1 = time.perf_counter()
            cand_txt = candidate_fn(sample.image)
            cand_ms = round((time.perf_counter() - t1) * 1000, 1)
            cand_stat = {"text": cand_txt, "ms": cand_ms}
        records.append(
            {
                "bucket": sample.bucket,
                "id": sample.item.meta.id,
                "series": sample.item.meta.series_key,
                "nature": sample.item.meta.nature,
                "info_text": sample.item.info_text,
                "unit_height": sample.item.unit_height,
                "scaled_height": scaled_h,
                "baseline": {"text": base_txt, "ms": base_ms},
                "candidate": cand_stat,
            }
        )
    return records


def summarize(records: Sequence[Record], words: ocr.WordLists, *, which: str) -> dict[str, BucketSummary]:
    """Compute per-bucket OCR summary metrics for `'baseline'` or `'candidate'`."""
    out: dict[str, BucketSummary] = {}
    for b in BUCKETS:
        sub = [r for r in records if r["bucket"] == b]
        stats: list[RunStat] = []
        heights: list[int] = []
        for r in sub:
            stat = r["baseline"] if which == "baseline" else r["candidate"]
            if stat is not None:
                stats.append(stat)
                heights.append(r["scaled_height"])
        n = len(stats)
        times = sorted(s["ms"] for s in stats)
        out[b] = {
            "n": n,
            "nonempty": sum(1 for s in stats if s["text"].strip()),
            "wording_ok": sum(1 for s in stats if keys.wording_key(s["text"]) is not None),
            "kw_hit": sum(1 for s, h in zip(stats, heights, strict=True) if ocr.text_hits(s["text"], h, words)),
            "avg_ms": round(sum(times) / n, 1) if n else 0.0,
            "med_ms": times[n // 2] if n else 0.0,
        }
    return out


def format_report(
    records: Sequence[Record],
    words: ocr.WordLists,
    *,
    skipped_missing: int,
    has_candidate: bool,
) -> str:
    """Render per-bucket summary table and baseline-vs-candidate diffs as text."""
    lines = [f"OCR benchmark ({len(records)} units, skipped_missing={skipped_missing})"]
    base_sum = summarize(records, words, which="baseline")
    cand_sum = summarize(records, words, which="candidate") if has_candidate else None
    for b in BUCKETS:
        bs = base_sum[b]
        lines.append(f"\n-- {b} (n={bs['n']}) --")
        lines.append(
            f"  baseline : nonempty={bs['nonempty']:2d}/{bs['n']:2d}  wording>=12={bs['wording_ok']:2d}"
            f"  kw_hit={bs['kw_hit']:2d}  avg={bs['avg_ms']:6.1f}ms  med={bs['med_ms']:6.1f}ms"
        )
        if cand_sum is not None:
            cs = cand_sum[b]
            lines.append(
                f"  candidate: nonempty={cs['nonempty']:2d}/{cs['n']:2d}  wording>=12={cs['wording_ok']:2d}"
                f"  kw_hit={cs['kw_hit']:2d}  avg={cs['avg_ms']:6.1f}ms  med={cs['med_ms']:6.1f}ms"
            )
    if has_candidate:
        diffs = [r for r in records if r["candidate"] is not None and r["candidate"]["text"] != r["baseline"]["text"]]
        lines.append(f"\nDiffs ({len(diffs)}):")
        for r in diffs:
            cand = r["candidate"]
            if cand is None:
                continue
            b_txt = r["baseline"]["text"].replace("\n", " | ")
            c_txt = cand["text"].replace("\n", " | ")
            lines.append(f"  [{r['bucket']}] #{r['id']} sh={r['scaled_height']}: {b_txt!r} -> {c_txt!r}")
    return "\n".join(lines) + "\n"


def _fetch_rows(cfg: config.Config, *, limit: int, limit_bad_text: int) -> tuple[list[DecisionMeta], set[int]]:
    wording_limit = max(3000, limit * 75)
    sliver_limit = max(2500, limit * 60)
    with db.read_only_snapshot(cfg) as conn:
        bad_rows = [
            DecisionMeta(int(r["id"]), str(r["series_key"]), str(r["nature"]), str(r["images"]))
            for r in conn.execute(BAD_TEXT_SQL, (limit_bad_text,)).fetchall()
        ]
        wording_rows = [
            DecisionMeta(int(r["id"]), str(r["series_key"]), str(r["nature"]), str(r["images"]))
            for r in conn.execute(WORDINGLESS_SQL, (wording_limit,)).fetchall()
        ]
        sliver_rows = [
            DecisionMeta(int(r["id"]), str(r["series_key"]), str(r["nature"]), str(r["images"]))
            for r in conn.execute(SLIVER_SQL, (sliver_limit,)).fetchall()
        ]
    bad_ids = {r.id for r in bad_rows}
    return [*bad_rows, *wording_rows, *sliver_rows], bad_ids


def _load_image(entry: tuple[str, LoadedItem]) -> Sample:
    bucket, item = entry
    with Image.open(item.image_path) as im:
        rgb = im.convert("RGB")
        rgb.load()
    return Sample(bucket=bucket, item=item, image=rgb)


def resolve_model_paths(
    args: argparse.Namespace,
    cfg: config.Config,
) -> tuple[Path, tuple[Path, Path] | None]:
    """Resolve and validate baseline model dir and optional candidate `(det, rec)` paths."""
    model_dir_arg: Path | None = args.model_dir
    base_dir = model_dir_arg if model_dir_arg is not None else ocr.models_dir(cfg)
    for name in (ocr.DET_MEDIUM_NAME, ocr.REC_MEDIUM_NAME):
        p = base_dir / name
        if not p.is_file():
            msg = f"baseline OCR model missing: {p}"
            raise FileNotFoundError(msg)
    det_arg: Path | None = args.det
    rec_arg: Path | None = args.rec
    if det_arg is None and rec_arg is None:
        return base_dir, None
    cand_det = det_arg if det_arg is not None else base_dir / ocr.DET_MEDIUM_NAME
    cand_rec = rec_arg if rec_arg is not None else base_dir / ocr.REC_MEDIUM_NAME
    for p in (cand_det, cand_rec):
        if not p.is_file():
            msg = f"candidate OCR model missing: {p}"
            raise FileNotFoundError(msg)
    return base_dir, (cand_det, cand_rec)


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """Parse CLI arguments for the OCR benchmark harness."""
    parser = argparse.ArgumentParser(description="Stratified read-only OCR benchmark over live decided/ units.")
    parser.add_argument("--config", type=Path, help="config.yaml path (default: live config.yaml)")
    parser.add_argument("--device", choices=sorted(ocr.PROVIDERS), help="OCR device (default: junk.ocr_device)")
    parser.add_argument("--model-dir", type=Path, help="override baseline OCR model dir (<paths.ml_models>/ocr)")
    parser.add_argument("--det", type=Path, help="candidate det ONNX path")
    parser.add_argument("--rec", type=Path, help="candidate rec ONNX path")
    parser.add_argument("--limit", type=int, default=40, help="max units per non-bad-text bucket (default: 40)")
    parser.add_argument("--limit-bad-text", type=int, default=100, help="max bad-text units (default: 100)")
    parser.add_argument("--out", type=Path, help="optional JSON output path")
    return parser.parse_args(argv)


def _check_positive(name: str, value: int) -> None:
    if value < 1:
        msg = f"{name} must be >= 1, got {value}"
        raise ValueError(msg)


def _make_fns(
    device: str,
    base_dir: Path,
    candidate: tuple[Path, Path] | None,
) -> tuple[Callable[[Image.Image], str], Callable[[Image.Image], str] | None]:
    def baseline_fn(im: Image.Image) -> str:
        return ocr.text(im, device, base_dir)

    if candidate is None:
        return baseline_fn, None
    cand_reader = ocr.make_reader(device, det_model=candidate[0], rec_model=candidate[1])

    def candidate_fn(im: Image.Image) -> str:
        return ocr.text_with_reader(im, device, lambda chunks: _read_all(cand_reader, chunks))

    return baseline_fn, candidate_fn


class BenchmarkOptions(NamedTuple):
    """Execution options and OCR callbacks for `run_benchmark`."""

    limits: Mapping[str, int]
    skipped_missing: int
    baseline_fn: Callable[[Image.Image], str]
    candidate_fn: Callable[[Image.Image], str] | None


def run_benchmark(
    cfg: config.Config,
    loaded: Sequence[LoadedItem],
    bad_ids: set[int],
    opts: BenchmarkOptions,
) -> tuple[list[Record], str]:
    """Stratify `loaded`, run OCR functions, and return `(records, formatted_report)`."""
    buckets = stratify(loaded, bad_ids, limit=opts.limits["limit"], limit_bad_text=opts.limits["limit_bad_text"])
    entries = [(b, item) for b in BUCKETS for item in buckets[b]]
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        samples = list(pool.map(_load_image, entries))
    words = ocr.word_lists(cfg["junk"])
    records = _run_samples(samples, opts.baseline_fn, opts.candidate_fn)
    report = format_report(
        records, words, skipped_missing=opts.skipped_missing, has_candidate=opts.candidate_fn is not None
    )
    return records, report


def main(argv: Sequence[str] | None = None) -> int:
    """Run CLI and return exit code (0 ok, 2 usage/path error)."""
    args = parse_args(argv)
    try:
        _check_positive("--limit", args.limit)
        _check_positive("--limit-bad-text", args.limit_bad_text)
        cfg_arg: Path | None = args.config
        cfg = settings.load(config.load_machine(cfg_arg))
        base_dir, candidate = resolve_model_paths(args, cfg)
    except (FileNotFoundError, ValueError) as e:
        sys.stderr.write(f"{e}\n")
        return 2
    device = str(args.device if args.device is not None else cfg["junk"]["ocr_device"])
    rows, bad_ids = _fetch_rows(cfg, limit=args.limit, limit_bad_text=args.limit_bad_text)
    decided_dir = Path(config.abs_path(cfg["paths"]["candidates"])) / "decided"
    loaded, skipped_missing = load_infos(decided_dir, rows)
    baseline_fn, candidate_fn = _make_fns(device, base_dir, candidate)
    opts = BenchmarkOptions(
        limits={"limit": args.limit, "limit_bad_text": args.limit_bad_text},
        skipped_missing=skipped_missing,
        baseline_fn=baseline_fn,
        candidate_fn=candidate_fn,
    )
    records, report = run_benchmark(cfg, loaded, bad_ids, opts)
    sys.stdout.write(report)
    out_path: Path | None = args.out
    if out_path is not None:
        out_path.write_text(json.dumps(records, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
