"""Unit and integration tests for mid-art-sliced `pages`-layout chapter restitching."""

import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
from PIL import Image

from manga_pipeline import archive, calibration_spread, db, edit, library_copy, source_sample, strip
from manga_pipeline.convert import image as convert_image
from manga_pipeline.convert import plan as convert_plan
from manga_pipeline.junk import canvas, cleanup, decision_store, dossier_store, ocr, runner, segment
from manga_pipeline.junk.runner import RunOptions

from tests.builders import add_chapter, add_series, adopted
from tests.timing import budget

if TYPE_CHECKING:
    from manga_pipeline.replies import Json

_EMPTY_WORDS: ocr.WordLists = {"keywords": [], "weak": [], "paired": [], "suppress": []}


def _make_page(seed: int, width: int = 120, height: int = 171) -> np.ndarray:
    """Synthetic textured manga page with white top/bottom margins and smooth interior art."""
    rng = np.random.default_rng(seed)
    img = rng.integers(30, 225, size=(height, width, 3), dtype=np.uint8).astype(np.float32)
    for _ in range(3):
        img = (img + np.roll(img, 1, axis=0) + np.roll(img, -1, axis=0)) / 3.0
    out = np.clip(img, 0, 255).astype(np.uint8)
    out[:6, :] = 250
    out[-6:, :] = 250
    return out


def _stack_and_slice(pages: list[np.ndarray], heights: list[int]) -> list[np.ndarray]:
    stack = np.concatenate(pages, axis=0)
    out: list[np.ndarray] = []
    pos = 0
    for h in heights:
        out.append(stack[pos : pos + h])
        pos += h
    if pos < len(stack):
        out.append(stack[pos:])
    return out


def _save_pages(tmp_path: Path, ims: list[np.ndarray]) -> tuple[list[Path], list[str], list[strip.Size]]:
    paths: list[Path] = []
    file_names: list[str] = []
    sizes: list[strip.Size] = []
    for idx, arr in enumerate(ims):
        name = f"{idx + 1:03d}.png"
        p = tmp_path / name
        Image.fromarray(arr).save(p, compress_level=1)
        paths.append(p)
        file_names.append(name)
        sizes.append((arr.shape[1], arr.shape[0]))
    return paths, file_names, sizes


@budget(load="pure")
def test_plan_restitched_recovers_periodic_page_cuts():
    w, h = 120, 171
    pages = [_make_page(100 + i, width=w, height=h) for i in range(6)]
    stack = np.concatenate(pages, axis=0)
    gray = Image.fromarray(stack).convert("L").resize((strip.RESTITCH["analysis_width"], len(stack)))
    cuts = strip.plan_restitched(np.asarray(gray, np.uint8), w)
    assert cuts is not None
    assert cuts[0] == 0
    assert cuts[-1] == len(stack)
    assert len(cuts) - 1 == 6
    for idx, expected in enumerate(range(0, len(stack) + 1, h)):
        assert abs(cuts[idx] - expected) <= 6


@budget(load="pure")
def test_plan_restitched_guards_empty_lag_range_and_non_periodic(monkeypatch):
    # At width=400, round(2.30*400)=920, lo=460, hi=min(H//2, 680)=460 for H=920 and H=921.
    def fail_period(*_a, **_kw):
        msg = "_restitch_period must not be called when hi <= lo"
        raise AssertionError(msg)

    rng = np.random.default_rng(7)
    with monkeypatch.context() as mp:
        mp.setattr(strip, "_restitch_period", fail_period)
        for h in (920, 921):
            arr = rng.integers(30, 225, size=(h, 400), dtype=np.uint8)
            assert strip.plan_restitched(arr, 400) is None
        assert strip.plan_restitched(rng.integers(30, 225, size=(1200, 400), dtype=np.uint8), 0) is None

    noise = rng.integers(0, 255, size=(4000, 400), dtype=np.uint8)
    assert strip.plan_restitched(noise, 400) is None


@budget(load="pure", seconds=5)
def test_plan_restitched_chunk_boundary_and_dense_short_stack():
    # 16 pages of height 1024 place an exact boundary at row 16384 (RESTITCH_LUMA_CHUNK).
    w, h = 720, 1024
    pages = [_make_page(800 + i, width=strip.RESTITCH["analysis_width"], height=h) for i in range(18)]
    gray_stack = np.asarray(Image.fromarray(np.concatenate(pages, axis=0)).convert("L"), dtype=np.uint8)
    cuts = strip.plan_restitched(gray_stack, w)
    assert cuts is not None
    assert cuts[0] == 0
    assert cuts[-1] == len(gray_stack)
    assert len(cuts) - 1 == 18
    assert any(abs(c - strip.RESTITCH_LUMA_CHUNK) <= 6 for c in cuts)

    # Dense short stacks (h=3500, h=10000) exercise strong-node ceiling-division bucketing cleanly.
    rng = np.random.default_rng(13)
    for stack_h in (3500, 10000):
        arr = rng.integers(0, 255, size=(stack_h, 64), dtype=np.uint8)
        for y in range(0, stack_h, 500):
            arr[y : min(stack_h, y + 6), :] = 250
        res = strip.plan_restitched(arr, 400)
        if res is not None:
            assert res[0] == 0
            assert res[-1] == stack_h


@budget(load="fs")
def test_restitch_cuts_respects_remove_rows_and_remove_page(tmp_path: Path):
    w, h = 120, 171
    pages = [_make_page(650 + i, width=w, height=h) for i in range(8)]
    ims = _stack_and_slice(pages, [130] * 10)
    paths, file_names, sizes = _save_pages(tmp_path, ims)
    base_cuts = strip.restitch_cuts(paths, sizes, [() for _ in ims])
    assert base_cuts is not None
    assert base_cuts[-1] == sum(sh for _, sh in sizes)

    removed: list[tuple[tuple[int, int], ...]] = [() for _ in ims]
    removed[0] = ((0, 20),)
    removed[-1] = ((0, sizes[-1][1]),)
    trimmed_cuts = strip.restitch_cuts(paths, sizes, removed)
    assert trimmed_cuts is not None
    expected_kept_h = sum(sh for _, sh in sizes[:-1]) - 20
    assert trimmed_cuts[-1] == expected_kept_h
    assert len(file_names) == len(ims)


@budget(load="fs", seconds=10)
def test_calibration_spread_and_source_sample_restitched(tmp_path: Path, monkeypatch):
    w, h = 120, 171
    pages = [_make_page(670 + i, width=w, height=h) for i in range(8)]
    ims = _stack_and_slice(pages, [130] * 10)
    paths, file_names, _sizes = _save_pages(tmp_path, ims)
    cbz_paths = [tmp_path / f"restitch-{k}.cbz" for k in range(3)]
    for cbz in cbz_paths:
        archive.write(cbz, [(name, p.read_bytes()) for name, p in zip(file_names, paths, strict=True)])
    layout = convert_plan.SeriesLayout("pages", [1.42])
    with ThreadPoolExecutor(max_workers=1) as pool:
        fake_enc = cast(
            "convert_image.Encoder",
            SimpleNamespace(
                pool=pool,
                on_progress=None,
                avif_pages=lambda tasks: ([{"score": 0.99, "bytes_out": 100} for _ in tasks], []),
            ),
        )
        cal_res = calibration_spread.calibrate_series(cbz_paths, layout, fake_enc, tmp_path / "cal", lambda: True)
    assert cal_res.picked == [p.name for p in cbz_paths]
    assert not cal_res.left_out

    ch_edit: edit.Edit = {
        "version": 1,
        "ops": [
            {
                "op": "divide",
                "pages": 8,
                "cuts": list(range(0, 8 * 100 + 1, 100)),
                "cause": {"kind": "cleanup", "reason": "restitched"},
            }
        ],
    }
    monkeypatch.setattr(source_sample.source_review, "key_text", lambda _ident: "ch1")
    monkeypatch.setattr(source_sample.source_review, "reference", lambda _files: None)
    monkeypatch.setattr(source_sample.source_review, "number", lambda _ident: 1.0)
    monkeypatch.setattr(
        source_sample.redownload, "pick_chapter", lambda *_a: {"id": 1, "name": "Ch 1", "scanlator": ""}
    )
    monkeypatch.setattr(source_sample, "_fetch", lambda *_a: (cbz_paths[0], paths))
    fake_verdict = SimpleNamespace(kind="ok", pages=[{} for _ in range(10)], notes=[])
    monkeypatch.setattr(source_sample.validation, "check", lambda *_a: fake_verdict)
    monkeypatch.setattr(source_sample.validation, "chapter_key", lambda _ident: "ch1")
    monkeypatch.setattr(
        source_sample, "_junk", lambda *_a: SimpleNamespace(problem=None, edit=ch_edit, waiting_keys=[])
    )
    cand = SimpleNamespace(measures=SimpleNamespace(pages_in=8), served=10, copy=None)
    pub = SimpleNamespace(measures=SimpleNamespace(pages_in=10), shaped=False, copy=None)
    monkeypatch.setattr(source_sample.library_copy, "our_copy", lambda *_a: cand)
    monkeypatch.setattr(source_sample.library_copy, "published_copy", lambda *_a: pub)
    monkeypatch.setattr(source_sample.library_copy, "decide", lambda *_a: library_copy.Duplicate("same"))
    monkeypatch.setattr(source_sample, "_copy_text", lambda *_a: "ok")
    sampling = cast(
        "source_sample.Sampling", SimpleNamespace(files=[], listed=[], known=[], layout=layout, ctx=None, source="Src")
    )
    lines = source_sample.judge(sampling, cast("db.Row", {"id": 1, "identity": "[]"}))
    assert any("restitched pages: its 10 images are 8 manga pages" in ln for ln in lines)


@budget(load="fs")
def test_restitch_cuts_skips_zero_height_slivers(tmp_path: Path):
    p0 = tmp_path / "sliver.png"
    p1 = tmp_path / "page.png"
    Image.fromarray(np.full((1, 2000, 3), 255, dtype=np.uint8)).save(p0)
    Image.fromarray(_make_page(1, width=200, height=300)).save(p1)
    # Must not raise Pillow ValueError for resize((400, 0)).
    cuts = strip.restitch_cuts([p0, p1], [(2000, 1), (200, 300)], [(), ()])
    assert cuts is None


@budget(load="pure")
def test_is_restitched_sliver_guard_and_stitched_bypass():
    # 1500+100 sliver-merged chapter (not stitched): sliver share 0.50 >= RESLICE_SLIVERS -> False.
    pages = [_make_page(200 + i, width=100, height=142) for i in range(4)]
    slivered = _stack_and_slice(pages, [128, 14] * 4)
    sliver_sizes = [(im.shape[1], im.shape[0]) for im in slivered]
    assert not strip.is_stitched(sliver_sizes, [1.42])
    assert strip.is_restitched(lambda k: Image.fromarray(slivered[k]), sliver_sizes, [1.42]) is False

    # Stitched tall mid-art chunks (e.g. 5000, 5000, 2376 scaled down): bypasses sliver guard -> True.
    tall_pages = [_make_page(300 + i, width=120, height=171) for i in range(6)]
    chunks = _stack_and_slice(tall_pages, [430, 430, 166])
    chunk_sizes = [(im.shape[1], im.shape[0]) for im in chunks]
    assert strip.is_stitched(chunk_sizes, [1.42])
    assert strip.is_restitched(lambda k: Image.fromarray(chunks[k]), chunk_sizes, [1.42]) is True

    # 1500+1500+500 mid-art slices (sliver share ~0.27, like #116 Ch.2/3/5/8): still detected -> True.
    tri_pages = [_make_page(400 + i, width=120, height=171) for i in range(10)]
    tri_slices = _stack_and_slice(tri_pages, [225, 225, 75, 225, 225, 75, 225, 225, 75, 135])
    tri_sizes = [(im.shape[1], im.shape[0]) for im in tri_slices]
    assert not strip.is_stitched(tri_sizes, [1.42])
    assert strip.is_restitched(lambda k: Image.fromarray(tri_slices[k]), tri_sizes, [1.42]) is True

    # Low-share (0.20) real 1500+100 sliver-merged chapter: sliver junctions skipped -> False.
    mix_pages = [_make_page(450 + i, width=120, height=171) for i in range(8)]
    mix_ims = _stack_and_slice(mix_pages[:2], [155, 16, 155, 16]) + mix_pages[2:]
    mix_sizes = [(im.shape[1], im.shape[0]) for im in mix_ims]
    assert not strip.is_stitched(mix_sizes, [1.42])
    assert strip.is_restitched(lambda k: Image.fromarray(mix_ims[k]), mix_sizes, [1.42]) is False


@budget(load="pure")
def test_is_restitched_rejects_blank_flat_and_margin_border_lines():
    flat = [np.full((180, 120, 3), 255, dtype=np.uint8) for _ in range(8)]
    flat_sizes = [(120, 180)] * 8
    assert strip.is_restitched(lambda k: Image.fromarray(flat[k]), flat_sizes, [1.42]) is False

    # Intact manga with white margins and 2 narrow vertical border lines (ink share < 0.08).
    lined: list[np.ndarray] = []
    for i in range(8):
        arr = np.full((180, 120, 3), 255, dtype=np.uint8)
        arr[:, 5:7] = 20
        arr[:, 113:115] = 20
        arr[20:160, 15:105] = (i * 23) % 200
        lined.append(arr)
    lined_sizes = [(120, 180)] * 8
    assert strip.is_restitched(lambda k: Image.fromarray(lined[k]), lined_sizes, [1.42]) is False


@budget(load="pure")
def test_is_restitched_rejects_non_periodic_midart_webtoon():
    rng = np.random.default_rng(42)
    h_total = 1200
    strip_arr = rng.integers(20, 235, size=(h_total, 100, 3), dtype=np.uint8)
    for _ in range(4):
        strip_arr = ((strip_arr.astype(np.float32) + np.roll(strip_arr, 1, axis=0)) / 2.0).astype(np.uint8)
    slices = [strip_arr[y : y + 120] for y in range(0, h_total, 120)]
    s_sizes = [(im.shape[1], im.shape[0]) for im in slices]
    assert strip.is_restitched(lambda k: Image.fromarray(slices[k]), s_sizes, [1.42]) is False


@budget(load="pure")
def test_edit_divide_cuts_validation():
    cause: edit.DivideCause = {"kind": "cleanup", "reason": "restitched"}
    valid = edit.validate_edit(
        {"version": 1, "ops": [{"op": "divide", "pages": 2, "cuts": [0, 300, 600], "cause": cause}]}
    )
    assert valid["ops"][0]["op"] == "divide"
    assert valid["ops"][0].get("cuts") == [0, 300, 600]

    bad_cases: list[dict[str, object]] = [
        {"op": "divide", "pages": 2, "cause": cause},
        {"op": "divide", "pages": 2, "cuts": [10, 300, 600], "cause": cause},
        {"op": "divide", "pages": 2, "cuts": [0, 300, 300], "cause": cause},
        {"op": "divide", "pages": 3, "cuts": [0, 300, 600], "cause": cause},
        {"op": "divide", "pages": None, "cuts": [0, 300], "cause": {"kind": "cleanup", "reason": "stitched"}},
        {"op": "divide", "pages": 2, "cuts": [0, 300, 600], "cause": {"kind": "cleanup", "reason": "resliced"}},
    ]
    for op in bad_cases:
        with pytest.raises(edit.EditError):
            edit.validate_edit(cast("Json", {"version": 1, "ops": [op]}))


@budget(load="fs")
def test_segment_v5_split_round_trip_and_page_cache_cap(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(strip, "SAMPLE_PAGES", 3)
    pages = [_make_page(500 + i, width=40, height=56) for i in range(5)]
    paths, file_names, sizes = _save_pages(tmp_path, pages)

    opened: list[str] = []
    real_open = strip.open_page

    def counting_open(path: str | Path, mode: str = "RGB") -> Image.Image:
        opened.append(str(path))
        return real_open(path, mode)

    monkeypatch.setattr(strip, "open_page", counting_open)
    cache: dict[str, Image.Image] = {}
    cv = canvas.build_canvas_spec(paths, file_names, sizes, canvas.CanvasSpec("pages", [1.42]), page_cache=cache)
    assert len(cache) <= 3
    seg = segment.segment_canvas(cv, page_cache=cache)
    assert seg.version == segment.SEGMENT_VERSION == 6
    assert not cache
    assert len(opened) == len(pages)

    for sp in (canvas.Split("stitched"), canvas.Split("resliced", 4), canvas.Split("restitched")):
        cv_s = canvas.Canvas(cv.width, cv.height, cv.pages, cv.end_zones, sp, "pages", cv.page_shape)
        seg_s = segment.SegmentResult(seg.version, cv_s, seg.canvas_seams, seg.units, seg.extra_splits)
        doc = segment.serialize_segment(seg_s)
        assert doc["split"] == {"kind": sp.kind, "pages": sp.pages}
        back = segment.deserialize_segment(doc, paths, file_names, sizes, canvas.CanvasSpec("pages", [1.42]))
        assert back.cv.split == sp


@budget(load="fs")
def test_cleanup_restitched_emits_cuts_and_reports_periodicity_loss(tmp_path: Path, monkeypatch):
    w, h = 120, 171
    pages = [_make_page(600 + i, width=w, height=h) for i in range(8)]
    ims = _stack_and_slice(pages, [130] * 10)
    paths, file_names, sizes = _save_pages(tmp_path, ims)
    seg = segment.segment_chapter(paths, file_names, sizes, layout="pages", aspects=[1.42])
    assert seg.cv.split == canvas.Split("restitched")

    for is_rw in (False, True):
        res = cleanup.clean(seg.cv, seg.canvas_seams, [], [], opts=cleanup.CleanupOptions(rework=is_rw))
        assert res.kept_problem is None
        divs = [op for op in res.edit["ops"] if op["op"] == "divide"]
        assert len(divs) == 1
        assert divs[0]["cause"]["reason"] == "restitched"
        cuts = divs[0].get("cuts")
        assert cuts is not None
        assert divs[0]["pages"] == len(cuts) - 1 == 8

    monkeypatch.setattr(strip, "restitch_cuts", lambda *_a, **_kw: None)
    lost = cleanup.clean(seg.cv, seg.canvas_seams, [], [])
    assert lost.kept_problem == "restitched chapter lost page periodicity after junk removal"

    rm_all: list[edit.EditOp] = [
        {"op": "remove_page", "page": i, "cause": {"kind": "unit", "unit": i, "decision": 1, "rule": None}}
        for i in range(len(ims))
    ]
    empty = cleanup.clean(seg.cv, seg.canvas_seams, rm_all, [])
    assert empty.kept_problem is not None
    assert "0 of" in empty.kept_problem


@budget(load="db", seconds=15)
def test_runner_to_dossier_round_trip_preserves_restitched_cuts(tmp_path: Path):
    w, h = 120, 171
    pages = [_make_page(700 + i, width=w, height=h) for i in range(8)]
    ims = _stack_and_slice(pages, [130] * 10)
    paths, file_names, sizes = _save_pages(tmp_path, ims)
    seg = segment.segment_chapter(paths, file_names, sizes, layout="pages", aspects=[1.42])
    assert seg.cv.split == canvas.Split("restitched")

    cfg = adopted(tmp_path)
    conn = db.connect(cfg)
    try:
        sid = add_series(conn, "Restitch Test")
        cid = add_chapter(conn, sid, '["", null, "", "1", ""]', stage="junk")
        res = runner.run_chapter(
            seg,
            decision_store.Decisions.of_index(decision_store.index_of([], []), "s"),
            RunOptions(
                series_key="s",
                chapter_id=cid,
                content_digest="abc",
                decided_at="2026-01-01T00:00:00Z",
                words=_EMPTY_WORDS,
                modal_width=w,
                series_aspects=(1.42,),
                write_nothing=False,
            ),
        )
        assert res.status == "done"
        assert res.dossier is not None
        draft = res.dossier._replace(chapter_id=cid)
        with db.transaction(conn):
            dossier_store.save_dossier(conn, draft)
        loaded = dossier_store.edit_for_chapter(conn, cid)
    finally:
        conn.close()
    assert loaded is not None
    divs = [op for op in loaded["ops"] if op["op"] == "divide"]
    assert len(divs) == 1
    assert divs[0]["cause"]["reason"] == "restitched"
    cuts = divs[0].get("cuts")
    assert cuts is not None
    assert cuts[0] == 0
    assert divs[0]["pages"] == len(cuts) - 1 == 8
    assert math.isfinite(cuts[-1])
