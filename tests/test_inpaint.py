"""Tests for local LaMa ONNX inpainting (`manga_pipeline/inpaint.py` and `images.inpaint_patch_bounds`)."""

import threading
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from manga_pipeline import images, inpaint
from manga_pipeline.convert import image

from tests.builders import site_cfg
from tests.timing import budget

REPO_MODEL = Path(__file__).resolve().parent.parent / "models" / inpaint.MODEL_NAME


@budget(load="pure")
@pytest.mark.parametrize(
    ("size", "box", "want"),
    [
        ((800, 1200), (350, 550, 450, 650), (144, 344, 656, 856)),
        ((800, 1200), (0, 0, 40, 40), (0, 0, 512, 512)),
        ((800, 1200), (760, 1160, 800, 1200), (288, 688, 800, 1200)),
        ((300, 400), (100, 150, 200, 250), (0, 0, 300, 400)),
        ((900, 1200), (200, 300, 500, 400), (40, 40, 660, 660)),
    ],
    ids=["center", "top-left", "bottom-right", "small-page", "wide-box-over-192"],
)
def test_inpaint_patch_bounds_centers_and_clamps(size, box, want):
    """Patch window expands to at least 512 px or box+320 px and clamps inside page bounds."""
    w, h = size
    assert images.inpaint_patch_bounds(w, h, box) == want


@budget(load="fs")
@pytest.mark.real_inpaint
def test_check_model_reports_missing_and_accepts_present_without_loading_session(tmp_path: Path, monkeypatch):
    """check_model checks file readability and provider availability without constructing InferenceSession."""
    cfg = site_cfg(tmp_path)
    cfg["paths"]["ml_models"] = str(tmp_path / "empty-ml-models")
    missing = inpaint.check_model(cfg)
    assert missing is not None
    assert "missing" in missing

    target = inpaint.model_path(cfg)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"placeholder")
    monkeypatch.setattr(inpaint.ort, "InferenceSession", lambda *_a, **_kw: pytest.fail("must not load session"))
    monkeypatch.setattr(inpaint.ort, "get_available_providers", lambda: ["CPUExecutionProvider"])
    assert inpaint.check_model(cfg) is None

    monkeypatch.setattr(inpaint.ort, "get_available_providers", lambda: ["AzureExecutionProvider"])
    no_cpu = inpaint.check_model(cfg)
    assert no_cpu is not None
    assert "CPUExecutionProvider" in no_cpu


@budget(load="fs")
@pytest.mark.real_inpaint
def test_for_model_loads_lazily_and_caches_per_path(tmp_path: Path, monkeypatch):
    """for_model opens no session until first call and reuses the cached session across subsequent calls."""
    model_file = tmp_path / inpaint.MODEL_NAME
    model_file.write_bytes(b"x")
    loads: list[str] = []
    arenas: list[bool] = []

    class _FakeSession:
        def __init__(self, path: str, opts: Any, providers: Any = None) -> None:
            del providers
            loads.append(path)
            arenas.append(opts.enable_cpu_mem_arena)

        def run(self, _names: object, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
            return [feed["image"] * 255.0]

    monkeypatch.setattr(inpaint, "_sessions", {})
    severities: list[int] = []
    monkeypatch.setattr(inpaint.ort, "set_default_logger_severity", severities.append)
    monkeypatch.setattr(inpaint.ort, "InferenceSession", _FakeSession)
    fn = inpaint.for_model(model_file, threads=2)
    assert loads == []

    patch = np.full((120, 200, 3), 80, dtype=np.uint8)
    mask = np.zeros((120, 200), dtype=bool)
    mask[10:30, 20:60] = True
    out1 = fn(patch, mask)
    out2 = fn(patch, mask)
    assert len(loads) == 1
    assert severities == [3]
    assert arenas == [False], "an arena keeps the memory of the largest run until the process ends"
    assert out1.shape == patch.shape
    assert out1.dtype == np.uint8
    assert out2.shape == patch.shape


@budget(load="fs")
@pytest.mark.real_inpaint
def test_pages_painted_at_once_load_1_session_and_run_it_together(tmp_path: Path, monkeypatch):
    """4 pages ask for the session before it is loaded: 1 load, and their 4 inferences run at the same time."""
    model_file = tmp_path / inpaint.MODEL_NAME
    model_file.write_bytes(b"x")
    loads: list[str] = []
    together = threading.Barrier(4, timeout=5)

    class _SlowSession:
        def __init__(self, path: str, _opts: object, providers: Any = None) -> None:
            del providers
            loads.append(path)
            time.sleep(0.05)

        def run(self, _names: object, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
            together.wait()
            return [feed["image"] * 255.0]

    monkeypatch.setattr(inpaint, "_sessions", {})
    monkeypatch.setattr(inpaint.ort, "set_default_logger_severity", lambda _level: None)
    monkeypatch.setattr(inpaint.ort, "InferenceSession", _SlowSession)
    fn = inpaint.for_model(model_file, threads=4)
    patch, mask = np.full((64, 64, 3), 80, dtype=np.uint8), np.ones((64, 64), dtype=bool)
    image.on_pages(lambda _page: fn(patch, mask), range(4), workers=4)
    assert len(loads) == 1


@budget(load="pure")
def test_inpaint_patch_pads_non_square_resizes_and_validates_inputs():
    """inpaint_patch reflect-pads non-square inputs to square, feeds [0,1] image and {0,1} mask, and unpads back."""
    seen: list[tuple[tuple[int, ...], tuple[int, ...], float, float]] = []

    class _FakeSession:
        def run(
            self,
            output_names: Sequence[str] | None,
            input_feed: Mapping[str, NDArray[np.float32]],
        ) -> list[NDArray[np.float32]]:
            del output_names
            img = input_feed["image"]
            msk = input_feed["mask"]
            seen.append((img.shape, msk.shape, float(img.min()), float(msk.max())))
            return [np.full_like(img, 180.0)]

    patch = np.full((600, 700, 3), 64, dtype=np.uint8)
    mask = np.zeros((600, 700), dtype=bool)
    mask[50:52, 50:52] = True
    out = inpaint.inpaint_patch(_FakeSession(), patch, mask)
    assert out.shape == (600, 700, 3)
    assert out.dtype == np.uint8
    assert seen == [((1, 3, 512, 512), (1, 1, 512, 512), pytest.approx(64.0 / 255.0, abs=1e-3), 1.0)]
    assert int(out[0, 0, 0]) == 180

    with pytest.raises(ValueError, match="RGB"):
        inpaint.inpaint_patch(_FakeSession(), np.zeros((10, 10), dtype=np.uint8), mask[:10, :10])
    with pytest.raises(ValueError, match="match patch shape"):
        inpaint.inpaint_patch(_FakeSession(), patch[:10, :10], mask[:20, :20])


@budget(load="pure")
def test_inpaint_patch_downscale_mask_never_leaks_and_upscales_small_patch():
    """Downscaling side>512 preserves every masked border/1px-stroke pixel; side<512 upscales cleanly."""
    captured: list[NDArray[np.float32]] = []

    class _CaptureSession:
        def run(
            self,
            output_names: Sequence[str] | None,
            input_feed: Mapping[str, NDArray[np.float32]],
        ) -> list[NDArray[np.float32]]:
            del output_names
            captured.append(input_feed["mask"].copy())
            return [input_feed["image"] * 255.0]

    # side = 612 > 512: 292x30 box + isolated 1px horizontal stroke.
    patch_lg = np.zeros((512, 612, 3), dtype=np.uint8)
    mask_lg = np.zeros((512, 612), dtype=bool)
    mask_lg[100:130, 160:452] = True
    mask_lg[300, 100:200] = True
    out_lg = inpaint.inpaint_patch(_CaptureSession(), patch_lg, mask_lg)
    assert out_lg.shape == patch_lg.shape
    m_down = captured[0][0, 0]
    # Every source masked pixel maps into at least one True cell under conservative INTER_AREA > 0 downscale.
    scale = 512 / 612
    assert float(m_down[int(100 * scale), int(160 * scale)]) == 1.0
    assert float(m_down[int(129 * scale), int(451 * scale)]) == 1.0
    assert float(m_down[int(300 * scale), int(100 * scale)]) == 1.0
    assert float(m_down[int(300 * scale), int(150 * scale)]) == 1.0
    assert float(m_down[int(300 * scale), int(199 * scale)]) == 1.0
    assert float(m_down[int(300 * scale), int(100 * scale) : int(200 * scale)].min()) == 1.0

    # side = 300 < 512: upscales and returns original shape.
    patch_sm = np.full((240, 300, 3), 90, dtype=np.uint8)
    mask_sm = np.zeros((240, 300), dtype=bool)
    mask_sm[50:70, 80:120] = True
    out_sm = inpaint.inpaint_patch(_CaptureSession(), patch_sm, mask_sm)
    assert out_sm.shape == patch_sm.shape
    assert out_sm.dtype == np.uint8


@budget(load="pure")
@pytest.mark.parametrize(("h", "w"), [(512, 400), (400, 512), (512, 200), (970, 800)])
def test_inpaint_patch_masks_the_mirrored_copies_of_the_mark(h: int, w: int):
    """Every copy of the mark that squaring the patch mirrors in is masked: the model never sees a masked pixel."""
    fed: list[Mapping[str, NDArray[np.float32]]] = []

    class _CaptureSession:
        def run(
            self,
            output_names: Sequence[str] | None,
            input_feed: Mapping[str, NDArray[np.float32]],
        ) -> list[NDArray[np.float32]]:
            del output_names
            fed.append(input_feed)
            return [input_feed["image"] * 255.0]

    mark = np.zeros((h, w), dtype=bool)
    mark[h - 60 : h - 20, w - 60 : w - 20] = True
    patch = np.where(mark[..., None], np.uint8(255), np.uint8(0)).repeat(3, axis=2)
    inpaint.inpaint_patch(_CaptureSession(), patch, mark)
    shown, masked = fed[0]["image"][0, 0] > 0, fed[0]["mask"][0, 0] > 0
    assert shown.sum() > mark.sum() * (512 / max(h, w)) ** 2 * 1.5, "the squared patch holds a mirrored copy"
    assert not (shown & ~masked).any(), "the mask covers the mark and its mirrored copies"
    assert masked.sum() < shown.sum() * 1.2, "the mask covers little else"


@budget(seconds=60.0, load="fs")
@pytest.mark.real_inpaint
@pytest.mark.skipif(not REPO_MODEL.is_file(), reason="LaMa ONNX model not fetched into models/")
def test_real_lama_onnx_smoke_paints_only_mask_and_smooths_mark():
    """Real LaMa ONNX fills a synthetic magenta box over a flat sky while leaving unmasked pixels byte-identical."""
    page = np.full((520, 520, 3), (120, 170, 220), dtype=np.uint8)
    box = (230, 230, 290, 270)
    page[230:270, 230:290] = (255, 0, 255)
    mask = np.ones((40, 60), dtype=bool)
    fn = inpaint.for_model(REPO_MODEL, threads=2)
    out = images.inpaint_blank(page, box, images.mask_text(mask), fn)
    under = np.zeros((520, 520), dtype=bool)
    under[230:270, 230:290] = True
    assert np.array_equal(out[~under], page[~under])
    mean_rgb = out[under].mean(axis=0)
    assert np.abs(mean_rgb - np.array([120, 170, 220])).max() < 25


@budget(load="fs")
@pytest.mark.real_inpaint
def test_session_cache_keys_on_path_and_threads_and_rejects_nonpositive_threads(tmp_path: Path, monkeypatch):
    """_sessions keys on (norm_path, threads), rejects threads < 1, and for_config forwards convert.inpaint_threads."""
    model_file = tmp_path / inpaint.MODEL_SUBDIR / inpaint.MODEL_NAME
    model_file.parent.mkdir(parents=True)
    model_file.write_bytes(b"x")
    seen_threads: list[int] = []

    class _FakeSession:
        def __init__(self, _path: str, opts: Any, providers: Any = None) -> None:
            del providers
            seen_threads.append(opts.intra_op_num_threads)

        def run(self, _names: object, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
            return [feed["image"] * 255.0]

    monkeypatch.setattr(inpaint, "_sessions", {})
    monkeypatch.setattr(inpaint.ort, "set_default_logger_severity", lambda _level: None)
    monkeypatch.setattr(inpaint.ort, "InferenceSession", _FakeSession)

    with pytest.raises(ValueError, match=r"convert\.inpaint_threads must be at least 1, got 0"):
        inpaint.for_model(model_file, threads=0)

    patch, mask = np.full((32, 32, 3), 80, dtype=np.uint8), np.ones((32, 32), dtype=bool)
    inpaint.for_model(model_file, threads=2)(patch, mask)
    inpaint.for_model(model_file, threads=2)(patch, mask)
    inpaint.for_model(model_file, threads=3)(patch, mask)
    assert seen_threads == [2, 3]

    cfg = site_cfg(tmp_path)
    cfg["paths"]["ml_models"] = str(tmp_path)
    cfg["convert"]["inpaint_threads"] = 5
    inpaint.for_config(cfg)(patch, mask)
    assert seen_threads == [2, 3, 5]
