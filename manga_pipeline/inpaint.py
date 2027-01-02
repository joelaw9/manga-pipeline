"""Local LaMa ONNX inpainting engine (SPEC "Conversion", Blanks; "Junk decisions").

Loads `inpainting_lama_2025jan.onnx` from `<paths.ml_models>/inpaint/` lazily once per process on
`CPUExecutionProvider` (DirectML fails on LaMa's FFC spectral `MatMul_5` node with `80070057`).
"""

import os
import threading
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np
import onnxruntime as ort
from numpy.typing import NDArray

from manga_pipeline import config, images

MODEL_SUBDIR = "inpaint"
MODEL_NAME = "inpainting_lama_2025jan.onnx"
_INTER_THREADS = 1
_MASK_HALF = 0.5
_MIN_CHANNELS = 3
_ORT_LOG_ERROR = 3


class InpaintSession(Protocol):
    """Minimal ONNX session surface needed by `inpaint_patch`."""

    def run(
        self,
        _output_names: Sequence[str] | None,
        _input_feed: Mapping[str, NDArray[np.float32]],
        /,
    ) -> Sequence[object]:
        """Run inference for the input feed and return output tensors."""
        ...


_cache_lock = threading.Lock()  # guards the loading only: 1 session runs several inferences at once
_sessions: dict[tuple[Path, int], ort.InferenceSession] = {}


def model_path(cfg: config.MachineConfig) -> Path:
    """Return the configured path to the LaMa ONNX model (`<paths.ml_models>/inpaint/inpainting_lama_2025jan.onnx`)."""
    return config.abs_path(cfg["paths"]["ml_models"]) / MODEL_SUBDIR / MODEL_NAME


def check_model(cfg: config.Config) -> str | None:
    """Validate that the LaMa ONNX file exists and is readable and `CPUExecutionProvider` is available.

    Never opens the ONNX session so preflight stays fast and zero-memory.
    """
    path = model_path(cfg)
    if not path.is_file():
        return f"inpaint model missing: {path} (run python -m scripts.fetch_inpaint_model)"
    try:
        with path.open("rb") as f:
            f.read(1)
    except OSError as e:
        return f"inpaint model unreadable ({path}): {e}"
    providers = ort.get_available_providers()
    if "CPUExecutionProvider" not in providers:
        return f"onnxruntime lacks CPUExecutionProvider (available: {providers})"
    return None


def _check_threads(threads: int) -> None:
    if threads < 1:
        msg = f"convert.inpaint_threads must be at least 1, got {threads}"
        raise ValueError(msg)


def _load_session(path: Path, threads: int) -> ort.InferenceSession:
    _check_threads(threads)
    # Lexical normalization avoids an SMB GetFinalPathNameByHandleW round-trip per call.
    key = (Path(os.path.normpath(path.absolute())), threads)
    with _cache_lock:
        cached = _sessions.get(key)
        if cached is not None:
            return cached
        if not path.is_file():
            msg = f"inpaint model missing: {path} (run python -m scripts.fetch_inpaint_model)"
            raise FileNotFoundError(msg)
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = _INTER_THREADS
        # The arena would keep the memory of the most pages painted at once until the process ends.
        options.enable_cpu_mem_arena = False
        ort.set_default_logger_severity(_ORT_LOG_ERROR)
        session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        _sessions[key] = session
        return session


def inpaint_patch(
    session: InpaintSession,
    patch_rgb: NDArray[np.uint8],
    patch_mask: NDArray[np.bool_],
) -> NDArray[np.uint8]:
    """Run LaMa ONNX on an RGB uint8 patch and boolean mask; return filled RGB uint8 of the same shape."""
    if patch_rgb.ndim != _MIN_CHANNELS or patch_rgb.shape[2] != images.RGB_CHANNELS:
        msg = f"inpaint patch must be HxWx3 RGB, got shape {patch_rgb.shape}"
        raise ValueError(msg)
    if patch_mask.shape != patch_rgb.shape[:2]:
        msg = f"inpaint mask shape {patch_mask.shape} does not match patch shape {patch_rgb.shape[:2]}"
        raise ValueError(msg)
    ph, pw = patch_rgb.shape[:2]
    if not bool(patch_mask.any()):
        return patch_rgb.copy()

    side = max(ph, pw)
    pad_b = side - ph
    pad_r = side - pw
    if pad_b or pad_r:
        sq_rgb = np.asarray(cv2.copyMakeBorder(patch_rgb, 0, pad_b, 0, pad_r, cv2.BORDER_REFLECT_101), dtype=np.uint8)
        # Mirrored as the picture is: the model copies the letters of a mirrored mark it can see.
        sq_mask = np.asarray(
            cv2.copyMakeBorder(patch_mask.astype(np.uint8), 0, pad_b, 0, pad_r, cv2.BORDER_REFLECT_101), dtype=np.uint8
        )
    else:
        sq_rgb = patch_rgb
        sq_mask = patch_mask.astype(np.uint8)

    model_size = images.INPAINT_MODEL_SIZE
    if side > model_size:
        in_rgb = np.asarray(cv2.resize(sq_rgb, (model_size, model_size), interpolation=cv2.INTER_AREA), dtype=np.uint8)
        in_mask_u8 = np.asarray(
            cv2.resize(sq_mask.astype(np.float32), (model_size, model_size), interpolation=cv2.INTER_AREA) > 0,
            dtype=np.uint8,
        )
    elif side < model_size:
        in_rgb = np.asarray(cv2.resize(sq_rgb, (model_size, model_size), interpolation=cv2.INTER_CUBIC), dtype=np.uint8)
        in_mask_u8 = np.asarray(
            cv2.resize(sq_mask, (model_size, model_size), interpolation=cv2.INTER_NEAREST), dtype=np.uint8
        )
    else:
        in_rgb = sq_rgb
        in_mask_u8 = sq_mask

    img_t = (in_rgb.astype(np.float32) / float(images.CHANNEL_MAX)).transpose(2, 0, 1)[None, ...]
    mask_t = (in_mask_u8.astype(np.float32) >= _MASK_HALF).astype(np.float32)[None, None, ...]

    outputs = session.run(None, {"image": img_t, "mask": mask_t})
    raw = np.asarray(outputs[0], dtype=np.float32)
    out_sq: NDArray[np.uint8] = np.asarray(
        np.clip(raw[0].transpose(1, 2, 0), 0.0, float(images.CHANNEL_MAX)).round(), dtype=np.uint8
    )
    if side != model_size:
        resized = cv2.resize(out_sq, (side, side), interpolation=cv2.INTER_CUBIC)
        out_sq = np.asarray(resized, dtype=np.uint8)
    return np.ascontiguousarray(out_sq[:ph, :pw])


def for_model(path: Path, *, threads: int) -> images.Inpainter:
    """Return a lazy `images.Inpainter` backed by `path` (loads and caches the ONNX session on first call)."""
    _check_threads(threads)

    def _run(patch_rgb: NDArray[np.uint8], patch_mask: NDArray[np.bool_]) -> NDArray[np.uint8]:
        return inpaint_patch(_load_session(path, threads), patch_rgb, patch_mask)

    return _run


def for_config(cfg: config.Config) -> images.Inpainter:
    """Return a lazy `images.Inpainter` backed by `model_path(cfg)`."""
    return for_model(model_path(cfg), threads=cfg["convert"]["inpaint_threads"])
