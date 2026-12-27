"""OCR text of a strip unit and its keyword test (SPEC "Junk decisions", candidates).

Copied from the bulk converter's optimizer/ocr.py and junk.text_hits; its process pool is a thread pool here, over 1
chapter's units (every edge block and non-uniform hard-join piece is read). Primary OCR runs RapidOCR `PP-OCRv6`
medium weights loaded from `<paths.ml_models>/ocr/` on onnxruntime (device `junk.ocr_device`), with Korean fallback
and `lines` using bundled `PP-OCRv6_det_small.onnx` plus vendored `models/korean_PP-OCRv5_rec_mobile.onnx`:

- cpu: onnxruntime (CI, any machine);
- dml: onnxruntime-directml (Windows GPU); DirectML crashes when 2 threads run sessions at once: 1 engine only
  (`text` runs its primary read and any Korean fallback sequentially on the same thread; `junk cut`'s `lines` runs
  one read at a time, never beside `texts`);
- cuda: onnxruntime-gpu with its CUDA wheels (Linux NVIDIA); onnxruntime.preload_dlls() finds the wheel libraries.

`text` scales the image to WIDTH and reads it in overlapping tiles (a tall unit is otherwise shrunk until its text is
unreadable). `texts` reads a chapter's units on `junk.ocr_workers` threads at once (SPEC "Junk decisions",
candidates), each read on 1 engine of its own: a device's engines are made as reads need them, up to the most workers
asked for in the process, and kept for the process (loading one costs ~1 s).
"""

import functools
import importlib.resources
import logging
import os
import queue
import re
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from pathlib import Path
from typing import TypedDict, TypeIs

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from manga_pipeline import config

log = logging.getLogger(__name__)

WIDTH = 1000  # px: a unit is scaled to this width before OCR (old junk_ocr.width)
# stored on scan.ocr_version; slug convention: <primary-model>-<ko-rec-model>-v<n>
OCR_VERSION = "ppocr-v6-med-ko-v5-v1"
TILE_PX = 1800  # tile height at WIDTH ...
TILE_OVERLAP = 150  # ... overlapping so a line cut by one tile is whole in the next
MIN_OCR_PX = 15  # scaled height below which no legible text exists (skip without invoking RapidOCR)
MIN_DET_PX = 128  # vertical pad floor bounding RapidOCR's min_side_len=30 preprocess and Det limit_side_len=736
MAX_WEAK_PX = 800  # a weak keyword counts only on a unit at most this tall (strip px; old junk_ocr.max_weak_px)
PROVIDERS = {"cpu": "CPUExecutionProvider", "dml": "DmlExecutionProvider", "cuda": "CUDAExecutionProvider"}
# explicit thread counts of every session: onnxruntime otherwise logs an affinity error per session in an LXC
THREADS = 1
_QUIET: dict[str, str | int] = {
    "Global.log_level": "error",
    "EngineConfig.onnxruntime.intra_op_num_threads": THREADS,
    "EngineConfig.onnxruntime.inter_op_num_threads": THREADS,
}
PARAMS: dict[str, dict[str, str | int | bool]] = {
    "cpu": _QUIET,
    "dml": {**_QUIET, "EngineConfig.onnxruntime.use_dml": True},
    "cuda": {**_QUIET, "EngineConfig.onnxruntime.use_cuda": True},
}
type TextBox = tuple[tuple[int, int, int, int], str]  # a text line: its box (x0, y0, x1, y1; ends exclusive), its text
type Reader = Callable[[NDArray[np.uint8]], list[TextBox]]  # 1 engine: a tile's text lines


type Line = tuple[int, int, str]  # a text line: its top and bottom row (bottom exclusive) and its text
type LineReader = Callable[[NDArray[np.uint8]], list[Line]]  # 1 Korean engine: a tile's lines with their rows
# Repo models dir holding vendored korean_PP-OCRv5_rec_mobile.onnx (and CI-cached medium weights for tests).
MODELS_DIR = Path(__file__).resolve().parents[2] / "models"
OCR_SUBDIR = "ocr"  # production medium ONNX weights live under <paths.ml_models>/ocr/
DET_MEDIUM_NAME = "PP-OCRv6_det_medium.onnx"
REC_MEDIUM_NAME = "PP-OCRv6_rec_medium.onnx"
# the Korean recognizer `lines` and `text`'s Korean fallback read with (RapidOCR's korean_PP-OCRv5_rec_mobile,
# vendored: the wheel lacks it)
KOREAN_MODEL = MODELS_DIR / "korean_PP-OCRv5_rec_mobile.onnx"
LINE_WIDTH = 1500  # px: `lines` scales to this width (Korean credit lines read best there, plan junk-cut-credit-rows)
KOREAN_MIN_HANGUL = 2  # minimum Hangul syllables required to adopt Korean fallback output
KOREAN_SKIP_KANA = 2  # minimum Kana count to treat primary OCR output as Japanese and skip Korean fallback
HANGUL_RE = re.compile(r"[\uac00-\ud7a3]")
_KANA_RE = re.compile(r"[\u3040-\u30ff]")
_ASCII_WORD_RE = re.compile(r"[A-Za-z]{3,}")


@dataclass
class _Engines[R]:
    """A device's engines: those not reading now, how many were made, and how many may be (the most workers asked)."""

    idle: queue.Queue[R] = field(default_factory=queue.Queue[R])
    made: int = 0
    cap: int = 1


_engines: dict[tuple[str, Path], _Engines[Reader]] = {}
_line_engines: dict[str, _Engines[LineReader]] = {}  # Korean engines (`lines` and `text` fallback; cap scales in texts)
_making = threading.Lock()  # guards both pools and makes 1 engine at a time


def models_dir(cfg: config.Config) -> Path:
    """Return the configured primary OCR models folder (`<paths.ml_models>/ocr`)."""
    return config.abs_path(cfg["paths"]["ml_models"]) / OCR_SUBDIR


class OcrError(Exception):
    """A read of `texts` failed: the index of its image (the first failed in input order) and its error."""

    def __init__(self, index: int, cause: BaseException) -> None:
        """Store the index and the error; the message names both."""
        super().__init__(f"OCR of image {index} failed: {type(cause).__name__}: {cause}")
        self.index = index
        self.cause = cause


class WordLists(TypedDict):
    """The keyword test's word lists (config `junk`): keywords, and the weak, paired and suppress terms."""

    keywords: list[str]
    weak: list[str]
    paired: list[str]
    suppress: list[str]


def word_lists(junk: WordLists) -> WordLists:
    """Return the keyword test's word lists from config `junk` (which holds more keys)."""
    return {"keywords": junk["keywords"], "weak": junk["weak"], "paired": junk["paired"], "suppress": junk["suppress"]}


def _model_problem(model_dir: Path) -> str | None:
    """Return why a required OCR model file is missing, or None (SHA256 checked by scripts/fetch_ocr_models.py)."""
    if not KOREAN_MODEL.is_file():
        return f"OCR Korean model missing: {KOREAN_MODEL}"
    det = model_dir / DET_MEDIUM_NAME
    if not det.is_file():
        return f"OCR det model missing: {det} (run python -m scripts.fetch_ocr_models)"
    rec = model_dir / REC_MEDIUM_NAME
    if not rec.is_file():
        return f"OCR rec model missing: {rec} (run python -m scripts.fetch_ocr_models)"
    small = importlib.resources.files("rapidocr") / "models" / "PP-OCRv6_det_small.onnx"
    if not small.is_file():
        return f"OCR small det model missing: {small}"
    return None


def provider_problem(device: str, model_dir: Path) -> str | None:
    """Return why `device` cannot run OCR with `model_dir` here, or None.

    Unknown device, missing OCR model file, no onnxruntime, or a session on the device's provider that falls back to
    another (listing a provider is no proof it loads).
    """
    if device not in PROVIDERS:
        return f"junk.ocr_device {device!r} is not one of {sorted(PROVIDERS)}"
    model_err = _model_problem(model_dir)
    if model_err is not None:
        return model_err
    try:
        import onnxruntime  # noqa: PLC0415  # lazy: only process loads onnxruntime/RapidOCR; every command imports junk.ocr

        if device == "cuda":
            onnxruntime.preload_dlls()
        model = model_dir / DET_MEDIUM_NAME
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = THREADS
        options.inter_op_num_threads = THREADS
        session = onnxruntime.InferenceSession(
            str(model), options, providers=list(dict.fromkeys([PROVIDERS[device], "CPUExecutionProvider"]))
        )
        first = session.get_providers()[0]
    except Exception as e:  # noqa: BLE001  # a missing or broken onnxruntime raises many types; reported as text
        return f"OCR on {device} cannot start: {type(e).__name__}: {e}"
    if first != PROVIDERS[device]:
        return f"OCR on {device}: onnxruntime ran the session on {first}, not {PROVIDERS[device]}"
    return None


def _extract_boxes(result: object) -> list[TextBox]:
    from rapidocr.utils.output import RapidOCROutput  # noqa: PLC0415  # lazy: only process loads onnxruntime/RapidOCR

    if not isinstance(result, RapidOCROutput):  # detection, classification and recognition all run
        msg = f"RapidOCR returned {type(result).__name__}, not its full result"
        raise TypeError(msg)
    if result.boxes is None or result.txts is None:
        return []
    return [
        (
            (
                int(min(x for x, _ in box)),
                int(min(y for _, y in box)),
                int(max(x for x, _ in box)) + 1,
                int(max(y for _, y in box)) + 1,
            ),
            txt,
        )
        for box, txt in zip(result.boxes.tolist(), result.txts, strict=True)
    ]


def make_reader(device: str, *, det_model: Path, rec_model: Path) -> Reader:
    """Return a primary OCR reader loading explicit `PP-OCRv6` medium `det_model` and `rec_model` paths offline."""
    _check_device(device)
    for path in (det_model, rec_model):
        if not path.is_file():
            msg = f"OCR model missing: {path} (run python -m scripts.fetch_ocr_models)"
            raise FileNotFoundError(msg)
    import onnxruntime  # noqa: PLC0415  # lazy: only process loads onnxruntime/RapidOCR; every command imports junk.ocr
    from rapidocr import ModelType, OCRVersion, RapidOCR  # noqa: PLC0415  # lazy: only process loads onnxruntime/RapidOCR

    if device == "cuda":
        onnxruntime.preload_dlls()
    engine = RapidOCR(
        params={
            **PARAMS[device],
            "Det.ocr_version": OCRVersion.PPOCRV6,
            "Det.model_type": ModelType.MEDIUM,
            "Det.model_path": str(det_model),
            "Rec.ocr_version": OCRVersion.PPOCRV6,
            "Rec.model_type": ModelType.MEDIUM,
            "Rec.model_path": str(rec_model),
        }
    )

    def read(array: NDArray[np.uint8]) -> list[TextBox]:
        return _extract_boxes(engine(array))

    return read


def _new_reader(device: str, model_dir: Path) -> Reader:
    """Return a line reader of 1 tile using `model_dir`'s `PP-OCRv6` medium weights."""
    return make_reader(device, det_model=model_dir / DET_MEDIUM_NAME, rec_model=model_dir / REC_MEDIUM_NAME)


def _new_line_reader(device: str) -> LineReader:
    """Return a Korean reader of 1 tile: its lines with their rows (RapidOCR, the vendored Korean recognizer)."""
    if not KOREAN_MODEL.is_file():
        msg = f"OCR Korean model missing: {KOREAN_MODEL}"
        raise FileNotFoundError(msg)
    import onnxruntime  # noqa: PLC0415  # lazy: only process loads onnxruntime/RapidOCR; every command imports junk.ocr
    from rapidocr import LangRec, ModelType, OCRVersion, RapidOCR  # noqa: PLC0415  # lazy: only process loads onnxruntime/RapidOCR

    if device == "cuda":
        onnxruntime.preload_dlls()
    engine = RapidOCR(
        params={
            **PARAMS[device],
            "Rec.lang_type": LangRec.KOREAN,
            "Rec.ocr_version": OCRVersion.PPOCRV5,
            "Rec.model_type": ModelType.MOBILE,
            "Rec.model_path": str(KOREAN_MODEL),
        }
    )

    def read(array: NDArray[np.uint8]) -> list[Line]:
        return [(top, bottom, txt) for (_, top, _, bottom), txt in _extract_boxes(engine(array))]

    return read


def tiles(im: Image.Image) -> list[Image.Image]:
    """Horizontal slices of im, at most TILE_PX tall, overlapping by TILE_OVERLAP."""
    if im.height <= TILE_PX:
        return [im]
    out: list[Image.Image]
    out, y = [], 0
    while True:
        out.append(im.crop((0, y, im.width, min(im.height, y + TILE_PX))))
        if y + TILE_PX >= im.height:
            return out
        y += TILE_PX - TILE_OVERLAP


def scale(im: Image.Image, width: int = WIDTH) -> Image.Image:
    """Return im as RGB, `width` px wide (aspect kept)."""
    im = im.convert("RGB")
    return im.resize((width, max(1, round(im.height * width / im.width))), Image.Resampling.LANCZOS)


def _check_device(device: str) -> None:
    if device not in PARAMS:
        msg = f"ocr device must be one of {sorted(PARAMS)}, got {device!r}"
        raise ValueError(msg)


def _take[K, R](pool: dict[K, _Engines[R]], key: K, make: Callable[[], R]) -> R:
    """Return an idle engine of `key` in `pool`, making one while fewer than its cap exist, else waiting for one."""
    with _making:
        engines = pool.setdefault(key, _Engines[R]())
        try:
            return engines.idle.get_nowait()
        except queue.Empty:
            if engines.made < engines.cap:
                read = make()
                engines.made += 1
                return read
    return engines.idle.get()


def _pad_for_det(im: Image.Image) -> tuple[Image.Image, int]:
    """Pad a thin scaled RGB image vertically to MIN_DET_PX with its border median; returns (image, top_pad)."""
    if im.height >= MIN_DET_PX:
        return im, 0
    arr = np.asarray(im)
    med = np.median(np.concatenate([arr[0], arr[-1]], axis=0), axis=0)
    fill = (int(med[0]), int(med[1]), int(med[2]))
    top_pad = (MIN_DET_PX - im.height) // 2
    canvas = Image.new("RGB", (im.width, MIN_DET_PX), fill)
    canvas.paste(im, (0, top_pad))
    return canvas, top_pad


def _needs_korean_fallback(text_: str) -> bool:
    """Return whether primary OCR text has fewer than KOREAN_SKIP_KANA Kana and no 3 consecutive ASCII letters."""
    return len(_KANA_RE.findall(text_)) < KOREAN_SKIP_KANA and not _ASCII_WORD_RE.search(text_)


def _read_korean(chunks: Sequence[NDArray[np.uint8]], device: str) -> str:
    """Read already-tiled RGB arrays with the Korean recognizer on `device`, newline-joined and NUL-stripped."""
    read = _take(_line_engines, device, lambda: _new_line_reader(device))
    try:
        ko_lines = [txt for chunk in chunks for _, _, txt in read(chunk)]
    finally:
        _line_engines[device].idle.put(read)
    return "\n".join(ko_lines).replace("\x00", "")


def text_with_reader(
    im: Image.Image,
    device: str,
    read_primary: Callable[[Sequence[NDArray[np.uint8]]], list[str]],
) -> str:
    """Run scale, sliver skip, pad, tile, `read_primary`, and conditional Korean fallback.

    Callers supply `read_primary(chunks)` (borrowing and releasing any pooled engine before returning, so Korean
    fallback never holds a primary engine).
    """
    _check_device(device)
    raw = im
    scaled = scale(raw)
    if scaled.height < MIN_OCR_PX:
        return ""
    padded, _ = _pad_for_det(scaled)
    chunks = [np.asarray(t) for t in tiles(padded)]
    t0 = time.perf_counter()
    primary_lines = read_primary(chunks)
    out = "\n".join(primary_lines).replace("\x00", "")
    used_ko = False
    if _needs_korean_fallback(out):
        if scaled.height < MIN_DET_PX:
            ko_padded, _ = _pad_for_det(scale(raw, LINE_WIDTH))
            ko_chunks = [np.asarray(t) for t in tiles(ko_padded)]
        else:
            ko_chunks = chunks
        korean = _read_korean(ko_chunks, device)
        if len(HANGUL_RE.findall(korean)) >= KOREAN_MIN_HANGUL:
            out = korean
            used_ko = True
    log.debug(
        "ocr %s %dx%d -> %d char(s)%s %.3fs",
        device,
        scaled.width,
        scaled.height,
        len(out),
        " (ko)" if used_ko else "",
        time.perf_counter() - t0,
    )
    return out


def text(im: Image.Image, device: str, model_dir: Path) -> str:
    """Return the lines read in im (scaled to WIDTH) on `device` using `model_dir`, newline-joined; "" when none.

    Each engine it uses is held by no other read meanwhile, and the primary engine is returned before any Korean
    fallback runs. Slivers under MIN_OCR_PX tall after scaling cannot hold legible text and return "" without loading
    or invoking RapidOCR; thin strips under MIN_DET_PX are vertically padded so RapidOCR's min-side preprocess and
    detector upscaling stay bounded. When the primary recognizer's text contains fewer than KOREAN_SKIP_KANA Kana and
    no 3 consecutive ASCII letters, the image is read sequentially with the vendored Korean recognizer (at LINE_WIDTH
    for thin strips under MIN_DET_PX tall at WIDTH; taller strips reuse WIDTH tiles) and adopted iff it returns at
    least KOREAN_MIN_HANGUL Hangul syllables.
    """
    return text_with_reader(
        im, device, lambda chunks: [txt for tile in _read_primary(chunks, device, model_dir) for _, txt in tile]
    )


def _read_primary(chunks: Sequence[NDArray[np.uint8]], device: str, model_dir: Path) -> list[list[TextBox]]:
    """Read tiles with 1 pooled primary engine: each tile's lines, boxes in the tile's pixels."""
    # Lexical normalization avoids an SMB GetFinalPathNameByHandleW round-trip per image.
    key = (device, Path(os.path.normpath(model_dir.absolute())))
    read = _take(_engines, key, lambda: _new_reader(device, model_dir))
    try:
        return [read(chunk) for chunk in chunks]
    finally:
        _engines[key].idle.put(read)


def boxes(im: Image.Image, device: str, model_dir: Path) -> list[TextBox]:
    """Return the text lines the primary recognizer reads in im, each with its box in im's own pixels.

    im is scaled, padded and tiled as `text` does; a line in a tile overlap may come back twice.
    """
    _check_device(device)
    scaled = scale(im)
    if scaled.height < MIN_OCR_PX:
        return []
    padded, top_pad = _pad_for_det(scaled)
    sx, sy = im.width / scaled.width, im.height / scaled.height
    out: list[TextBox] = []
    tiles_ = _read_primary([np.asarray(t) for t in tiles(padded)], device, model_dir)
    for n, tile in enumerate(tiles_):
        shift = n * (TILE_PX - TILE_OVERLAP) - top_pad
        for (x0, y0, x1, y1), txt in tile:
            top = min(im.height, max(0, round((y0 + shift) * sy)))
            bottom = min(im.height, max(top, round((y1 + shift) * sy)))
            left = min(im.width - 1, max(0, round(x0 * sx)))
            right = min(im.width, max(left + 1, round(x1 * sx)))
            if bottom > top:
                out.append(((left, top, right, bottom), txt.replace("\0", "")))
    return out


def primary_lines(im: Image.Image, device: str, model_dir: Path) -> list[Line]:
    """Return text lines read in `im` with the primary pool (reusing `_engines`), falling back to Korean `lines`.

    Scales to `WIDTH`, skips slivers `< MIN_OCR_PX`, pads via `_pad_for_det`, tiles, and projects box rows to `im`'s
    pixels (NUL-stripped). Releases the primary engine before invoking Korean fallback (DirectML safety).
    """
    out: list[Line] = [(top, bottom, txt) for (_, top, _, bottom), txt in boxes(im, device, model_dir)]
    joined = "\n".join(txt for _, _, txt in out)
    if _needs_korean_fallback(joined):
        ko_lines = lines(im, device)
        if len(HANGUL_RE.findall("\n".join(txt for _, _, txt in ko_lines))) >= KOREAN_MIN_HANGUL:
            return ko_lines
    return out


def lines(im: Image.Image, device: str) -> list[Line]:
    """Return the text lines read in im with the Korean recognizer, each with its rows in im's own pixels.

    im is scaled to LINE_WIDTH and read in tiles as `text` reads; a line in a tile overlap may come back twice.
    """
    _check_device(device)
    scaled = scale(im, LINE_WIDTH)
    if scaled.height < MIN_OCR_PX:
        return []
    ratio = im.height / scaled.height
    padded, top_pad = _pad_for_det(scaled)
    read = _take(_line_engines, device, lambda: _new_line_reader(device))
    out: list[Line] = []
    try:
        y = 0
        for t in tiles(padded):
            for top, bottom, txt in read(np.asarray(t)):
                a = min(im.height, max(0, round((y + top - top_pad) * ratio)))
                b = min(im.height, max(a, round((y + bottom - top_pad) * ratio)))
                if b > a:
                    out.append((a, b, txt.replace("\0", "")))
            y += TILE_PX - TILE_OVERLAP
    finally:
        _line_engines[device].idle.put(read)
    return out


def texts(images: Sequence[Image.Image], device: str, workers: int, model_dir: Path) -> list[str]:
    """Return `text` of each image, in input order, read on `workers` threads at once (each with its own engine).

    workers: at least 1, and 1 on dml. Once a read fails (or the wait is interrupted), the reads not started are
    cancelled; OcrError names the first image (in input order) whose read had failed by then.
    """
    _check_device(device)
    if workers < 1 or (device == "dml" and workers > 1):
        msg = f"ocr workers must be at least 1, and 1 on dml; got {workers} on {device}"
        raise ValueError(msg)
    key = (device, Path(os.path.normpath(model_dir.absolute())))
    with _making:
        engines = _engines.setdefault(key, _Engines())
        engines.cap = max(engines.cap, workers)
        ko_engines = _line_engines.setdefault(device, _Engines())
        ko_engines.cap = max(ko_engines.cap, workers)
    with ThreadPoolExecutor(workers) as pool:
        futures = [pool.submit(text, im, device, model_dir) for im in images]
        try:
            wait(futures, return_when=FIRST_EXCEPTION)
        finally:
            for f in futures:
                f.cancel()  # only reads not started: a done or running one stays as it is
        failed = [
            (i, e) for i, f in enumerate(futures) if f.done() and not f.cancelled() and (e := f.exception()) is not None
        ]
        if failed:
            i, cause = failed[0]
            raise OcrError(i, cause) from cause
    return [f.result() for f in futures]


def normalize(s: str) -> str:
    """OCR text as the keyword test reads it: lower case, every whitespace run one space."""
    return " ".join(s.split()).lower()


def _ascii_alnum(ch: str) -> bool:
    return ch.isascii() and ch.isalnum()


def _bad_term(term: str) -> bool:
    """Return whether a keyword/suppress term is empty, star-only, carries an interior *, or is a malformed .tld."""
    t = normalize(term)
    if not t:
        return True
    if t.startswith("."):
        return len(t) == 1 or not all(_ascii_alnum(c) for c in t[1:])
    core = t.removeprefix("*").removesuffix("*")
    return not core or "*" in core


@functools.lru_cache(maxsize=256)
def _pattern(term: str) -> re.Pattern[str]:
    """Compile a normalized OCR term into a flat boundary-aware pattern (SPEC "Junk decisions", candidates)."""
    t = normalize(term)
    if t.startswith("."):
        return re.compile(rf"(?<![a-z0-9-])[a-z0-9-]+{re.escape(t)}(?![a-z0-9])")
    left_open = t.startswith("*")
    right_open = t.endswith("*")
    core = t.removeprefix("*").removesuffix("*")
    prefix = r"(?<![a-z0-9])" if not left_open and _ascii_alnum(core[0]) else ""
    suffix = r"(?![a-z0-9])" if not right_open and _ascii_alnum(core[-1]) else ""
    return re.compile(prefix + re.escape(core) + suffix)


def _is_str(value: object) -> TypeIs[str]:
    return isinstance(value, str)


def word_list_problem(words: WordLists) -> str | None:
    """Return what is wrong with config `junk`'s word lists, or None.

    A weak or a paired term only restricts when a keyword counts, so each must be a keyword; every term across all 4
    lists must be non-empty text, carry no interior or standalone `*`, and any `.tld` term must have an ASCII alnum
    TLD.
    """
    problems: list[str] = []
    keywords = [t for t in words["keywords"] if _is_str(t)]
    for key, terms in (("weak", words["weak"]), ("paired", words["paired"])):
        stray = sorted({t for t in terms if _is_str(t)} - set(keywords))
        if stray:
            problems.append(f"junk.{key} terms not in junk.keywords: {stray}")
    for key, terms in (
        ("keywords", words["keywords"]),
        ("weak", words["weak"]),
        ("paired", words["paired"]),
        ("suppress", words["suppress"]),
    ):
        non_text = [t for t in terms if not _is_str(t)]
        if non_text:
            problems.append(f"junk.{key} must list terms as text, got {non_text!r}")
        bad = [t for t in terms if _is_str(t) and _bad_term(t)]
        if bad:
            problems.append(f"junk.{key} malformed terms: {bad}")
    return "; ".join(problems) or None


def is_suppressed(text_: str, words: WordLists) -> bool:
    """Return whether normalized `text_` matches any `junk.suppress` term."""
    t = normalize(text_)
    return any(_pattern(s).search(t) for s in words["suppress"])


def text_hits(text_: str, height: int, words: WordLists) -> list[str]:
    """Return the keywords found in a unit's OCR text, in list order.

    Each a case-insensitive boundary-aware match on the normalized text (`.tld` domain tokens, `*` prefix/suffix,
    per-edge ASCII alphanumeric boundaries); a weak term counts only on a unit at most MAX_WEAK_PX tall; a paired term
    only beside a hit of a keyword that is not paired; none at all when a suppress term matches.
    words: config `junk` (keywords, weak, paired, suppress).
    """
    problem = word_list_problem(words)
    if problem:
        raise ValueError(problem)
    t = normalize(text_)
    if any(_pattern(s).search(t) for s in words["suppress"]):
        return []
    hits = [k for k in words["keywords"] if _pattern(k).search(t) and (height <= MAX_WEAK_PX or k not in words["weak"])]
    return hits if any(k not in words["paired"] for k in hits) else []
