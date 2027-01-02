"""The Vship binding (convert.vship; SPEC "Conversion").

Synthetic manga and webtoon pages scored on the real GPU (marked gpu: run with --vship PATH), and the fail-fast paths.
"""

import ctypes
import dataclasses
import io
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFilter

from manga_pipeline.convert import vship

from tests.fakes import convert as fake_convert
from tests.timing import budget


def manga_page(size, seed):
    """Draw a gray page: white paper, black panel borders and strokes, scan noise."""
    rng = np.random.default_rng(seed)
    im = Image.new("L", size, 255)
    d = ImageDraw.Draw(im)
    w, h = size
    for _ in range(40):
        x, y = rng.integers(0, w), rng.integers(0, h)
        d.line((x, y, x + rng.integers(-80, 80), y + rng.integers(-80, 80)), fill=0, width=int(rng.integers(1, 5)))
    d.rectangle((10, 10, w - 10, h - 10), outline=0, width=4)
    a = np.asarray(im, np.int16) + rng.integers(-4, 5, (h, w))
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8), "L").convert("RGB")


def webtoon_page(size, seed):
    """Draw a colour panel: gradient sky and filled shapes."""
    rng = np.random.default_rng(seed)
    w, h = size
    grad = np.linspace(0, 255, h, dtype=np.uint8)[:, None]
    a = np.dstack([np.repeat(grad, w, 1), np.full((h, w), 120, np.uint8), np.repeat(255 - grad, w, 1)])
    im = Image.fromarray(a, "RGB")
    d = ImageDraw.Draw(im)
    for _ in range(12):
        x, y = rng.integers(0, w), rng.integers(0, h)
        d.ellipse((x, y, x + 60, y + 60), fill=tuple(int(c) for c in rng.integers(0, 255, 3)))
    return im


def rgb(im):
    return np.asarray(im.convert("RGB"))


def jpeg_copy(im, quality):
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=quality)
    with Image.open(buf) as j:
        return rgb(j)


def blurred(im, radius):
    return rgb(im.filter(ImageFilter.GaussianBlur(radius)))


@pytest.fixture
def scorer(vship_path):
    return vship.Scorer(vship_path, gpu=0, threads=2)


@pytest.mark.gpu
@budget(load="subprocess")
@pytest.mark.parametrize("page", [manga_page((600, 860), 1), webtoon_page((480, 1400), 2)], ids=["manga", "webtoon"])
def test_identical_page_scores_near_100_and_degraded_pages_lower(scorer, page):
    ref = rgb(page)
    same, weak, strong = (
        scorer.score(ref, ref),
        scorer.score(ref, jpeg_copy(page, 90)),
        scorer.score(ref, jpeg_copy(page, 30)),
    )
    assert same > 99, f"identical pages must score ~99.5, got {same}"
    assert same > weak > strong, (same, weak, strong)


@pytest.mark.gpu
@budget(load="subprocess")
def test_same_pair_scores_identically_five_times(scorer):
    page = manga_page((600, 860), 3)
    ref, dist = rgb(page), blurred(page, 1.2)
    assert len({scorer.score(ref, dist) for _ in range(5)}) == 1, "a page's score does not depend on when it is scored"


@pytest.mark.gpu
@budget(load="subprocess")
def test_a_new_size_on_the_same_thread_gets_its_own_handle(scorer):
    pages = [webtoon_page(s, 4) for s in ((300, 500), (320, 500), (300, 500))]
    pairs = [(rgb(p), blurred(p, 1)) for p in pages]
    here = [scorer.score(*pr) for pr in pairs]
    with ThreadPoolExecutor(1) as t:
        fresh = [t.submit(scorer.score, *pr).result() for pr in pairs[:2]]
    assert here[:2] == fresh, "each size scores as on a fresh thread"
    assert here[0] == here[2], "each size scores as on a fresh thread"


@pytest.mark.gpu
@budget(load="subprocess")
def test_score_files_reads_gray_pngs_as_rgb(scorer, tmp_path):
    page = manga_page((400, 580), 5).convert("L")
    worse = page.filter(ImageFilter.GaussianBlur(1))
    page.save(tmp_path / "ref.png")
    worse.save(tmp_path / "dec.png")
    assert scorer.score_files(tmp_path / "ref.png", tmp_path / "dec.png") == scorer.score(rgb(page), rgb(worse))


@pytest.mark.gpu
@budget(load="subprocess")
def test_alpha_is_composited_before_scoring(scorer, tmp_path):
    a = np.dstack([rgb(webtoon_page((300, 400), 6)), np.full((400, 300), 255, np.uint8)])
    a[:100, :, 3] = 0
    b = a.copy()
    b[:100, :, :3] = 0  # differs only under fully transparent pixels
    Image.fromarray(a, "RGBA").save(tmp_path / "ref.png")
    Image.fromarray(b, "RGBA").save(tmp_path / "dec.png")
    assert scorer.score_files(tmp_path / "ref.png", tmp_path / "dec.png") > 99


@pytest.mark.gpu
@budget(load="subprocess")
def test_a_missing_gpu_fails_the_check_with_vships_message(vship_path):
    with pytest.raises(vship.VshipError, match="GPU 99 unusable for Vship: Vship error"):
        vship.check_gpu(vship.load(vship_path), 99)


@budget(load="fs")
def test_a_file_that_is_not_the_library_fails_to_load(tmp_path):
    bad = tmp_path / "libvship_NVIDIA.dll"
    bad.write_bytes(b"not a library")
    with pytest.raises(vship.VshipError, match="cannot load the Vship library"):
        vship.load(bad)


@budget(load="pure")
def test_arrays_of_different_sizes_are_refused():
    s = object.__new__(fake_convert.REAL_SCORER)  # the autouse fake stands in for vship.Scorer here
    with pytest.raises(ValueError, match="2 HxWx3 uint8 arrays of 1 size"):
        s.score(np.zeros((10, 10, 3), np.uint8), np.zeros((10, 11, 3), np.uint8))


@budget(load="pure")
def test_a_handle_vship_fails_to_free_raises_with_vships_message():
    """A non-zero code from Vship_FreeHandler raises instead of leaking GPU memory.

    Stubbed: a real double free crashes the process. A score at a new size frees the thread's handle of the old size.
    """
    lib_class: type[ctypes.CDLL] = type(
        "Lib",
        (ctypes.CDLL,),
        {
            "Vship_GPUFullCheck": staticmethod(lambda _gpu: 0),
            "Vship_InitHandler": staticmethod(lambda _ptr, _init: 0),
            "Vship_ComputeHandler": staticmethod(lambda *_args: 0),
            "Vship_FreeHandler": staticmethod(lambda _ptr: 5),
            "Vship_GetDetailedLastError": staticmethod(lambda _buf, _n: 0),
        },
    )
    lib = object.__new__(lib_class)  # a CDLL of the stubbed entry points: no library is loaded
    scorer = fake_convert.REAL_SCORER("stub", gpu=0, threads=2, loader=lambda _path: lib)
    scorer.score(np.zeros((500, 300, 3), np.uint8), np.zeros((500, 300, 3), np.uint8))
    with pytest.raises(vship.VshipError, match=r"free handle 300x500: Vship error 5"):
        scorer.score(np.zeros((10, 10, 3), np.uint8), np.zeros((10, 10, 3), np.uint8))


@budget(load="fs")
def test_score_files_decodes_avif_directly_with_pillow(tmp_path):
    """score_files reads a reference PNG and an encoded AVIF directly via Pillow without avifdec."""
    seen: list[tuple[np.ndarray, np.ndarray]] = []
    scorer = object.__new__(fake_convert.REAL_SCORER)

    def record(ref, dist):
        seen.append((ref.copy(), dist.copy()))
        return 92.5

    scorer.score = record
    page = manga_page((120, 160), 3)
    ref, avif = tmp_path / "ref.png", tmp_path / "out.avif"
    page.save(ref, "PNG")
    page.save(avif, "AVIF", quality=80, speed=10)
    assert scorer.score_files(ref, avif) == 92.5
    assert len(seen) == 1
    got_ref, got_dist = seen[0]
    assert (got_ref.shape, got_dist.shape) == ((160, 120, 3), (160, 120, 3))
    assert np.array_equal(got_ref, np.asarray(page.convert("RGB")))
    assert np.array_equal(got_dist, np.asarray(Image.open(avif).convert("RGB")))
    assert not np.array_equal(got_ref, got_dist), "lossy AVIF pixels differ from lossless reference PNG"


@dataclasses.dataclass
class _StubState:
    gpu: int | None = None
    init_code: int = 0
    freed: int = 0
    err_detail: bytes = b"bad\xff detail"


def _stub_vship_lib(state: _StubState) -> ctypes.CDLL:
    """Build a stub ctypes.CDLL subclass recording Vship C-API calls into `state`."""

    def gpu_check(gpu):
        state.gpu = gpu
        return 0 if gpu == 0 else 7

    def init_handler(ptr_ref, init_ref):
        assert ptr_ref is not None
        assert init_ref is not None
        ctypes.cast(ptr_ref, ctypes.POINTER(ctypes.c_void_p))[0] = 1234
        return state.init_code

    def compute_handler(*args):
        ptr, out_ref, pa, pb, sa, sb = args
        assert ptr is not None
        assert out_ref is not None
        assert pa is not None
        assert pb is not None
        assert list(sa) == [10, 10, 10]
        assert list(sb) == [10, 10, 10]
        assert all(p != 0 for p in pa)
        assert all(p != 0 for p in pb)
        out_addr = ctypes.cast(out_ref, ctypes.c_void_p).value
        assert out_addr is not None
        ctypes.memmove(out_addr + 8, ctypes.byref(ctypes.c_double(88.5)), ctypes.sizeof(ctypes.c_double))
        return 0

    def free_handler(ptr):
        assert ptr is not None
        state.freed += 1
        return 0

    def get_err(buf, size):
        assert buf is not None
        assert size == 1024
        if state.err_detail:
            ctypes.memmove(buf, state.err_detail, len(state.err_detail))
        return 0

    lib_class: type[ctypes.CDLL] = type(
        "StubVshipLib",
        (ctypes.CDLL,),
        {
            "Vship_GPUFullCheck": staticmethod(gpu_check),
            "Vship_InitHandler": staticmethod(init_handler),
            "Vship_ComputeHandler": staticmethod(compute_handler),
            "Vship_FreeHandler": staticmethod(free_handler),
            "Vship_GetDetailedLastError": staticmethod(get_err),
        },
    )
    return object.__new__(lib_class)


@budget(load="pure")
def test_vship_scorer_stubbed_c_api_validation_errors_and_thread_pool():
    """Checks Scorer C-API arguments, error formatting, array validation, and thread pool naming."""
    state = _StubState()
    lib = _stub_vship_lib(state)

    with pytest.raises(vship.VshipError, match="GPU 2 unusable for Vship: Vship error 7: bad\ufffd detail"):
        vship.check_gpu(lib, 2)
    state.err_detail = b""
    with pytest.raises(vship.VshipError, match=r"GPU 2 unusable for Vship: Vship error 7: \(no detail\)"):
        vship.check_gpu(lib, 2)

    loaded_paths: list[object] = []

    def loader(p):
        loaded_paths.append(p)
        return lib

    scorer = fake_convert.REAL_SCORER("stub.so", gpu=0, threads=2, loader=loader)
    assert loaded_paths == ["stub.so"]
    assert state.gpu == 0
    assert scorer.threads.submit(lambda: threading.current_thread().name).result().startswith("vship")

    a = np.zeros((8, 10, 3), np.uint8)
    assert scorer.score(a, a) == 88.5
    b = np.zeros((10, 10, 3), np.uint8)
    assert scorer.score(b, b) == 88.5
    assert state.freed == 1

    for ref, dist in [
        (np.zeros((10, 10), np.uint8), np.zeros((10, 10), np.uint8)),
        (np.zeros((10, 10, 4), np.uint8), np.zeros((10, 10, 4), np.uint8)),
        (np.zeros((10, 10, 3), np.uint16), np.zeros((10, 10, 3), np.uint8)),
        (np.zeros((10, 10, 3), np.uint8), np.zeros((10, 10, 3), np.uint16)),
    ]:
        with pytest.raises(ValueError, match="2 HxWx3 uint8 arrays of 1 size"):
            scorer.score(ref, dist)

    state.init_code = 9
    with pytest.raises(vship.VshipError, match=r"handle 12x12: Vship error 9: \(no detail\)"):
        scorer.score(np.zeros((12, 12, 3), np.uint8), np.zeros((12, 12, 3), np.uint8))


@budget(load="fs")
def test_score_files_alpha_modes_gray_and_size_mismatch(tmp_path):
    """Checks score_files alpha detection (RGBA, LA, palette transparency), gray->RGB, and size mismatch."""
    seen: list[tuple[np.ndarray, np.ndarray]] = []
    scorer = object.__new__(fake_convert.REAL_SCORER)

    def record(ref, dist):
        seen.append((ref.copy(), dist.copy()))
        return 90.0 - len(seen)

    scorer.score = record

    rgb_path = tmp_path / "rgb.png"
    Image.new("RGB", (16, 16), (10, 20, 30)).save(rgb_path)
    big_path = tmp_path / "big.png"
    Image.new("RGB", (20, 16), (10, 20, 30)).save(big_path)
    with pytest.raises(ValueError, match="vship:"):
        scorer.score_files(rgb_path, big_path)

    # Gray L + RGB -> 1 call, both converted to 3-channel RGB
    gray_path = tmp_path / "gray.png"
    Image.new("L", (16, 16), 128).save(gray_path)
    seen.clear()
    scorer.score_files(gray_path, rgb_path)
    assert len(seen) == 1
    assert seen[0][0].shape == (16, 16, 3)
    assert seen[0][1].shape == (16, 16, 3)

    # One side RGBA, LA, or P-with-transparency -> 2 calls (dark & light backdrops), returns min
    rgba_path = tmp_path / "rgba.png"
    Image.new("RGBA", (16, 16), (10, 20, 30, 128)).save(rgba_path)
    la_path = tmp_path / "la.png"
    Image.new("LA", (16, 16), (100, 128)).save(la_path)
    pal_path = tmp_path / "pal.png"
    pal = Image.new("P", (16, 16), 0)
    pal.save(pal_path, transparency=0)

    for alpha_path in (rgba_path, la_path, pal_path):
        seen.clear()
        got = scorer.score_files(rgb_path, alpha_path)
        assert len(seen) == 2
        assert got == 88.0


@budget(load="pure")
def test_compute_error_drops_and_frees_cached_handle_preserving_error_detail():
    """A compute error reads Vship_GetDetailedLastError before freeing, drops the handle, and ignores free errors."""
    events: list[str] = []
    err_buf = [b"compute boom"]
    compute_code = [4]

    def gpu_check(_gpu):
        return 0

    def init_handler(ptr_ref, _init_ref):
        events.append("init")
        ctypes.cast(ptr_ref, ctypes.POINTER(ctypes.c_void_p))[0] = 1234
        return 0

    def compute_handler(*args):
        out_ref = args[1]
        if compute_code[0]:
            events.append("compute-fail")
            return compute_code[0]
        events.append("compute-ok")
        out_addr = ctypes.cast(out_ref, ctypes.c_void_p).value
        assert out_addr is not None
        ctypes.memmove(out_addr + 8, ctypes.byref(ctypes.c_double(91.0)), ctypes.sizeof(ctypes.c_double))
        return 0

    def free_handler(_ptr):
        events.append("free")
        err_buf[0] = b"free clobbered detail"
        return 99

    def get_err(buf, _size):
        ctypes.memmove(buf, err_buf[0], len(err_buf[0]))
        return 0

    lib_class: type[ctypes.CDLL] = type(
        "ErrVshipLib",
        (ctypes.CDLL,),
        {
            "Vship_GPUFullCheck": staticmethod(gpu_check),
            "Vship_InitHandler": staticmethod(init_handler),
            "Vship_ComputeHandler": staticmethod(compute_handler),
            "Vship_FreeHandler": staticmethod(free_handler),
            "Vship_GetDetailedLastError": staticmethod(get_err),
        },
    )
    lib = object.__new__(lib_class)
    scorer = fake_convert.REAL_SCORER("stub.so", gpu=0, threads=2, loader=lambda _p: lib)
    a = np.zeros((8, 10, 3), np.uint8)
    with pytest.raises(vship.VshipError, match=r"score 10x8: Vship error 4: compute boom"):
        scorer.score(a, a)
    assert events == ["init", "compute-fail", "free"]

    compute_code[0] = 0
    assert scorer.score(a, a) == 91.0
    assert events == ["init", "compute-fail", "free", "init", "compute-ok"]


@budget(load="pure")
def test_vship_scorer_forwards_gpu_and_threads_and_validates_bounds():
    """Check that gpu reaches GPUFullCheck and InitHandler, threads sizes the pool, and invalid values fail."""
    seen: dict[str, list[int]] = {"check": [], "init": []}

    def gpu_check(gpu):
        seen["check"].append(gpu)
        return 0

    def init_handler(ptr_ref, init_ref):
        assert ptr_ref is not None
        assert init_ref is not None
        seen["init"].append(ctypes.cast(init_ref, ctypes.POINTER(vship.Init)).contents.gpu_id)
        ctypes.cast(ptr_ref, ctypes.POINTER(ctypes.c_void_p))[0] = 1
        return 0

    def compute_handler(*args):
        out_addr = ctypes.cast(args[1], ctypes.c_void_p).value
        assert out_addr is not None
        ctypes.memmove(out_addr + 8, ctypes.byref(ctypes.c_double(90.0)), ctypes.sizeof(ctypes.c_double))
        return 0

    lib_class: type[ctypes.CDLL] = type(
        "GpuArgLib",
        (ctypes.CDLL,),
        {
            "Vship_GPUFullCheck": staticmethod(gpu_check),
            "Vship_InitHandler": staticmethod(init_handler),
            "Vship_ComputeHandler": staticmethod(compute_handler),
            "Vship_FreeHandler": staticmethod(lambda _ptr: 0),
            "Vship_GetDetailedLastError": staticmethod(lambda _buf, _n: 0),
        },
    )
    lib = object.__new__(lib_class)

    with pytest.raises(ValueError, match=r"convert\.gpu must be 0 or more, got -1"):
        fake_convert.REAL_SCORER("stub.so", gpu=-1, threads=2, loader=lambda _p: lib)
    with pytest.raises(ValueError, match=r"convert\.score_threads must be at least 1, got 0"):
        fake_convert.REAL_SCORER("stub.so", gpu=0, threads=0, loader=lambda _p: lib)

    scorer = fake_convert.REAL_SCORER("stub.so", gpu=1, threads=3, loader=lambda _p: lib)
    a = np.zeros((8, 10, 3), np.uint8)
    assert scorer.score(a, a) == 90.0
    assert seen == {"check": [1], "init": [1]}
    barrier = threading.Barrier(3, timeout=5)
    futs = [scorer.threads.submit(barrier.wait) for _ in range(3)]
    assert sorted(f.result() for f in futs) == [0, 1, 2]
