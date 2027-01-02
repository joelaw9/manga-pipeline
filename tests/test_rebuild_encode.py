"""Generic rebuilt-member encoder (SPEC "Retroactive updates"): format guard and per-format re-encoding."""

import io
import struct
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from manga_pipeline import config, errors, images, rebuild_encode
from manga_pipeline.convert import tools, vship
from manga_pipeline.stages import convert

from tests.builders import site_cfg
from tests.fakes import convert as fake_convert
from tests.timing import budget


def _textured(seed: int, width: int, height: int, *, gray: bool = False) -> Image.Image:
    rng = np.random.default_rng(seed)
    if gray:
        vals = rng.integers(30, 225, (height, width), dtype=np.uint8)
        return Image.fromarray(vals, "L")
    arr = rng.integers(30, 225, (height, width, 3), dtype=np.uint8)
    return Image.fromarray(arr, "RGB")


def _encode_bytes(im: Image.Image, fmt: str, **kwargs) -> bytes:
    buf = io.BytesIO()
    im.save(buf, fmt, **kwargs)
    return buf.getvalue()


def _animated_webp_bytes() -> bytes:
    f1 = _textured(1, 32, 32)
    f2 = _textured(2, 32, 32)
    buf = io.BytesIO()
    f1.save(buf, "WEBP", save_all=True, append_images=[f2], duration=100, loop=0)
    return buf.getvalue()


def _vp8x_anim_flag_webp(vp8_bytes: bytes) -> bytes:
    """Wrap a lossy VP8 payload inside a VP8X container with the animation flag bit (0x02) set."""
    # Extract VP8 chunk from a normal lossy WebP (RIFF + size + WEBP + VP8 ...)
    vp8_chunk = vp8_bytes[12:]
    vp8x_payload = bytes([0x02, 0, 0, 0]) + (31).to_bytes(3, "little") + (31).to_bytes(3, "little")
    vp8x_chunk = b"VP8X" + struct.pack("<I", len(vp8x_payload)) + vp8x_payload
    body = b"WEBP" + vp8x_chunk + vp8_chunk
    return b"RIFF" + struct.pack("<I", len(body)) + body


def _work_dirs(cfg, prefix: str) -> list[str]:
    scratch = config.abs_path(cfg["paths"]["scratch"])
    if not scratch.exists():
        return []
    return sorted(p.name for p in scratch.glob(f"{prefix}*"))


@pytest.fixture
def enc_cfg(tmp_path, monkeypatch):
    cfg = site_cfg(tmp_path, built=False)
    fake_convert.install(monkeypatch.setattr)
    return cfg


@budget(load="pure")
def test_format_guard_enforces_page_allowlist_and_rejects_animated_webp():
    """check_format permits allowed page formats and refuses disallowed formats, GIF, and animated WebP."""
    for fmt in (images.AVIF, images.PNG, images.JPEG, images.WEBP_LOSSY, images.WEBP_LOSSLESS):
        rebuild_encode.check_format(0, "001.img", fmt, allowed=rebuild_encode.PAGE_FORMATS, unit_label="page")

    for bad in (images.GIF, images.WEBP_ANIMATED, images.BMP, images.UNKNOWN):
        with pytest.raises(errors.CommandError, match=rf"page 1 \(002\.x\).*{bad}"):
            rebuild_encode.check_format(1, "002.x", bad, allowed=rebuild_encode.PAGE_FORMATS, unit_label="page")

    anim = _animated_webp_bytes()
    assert rebuild_encode.detect_format(anim) == images.WEBP_ANIMATED
    with pytest.raises(errors.CommandError, match=r"page 3 \(anim\.webp\).*WEBP_ANIMATED"):
        rebuild_encode.check_format(
            3,
            "anim.webp",
            rebuild_encode.detect_format(anim),
            allowed=rebuild_encode.PAGE_FORMATS,
            unit_label="page",
        )

    crafted = _vp8x_anim_flag_webp(_encode_bytes(_textured(9, 32, 32), "WEBP", quality=85))
    assert rebuild_encode.detect_format(crafted) == images.WEBP_ANIMATED
    with pytest.raises(errors.CommandError, match=r"page 4 \(flag\.webp\).*WEBP_ANIMATED"):
        rebuild_encode.check_format(
            4,
            "flag.webp",
            rebuild_encode.detect_format(crafted),
            allowed=rebuild_encode.PAGE_FORMATS,
            unit_label="page",
        )


@budget(load="fs", seconds=10)
def test_avif_preserves_444_and_clamps_400_to_420_when_cropped_pixels_are_colour(enc_cfg):
    """AVIF preserves 444 chroma on colour and clamps 400 -> 420 when cropped pixels classify as colour."""
    colour_im = _textured(10, 64, 64)
    raw_444 = _encode_bytes(colour_im, "AVIF", quality=85, speed=10, subsampling="4:4:4")
    raw_400 = _encode_bytes(_textured(11, 64, 64, gray=True), "AVIF", quality=85, speed=10)
    assert images.avif_chroma(raw_444) == "444"
    assert images.avif_chroma(raw_400) == "400"

    members = [
        rebuild_encode.RebuiltMember(0, "001.avif", colour_im, images.AVIF, raw_444),
        rebuild_encode.RebuiltMember(1, "002.avif", colour_im, images.AVIF, raw_400),
    ]
    replaced, meta = rebuild_encode.encode_rebuilt(
        enc_cfg,
        members,
        {"gray": 78, "colour": 72},
        rebuild_encode.EncodeOptions(1, "page", "rework-work-", rebuild_encode.PAGE_FORMATS),
    )
    avif_calls = [args for name, args in fake_convert.CALLS if name == "avifenc"]
    assert len(avif_calls) == 2
    by_out = {Path(args[-1]).name: (args[args.index("--yuv") + 1], args[args.index("-q") + 1]) for args in avif_calls}
    assert by_out == {"unit_000.avif": ("444", "72"), "unit_001.avif": ("420", "72")}, (
        f"expected 444 preserved for unit_000 and 400 clamped to 420 for unit_001 at q72, got {by_out}"
    )
    assert images.detect(replaced["001.avif"]) == images.AVIF
    assert images.detect(replaced["002.avif"]) == images.AVIF
    assert meta[0] == (len(replaced["001.avif"]), 64, 64)
    assert meta[1] == (len(replaced["002.avif"]), 64, 64)
    assert _work_dirs(enc_cfg, "rework-work-") == [], "scratch work dir cleaned"


@budget(load="fs", seconds=10)
def test_avif_score_failure_and_multi_member_filename_match_and_unreadable_av1c(enc_cfg, monkeypatch):
    """AVIF SSIMULACRA2 failure, multi-member partial recs match, and unreadable av1C each fail fast and clean up."""
    im = _textured(12, 64, 64)
    raw = _encode_bytes(im, "AVIF", quality=85, speed=10, subsampling="4:2:0")
    m0 = rebuild_encode.RebuiltMember(0, "001.avif", im, images.AVIF, raw)
    m1 = rebuild_encode.RebuiltMember(3, "004.avif", im, images.AVIF, raw)

    # SSIMULACRA2 fail after q90 retry
    fake_convert.SCORE[0] = lambda _ref, _dec: 62.5
    with pytest.raises(errors.CommandError, match=r"page 0 \(001\.avif\).*62\.5"):
        rebuild_encode.encode_rebuilt(
            enc_cfg,
            [m0],
            {"gray": 75, "colour": 75},
            rebuild_encode.EncodeOptions(2, "page", "rework-work-", rebuild_encode.PAGE_FORMATS),
        )
    assert _work_dirs(enc_cfg, "rework-work-") == []

    # Multi-member partial recs failure matches second member by unique unit_NNN.png filename
    class _SecondFails:
        def avif_pages(self, tasks, *, stop_on_fail=False):
            del stop_on_fail
            rec = {"name": Path(tasks[1]["src"]).name, "score": 58.0, "q": 90, "ok": False}
            return [rec], rec

    @contextmanager
    def fake_enc(_cfg, *, on_progress=None):
        del on_progress
        yield _SecondFails()

    monkeypatch.setattr(convert, "encoder", fake_enc)
    with pytest.raises(errors.CommandError, match=r"page 3 \(004\.avif\).*58\.0"):
        rebuild_encode.encode_rebuilt(
            enc_cfg,
            [m0, m1],
            {"gray": 75, "colour": 75},
            rebuild_encode.EncodeOptions(3, "page", "rework-work-", rebuild_encode.PAGE_FORMATS),
        )
    assert _work_dirs(enc_cfg, "rework-work-") == []

    # Unreadable av1C box
    bad_av1c = rebuild_encode.RebuiltMember(1, "002.avif", im, images.AVIF, b"not-an-avif")
    with pytest.raises(errors.CommandError, match=r"page 1 \(002\.avif\).*av1C"):
        rebuild_encode.encode_rebuilt(
            enc_cfg,
            [bad_av1c],
            {"gray": 75, "colour": 75},
            rebuild_encode.EncodeOptions(4, "page", "rework-work-", rebuild_encode.PAGE_FORMATS),
        )
    assert _work_dirs(enc_cfg, "rework-work-") == []


@budget(load="fs", seconds=10)
def test_png_lossless_preserves_gray_mark_colour(enc_cfg):
    """PNG member re-encodes via oxipng and keeps colour on a gray-mark page."""
    im = Image.new("RGB", (800, 1000), (220, 220, 220))
    for y in range(420, 444):
        for x in range(100, 148):
            im.putpixel((x, y), (220, 30, 30))
    assert (
        images.page_class(np.asarray(im), images.COLOUR_BLOCK, images.TINT_P99, images.MARK_LIMITS) == images.GRAY_MARK
    )
    raw = _encode_bytes(im, "PNG")
    replaced, meta = rebuild_encode.encode_rebuilt(
        enc_cfg,
        [rebuild_encode.RebuiltMember(0, "001.png", im, images.PNG, raw)],
        {"gray": 75, "colour": 75},
        rebuild_encode.EncodeOptions(5, "page", "rework-work-", rebuild_encode.PAGE_FORMATS),
    )
    assert any(name == "oxipng" for name, _ in fake_convert.CALLS)
    assert images.detect(replaced["001.png"]) == images.PNG
    out_im, _ = images.open_image(replaced["001.png"])
    assert out_im.convert("RGB").getpixel((120, 430)) == (220, 30, 30), "gray-mark badge colour preserved"
    assert meta[0] == (len(replaced["001.png"]), 800, 1000)


@budget(load="fs", seconds=5)
def test_jpeg_preserves_grayscale_1_channel_and_colour_rgb_without_starting_encoder(enc_cfg, monkeypatch):
    """JPEG re-encodes at q92 keeping grayscale pages 1-channel ('L') and colour 'RGB' without starting encoder."""
    monkeypatch.setattr(convert, "encoder", lambda _cfg: pytest.fail("JPEG-only crop must not start convert.encoder"))
    gray_l = _textured(21, 80, 60, gray=True)
    gray_rgb_arr = np.stack([np.asarray(gray_l)] * 3, axis=-1)
    gray_rgb = Image.fromarray(gray_rgb_arr, "RGB")
    colour_rgb = _textured(22, 80, 60)

    members = [
        rebuild_encode.RebuiltMember(0, "001.jpg", gray_l, images.JPEG, _encode_bytes(gray_l, "JPEG", quality=90)),
        rebuild_encode.RebuiltMember(1, "002.jpg", gray_rgb, images.JPEG, _encode_bytes(gray_rgb, "JPEG", quality=90)),
        rebuild_encode.RebuiltMember(
            2, "003.jpg", colour_rgb, images.JPEG, _encode_bytes(colour_rgb, "JPEG", quality=90)
        ),
    ]
    replaced, meta = rebuild_encode.encode_rebuilt(
        enc_cfg,
        members,
        {"gray": 75, "colour": 75},
        rebuild_encode.EncodeOptions(6, "page", "rework-work-", rebuild_encode.PAGE_FORMATS),
    )
    for name in ("001.jpg", "002.jpg", "003.jpg"):
        assert images.detect(replaced[name]) == images.JPEG
    with Image.open(io.BytesIO(replaced["001.jpg"])) as im0:
        assert im0.mode == "L", f"L-mode JPEG must stay 1-channel L, got {im0.mode}"
    with Image.open(io.BytesIO(replaced["002.jpg"])) as im1:
        assert im1.mode == "L", f"R==G==B RGB JPEG must encode as 1-channel L, got {im1.mode}"
    with Image.open(io.BytesIO(replaced["003.jpg"])) as im2:
        assert im2.mode == "RGB", f"colour JPEG must stay RGB, got {im2.mode}"
    assert meta[0][1:] == (80, 60)
    assert meta[2][1:] == (80, 60)
    assert _work_dirs(enc_cfg, "rework-work-") == [], "no scratch work dir created for JPEG-only"


@budget(load="fs", seconds=5)
def test_webp_lossless_is_pixel_exact_and_lossy_is_lossy_without_starting_encoder(enc_cfg, monkeypatch):
    """Lossless WebP stays lossless and pixel-exact; lossy WebP re-encodes lossy q90; encoder not started."""
    monkeypatch.setattr(convert, "encoder", lambda _cfg: pytest.fail("WebP-only crop must not start convert.encoder"))
    rgb = _textured(31, 64, 48)
    rgba = rgb.convert("RGBA")
    rgba.putpixel((5, 5), (10, 20, 30, 128))
    raw_ll_rgb = _encode_bytes(rgb, "WEBP", lossless=True)
    raw_ll_rgba = _encode_bytes(rgba, "WEBP", lossless=True)
    raw_lossy = _encode_bytes(rgb, "WEBP", quality=85)
    assert images.detect(raw_ll_rgb) == images.WEBP_LOSSLESS
    assert images.detect(raw_ll_rgba) == images.WEBP_LOSSLESS
    assert images.detect(raw_lossy) == images.WEBP_LOSSY

    members = [
        rebuild_encode.RebuiltMember(0, "001.webp", rgb, images.WEBP_LOSSLESS, raw_ll_rgb),
        rebuild_encode.RebuiltMember(1, "002.webp", rgba, images.WEBP_LOSSLESS, raw_ll_rgba),
        rebuild_encode.RebuiltMember(2, "003.webp", rgb, images.WEBP_LOSSY, raw_lossy),
    ]
    replaced, meta = rebuild_encode.encode_rebuilt(
        enc_cfg,
        members,
        {"gray": 75, "colour": 75},
        rebuild_encode.EncodeOptions(7, "page", "rework-work-", rebuild_encode.PAGE_FORMATS),
    )
    assert images.detect(replaced["001.webp"]) == images.WEBP_LOSSLESS
    assert images.detect(replaced["002.webp"]) == images.WEBP_LOSSLESS
    assert images.detect(replaced["003.webp"]) == images.WEBP_LOSSY

    dec_ll, alpha_ll = images.open_image(replaced["001.webp"])
    assert not alpha_ll
    assert np.array_equal(np.asarray(dec_ll.convert("RGB")), np.asarray(rgb)), "lossless WebP must be pixel-exact"

    dec_rgba, alpha_rgba = images.open_image(replaced["002.webp"])
    assert alpha_rgba
    assert np.array_equal(np.asarray(dec_rgba.convert("RGBA")), np.asarray(rgba)), "lossless RGBA WebP pixel-exact"

    dec_lossy, _ = images.open_image(replaced["003.webp"])
    assert dec_lossy.size == (64, 48)
    assert meta[2] == (len(replaced["003.webp"]), 64, 48)


@budget(load="fs", seconds=5)
def test_encode_rebuilt_refuses_gif_animated_webp_and_cleans_up_on_tool_error(enc_cfg, monkeypatch):
    """encode_rebuilt refuses GIF & animated WebP via its format guard, and wraps ToolError cleaning scratch."""
    im = _textured(41, 40, 40)
    gif_raw = _encode_bytes(im, "GIF")
    with pytest.raises(errors.CommandError, match=r"page 0 \(001\.gif\).*GIF"):
        rebuild_encode.encode_rebuilt(
            enc_cfg,
            [rebuild_encode.RebuiltMember(0, "001.gif", im, images.GIF, gif_raw)],
            {"gray": 75, "colour": 75},
            rebuild_encode.EncodeOptions(8, "page", "rework-work-", rebuild_encode.PAGE_FORMATS),
        )

    anim_raw = _animated_webp_bytes()
    with pytest.raises(errors.CommandError, match=r"page 1 \(002\.webp\).*WEBP_ANIMATED"):
        rebuild_encode.encode_rebuilt(
            enc_cfg,
            [rebuild_encode.RebuiltMember(1, "002.webp", im, images.WEBP_LOSSY, anim_raw)],
            {"gray": 75, "colour": 75},
            rebuild_encode.EncodeOptions(9, "page", "rework-work-", rebuild_encode.PAGE_FORMATS),
        )

    assert rebuild_encode.encode_rebuilt(
        enc_cfg,
        [],
        {"gray": 75, "colour": 75},
        rebuild_encode.EncodeOptions(10, "page", "rework-work-", rebuild_encode.PAGE_FORMATS),
    ) == ({}, {})

    # ToolError wrapped as CommandError with scratch cleaned up
    raw_avif = _encode_bytes(im, "AVIF", quality=85, speed=10, subsampling="4:2:0")

    def boom(*args, **kwargs):
        del kwargs
        raise tools.ToolError(1, list(args), b"", b"tool boom")

    monkeypatch.setattr(tools, "run", boom)
    with pytest.raises(errors.CommandError, match="tool boom"):
        rebuild_encode.encode_rebuilt(
            enc_cfg,
            [rebuild_encode.RebuiltMember(0, "001.avif", im, images.AVIF, raw_avif)],
            {"gray": 75, "colour": 75},
            rebuild_encode.EncodeOptions(11, "page", "rework-work-", rebuild_encode.PAGE_FORMATS),
        )
    assert _work_dirs(enc_cfg, "rework-work-") == [], "work dir removed after ToolError"


@budget(load="fs", seconds=5)
def test_encode_rebuilt_passes_a_scorer_error_on_and_cleans_up(enc_cfg):
    """A scorer error is the machine's: it comes out as VshipError, not as the page's CommandError."""
    im = _textured(42, 40, 40)
    raw_avif = _encode_bytes(im, "AVIF", quality=85, speed=10, subsampling="4:2:0")

    def gpu_lost(_ref, _dec):
        msg = "GPU lost"
        raise vship.VshipError(msg)

    fake_convert.SCORE[0] = gpu_lost
    with pytest.raises(vship.VshipError, match="GPU lost"):
        rebuild_encode.encode_rebuilt(
            enc_cfg,
            [rebuild_encode.RebuiltMember(0, "001.avif", im, images.AVIF, raw_avif)],
            {"gray": 75, "colour": 75},
            rebuild_encode.EncodeOptions(12, "page", "rework-work-", rebuild_encode.PAGE_FORMATS),
        )
    assert _work_dirs(enc_cfg, "rework-work-") == [], "work dir removed after a scorer error"
