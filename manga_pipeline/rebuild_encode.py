"""Generic rebuilt-member re-encoder (SPEC "Retroactive updates"): format guard and per-format re-encoding.

Shared by `rewrite cut-strip` (AVIF, PNG boundary slices) and `rewrite crop-page` (AVIF, PNG, JPEG, lossy/lossless WebP
pages). Owns the single format guard (`detect_format`, `check_format`) and per-format encoding:
- AVIF through `stages/convert.encoder` at series calibrated quality, preserving `av1C` chroma (clamping `400` -> `420`
  when cropped pixels classify as colour) and failing fast on SSIMULACRA2 failure after q90 retry;
- PNG through `enc.lossless_pages` preserving colour on `gray-mark` pages;
- JPEG through Pillow at `covers.JPEG_QUALITY` (92), keeping grayscale pages 1-channel (`"L"`);
- Lossless WebP (`VP8L` / `VP8X`+`VP8L`) through Pillow lossless, and lossy WebP (`VP8 `) at `covers.WEBP_QUALITY` (90).
"""

import contextlib
import io
import shutil
import uuid
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
from PIL import Image

from manga_pipeline import config, errors, images
from manga_pipeline.convert import covers, image, pages, plan, tools, vship
from manga_pipeline.junk import band_cut
from manga_pipeline.stages import convert

STRIP_FORMATS: frozenset[str] = frozenset({images.AVIF, images.PNG})
PAGE_FORMATS: frozenset[str] = frozenset(
    {images.AVIF, images.PNG, images.JPEG, images.WEBP_LOSSY, images.WEBP_LOSSLESS}
)
_TOOL_FORMATS: frozenset[str] = frozenset({images.AVIF, images.PNG})
_FORMAT_ORDER = (images.AVIF, images.PNG, images.JPEG, images.WEBP_LOSSY, images.WEBP_LOSSLESS)
_VP8X_HEADER_MIN = 21  # RIFF(4) + size(4) + WEBP(4) + VP8X(4) + size(4) + flags(1)
_VP8X_ANIM_BIT = 0x02  # VP8X feature-flag bit 1: animation


@dataclass(frozen=True)
class RebuiltMember:
    """1 cropped archive member ready to re-encode in its own format."""

    archive_index: int
    name: str
    image: Image.Image
    fmt: str
    raw_source: bytes


@dataclass(frozen=True)
class EncodeOptions:
    """Caller options for `encode_rebuilt`: file id, unit label, scratch dir prefix, allowed formats, lazy encoder."""

    file_id: int
    unit_label: str
    scratch_prefix: str
    allowed_formats: Collection[str]
    get_encoder: Callable[[], image.Encoder] | None = None


class _ToolTasks(NamedTuple):
    avif_tasks: list[image.PageTask]
    avif_members: list[tuple[RebuiltMember, Path, tuple[int, int]]]
    png_tasks: list[image.LosslessTask]
    png_members: list[tuple[RebuiltMember, Path, tuple[int, int]]]


def _is_vp8x_animated(data: bytes) -> bool:
    """Return whether `data` is a RIFF/WEBP VP8X container with the animation flag bit set."""
    return (
        len(data) >= _VP8X_HEADER_MIN
        and data[:4] == b"RIFF"
        and data[8:12] == b"WEBP"
        and data[12:16] == b"VP8X"
        and bool(data[20] & _VP8X_ANIM_BIT)
    )


def detect_format(data: bytes) -> str:
    """Return the image format of `data`, treating any VP8X animation-flagged WebP as `images.WEBP_ANIMATED`."""
    if _is_vp8x_animated(data):
        return images.WEBP_ANIMATED
    return images.detect(data)


def check_format(
    archive_index: int,
    name: str,
    fmt: str,
    *,
    allowed: Collection[str],
    unit_label: str,
) -> None:
    """Raise `errors.CommandError` when `fmt` is not in `allowed`, naming the unit, index, member, and format."""
    if fmt in allowed:
        return
    ordered = [f for f in _FORMAT_ORDER if f in allowed] + sorted(f for f in allowed if f not in _FORMAT_ORDER)
    allowed_text = ", ".join(ordered)
    msg = f"{unit_label} {archive_index} ({name}) has format {fmt}: only {allowed_text} can be re-encoded"
    raise errors.CommandError(msg)


def _normalize_alpha(im: Image.Image) -> tuple[Image.Image, bool]:
    """Strip a fully opaque alpha band; return `(image, has_real_alpha)`."""
    if "A" not in im.getbands():
        return im, False
    has_alpha = int(np.asarray(im.getchannel("A")).min()) < images.CHANNEL_MAX
    if not has_alpha:
        return im.convert("L" if im.mode == "LA" else "RGB"), False
    return im, True


def _is_grayscale_rgb(rgb: Image.Image) -> bool:
    """Return whether every pixel of an RGB image has R == G == B."""
    arr = np.asarray(rgb)
    return bool(np.array_equal(arr[..., 0], arr[..., 1]) and np.array_equal(arr[..., 0], arr[..., 2]))


def _encode_jpeg(im: Image.Image, *, has_alpha: bool) -> bytes:
    """Re-encode `im` as JPEG at `covers.JPEG_QUALITY` (92), keeping grayscale 1-channel (`"L"`)."""
    flat = images.flatten(im, alpha=has_alpha)[0]
    if flat.mode == "L":
        out_im = flat
    else:
        rgb = flat.convert("RGB")
        out_im = rgb.convert("L") if _is_grayscale_rgb(rgb) else rgb
    buf = io.BytesIO()
    out_im.save(buf, "JPEG", quality=covers.JPEG_QUALITY, optimize=True, progressive=True)
    data = buf.getvalue()
    if images.detect(data) != images.JPEG:
        msg = "Pillow did not produce a valid JPEG stream"
        raise RuntimeError(msg)
    return data


def _encode_webp(im: Image.Image, *, has_alpha: bool, lossless: bool) -> bytes:
    """Re-encode `im` as lossless WebP or lossy WebP at `covers.WEBP_QUALITY` (90)."""
    buf = io.BytesIO()
    if lossless:
        out_im = im.convert("RGBA" if has_alpha else "RGB")
        out_im.save(buf, "WEBP", lossless=True)
        want = images.WEBP_LOSSLESS
    else:
        out_im = images.flatten(im, alpha=has_alpha)[0].convert("RGB")
        out_im.save(buf, "WEBP", quality=covers.WEBP_QUALITY, method=6)
        want = images.WEBP_LOSSY
    data = buf.getvalue()
    if images.detect(data) != want:
        msg = f"Pillow did not produce a valid {want} stream"
        raise RuntimeError(msg)
    return data


def _encode_pillow_member(m: RebuiltMember) -> tuple[bytes, tuple[int, int, int]]:
    """Re-encode a JPEG or WebP member through Pillow and return `(bytes, (nbytes, w, h))`."""
    cropped, has_alpha = _normalize_alpha(m.image)
    if m.fmt == images.JPEG:
        data = _encode_jpeg(cropped, has_alpha=has_alpha)
    elif m.fmt == images.WEBP_LOSSLESS:
        data = _encode_webp(cropped, has_alpha=has_alpha, lossless=True)
    elif m.fmt == images.WEBP_LOSSY:
        data = _encode_webp(cropped, has_alpha=has_alpha, lossless=False)
    else:
        msg = f"unsupported Pillow re-encode format {m.fmt}"
        raise RuntimeError(msg)
    return data, (len(data), cropped.width, cropped.height)


def _prepare_tool_tasks(
    members: Sequence[RebuiltMember],
    cal_q: Mapping[str, int],
    work_dir: Path,
    unit_label: str,
) -> _ToolTasks:
    """Write intermediate PNGs and build AVIF and lossless-PNG encoder tasks for `members`."""
    avif_tasks: list[image.PageTask] = []
    avif_members: list[tuple[RebuiltMember, Path, tuple[int, int]]] = []
    png_tasks: list[image.LosslessTask] = []
    png_members: list[tuple[RebuiltMember, Path, tuple[int, int]]] = []
    for idx, m in enumerate(members):
        cropped, has_alpha = _normalize_alpha(m.image)
        flat_rgb = np.asarray(images.flatten(cropped, alpha=has_alpha)[0].convert("RGB"))
        cls = images.page_class(flat_rgb, images.COLOUR_BLOCK, images.TINT_P99, images.MARK_LIMITS)
        unit_dir = work_dir / f"u{idx:03d}"
        unit_dir.mkdir(parents=True, exist_ok=True)
        src_png = unit_dir / f"unit_{idx:03d}.png"
        images.save_png(cropped.convert("RGBA" if has_alpha else "RGB"), src_png)
        if m.fmt == images.AVIF:
            src_chroma = images.avif_chroma(m.raw_source)
            if src_chroma is None:
                msg = f"{unit_label} {m.archive_index} ({m.name}): cannot read AVIF chroma from av1C box"
                raise errors.CommandError(msg)
            if src_chroma == "400":
                src_chroma = "420"
            yuv = plan.yuv_for(cls, src_chroma)
            out_avif = unit_dir / f"unit_{idx:03d}.avif"
            avif_tasks.append(
                {
                    "src": str(src_png),
                    "out": str(out_avif),
                    "tmp": str(unit_dir),
                    "fmt": image.RENDERED_FMT,
                    "cls": cls,
                    "yuv": yuv,
                    "jpeg_feed": False,
                    "q": cal_q[plan.quality_group(yuv)],
                    "retry_q": image.RETRY_QUALITY,
                }
            )
            avif_members.append((m, out_avif, cropped.size))
        else:
            out_png = unit_dir / f"unit_{idx:03d}.out.png"
            grayable = cls == images.GRAY and not pages.has_colour(pages.Page(src_png.read_bytes()))
            png_tasks.append(
                {
                    "src": str(src_png),
                    "out": str(out_png),
                    "tmp": str(unit_dir),
                    "fmt": images.PNG,
                    "cls": cls,
                    "jpeg_gray": False,
                    "grayable": grayable,
                }
            )
            png_members.append((m, out_png, cropped.size))
    return _ToolTasks(avif_tasks, avif_members, png_tasks, png_members)


def _encode_tool_members(
    cfg: config.Config,
    members: Sequence[RebuiltMember],
    cal_q: Mapping[str, int],
    opts: EncodeOptions,
) -> tuple[dict[str, bytes], dict[int, tuple[int, int, int]]]:
    """Run AVIF and lossless-PNG re-encodes through `stages/convert.encoder`, cleaning the scratch work folder."""
    work_dir = config.abs_path(cfg["paths"]["scratch"]) / f"{opts.scratch_prefix}{opts.file_id}-{uuid.uuid4().hex}"
    work_dir.mkdir(parents=True, exist_ok=True)
    replaced: dict[str, bytes] = {}
    meta: dict[int, tuple[int, int, int]] = {}
    try:
        tasks = _prepare_tool_tasks(members, cal_q, work_dir, opts.unit_label)
        try:
            with (
                contextlib.nullcontext(opts.get_encoder()) if opts.get_encoder is not None else convert.encoder(cfg)
            ) as enc:
                if tasks.avif_tasks:
                    recs, failed = enc.avif_pages(tasks.avif_tasks, stop_on_fail=True)
                    if failed is not None or any(not r["ok"] for r in recs):
                        bad_rec = failed if failed is not None else next(r for r in recs if not r["ok"])
                        by_src_name = {
                            Path(task["src"]).name: m
                            for task, (m, _, _) in zip(tasks.avif_tasks, tasks.avif_members, strict=True)
                        }
                        bad = by_src_name[bad_rec["name"]]
                        msg = (
                            f"AVIF re-encode of {opts.unit_label} {bad.archive_index} ({bad.name}) failed "
                            f"SSIMULACRA2 ({bad_rec['score']} < {image.SCORE_FLOOR} at q{bad_rec['q']})"
                        )
                        raise errors.CommandError(msg)
                    for m, out_path, (cw, ch) in tasks.avif_members:
                        data = out_path.read_bytes()
                        replaced[m.name] = data
                        meta[m.archive_index] = (len(data), cw, ch)
                if tasks.png_tasks:
                    enc.lossless_pages(tasks.png_tasks)
                    for m, out_path, (cw, ch) in tasks.png_members:
                        data = out_path.read_bytes()
                        replaced[m.name] = data
                        meta[m.archive_index] = (len(data), cw, ch)
        except (tools.ToolError, vship.VshipError, RuntimeError, *band_cut.DECODE_ERRORS) as e:
            if errors.is_share_error(e):
                raise
            msg = f"{opts.unit_label} re-encode failed: {e}"
            raise errors.CommandError(msg) from e
        return replaced, meta
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def encode_rebuilt(
    cfg: config.Config,
    members: Sequence[RebuiltMember],
    cal_q: Mapping[str, int],
    opts: EncodeOptions,
) -> tuple[dict[str, bytes], dict[int, tuple[int, int, int]]]:
    """Validate formats and re-encode `members` in their own formats; return `({name: bytes}, {arch_idx: (n, w, h)})`.

    Only starts `convert.encoder(cfg)` and creates a scratch work dir when at least 1 member is AVIF or PNG.
    """
    if not members:
        return {}, {}
    for m in members:
        eff_fmt = images.WEBP_ANIMATED if _is_vp8x_animated(m.raw_source) else m.fmt
        check_format(m.archive_index, m.name, eff_fmt, allowed=opts.allowed_formats, unit_label=opts.unit_label)
    tool_members = [m for m in members if m.fmt in _TOOL_FORMATS]
    pillow_members = [m for m in members if m.fmt not in _TOOL_FORMATS]
    replaced: dict[str, bytes] = {}
    meta: dict[int, tuple[int, int, int]] = {}
    for m in pillow_members:
        try:
            data, m_meta = _encode_pillow_member(m)
        except (RuntimeError, *band_cut.DECODE_ERRORS) as e:
            if errors.is_share_error(e):
                raise
            msg = f"{opts.unit_label} re-encode failed: {e}"
            raise errors.CommandError(msg) from e
        replaced[m.name] = data
        meta[m.archive_index] = m_meta
    if tool_members:
        tool_replaced, tool_meta = _encode_tool_members(cfg, tool_members, cal_q, opts)
        replaced.update(tool_replaced)
        meta.update(tool_meta)
    return replaced, meta
