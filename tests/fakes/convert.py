"""Fakes of the convert stage's outside world (SPEC "Tests": offline, no GPU): the 3 image tools and the scorer.

fake_run stands in for convert.tools.run and does each tool's job with Pillow, so the files it writes are real images
of the right format: avifenc writes an AVIF of the feed (gray for --yuv 400), jpegtran copies its input (with
-grayscale, strips Cb/Cr into a 1-component grayscale JPEG), and oxipng copies its input (lossless by definition). Every
call is appended to CALLS as (tool name, args), and each avifenc output's quality is recorded in QUALITIES (read with
quality_of).

install also runs the page workers as threads (convert.image.pool), so the fake tools reach them.

FakeScorer stands in for convert.vship.Scorer. Its score comes from SCORE(ref path, avif path), by default 90; a test
sets its own, e.g. reading the quality with quality_of(dec).

install(setattr) puts both in place and makes the tool files the config names, for a test (monkeypatch.setattr) or a
process run as a world (tests/world_run.py).
"""

import math
import multiprocessing
import os
import pickle
import shutil
import struct
import time
from collections.abc import Callable
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

from PIL import Image

from manga_pipeline import config, fleet, images
from manga_pipeline.convert import image, pages, tools, vship

from tests import base_cfg

REAL_RUN = tools.run  # taken at import, before install replaces it
REAL_SCORER = vship.Scorer  # taken at import, before install replaces it
REAL_FLEET_TOOLS = fleet.tool_versions  # taken at import, before install replaces it
CALLS = []
QUALITIES: dict[Path, int] = {}
DEFAULT_SCORE = 90.0
SCORE: list[Callable[..., float]] = [lambda _ref, _dec: DEFAULT_SCORE]  # 1-element holder: tests replace SCORE[0]


def quality_of(path: Path) -> int:
    """Return the quality fake_run last encoded path at."""
    return QUALITIES[Path(path)]


def _tool(path):
    return Path(path).name.removesuffix(".exe")


def _after(args, flag):
    return args[args.index(flag) + 1]


def fake_run(*args, timeout=None):
    del timeout
    args = [str(a) for a in args]
    name, rest = _tool(args[0]), args[1:]
    CALLS.append((name, rest))
    if name == "avifenc":
        feed, out = rest[-2], rest[-1]
        q = int(_after(rest, "-q"))
        yuv = _after(rest, "--yuv")
        if yuv not in ("400", "420", "422", "444"):
            msg = f"fake avifenc: invalid --yuv {yuv!r}"
            raise ValueError(msg)
        QUALITIES[Path(out)] = q
        with Image.open(feed) as src:
            if src.mode == "CMYK":
                msg = "fake avifenc: CMYK input is not supported"
                raise ValueError(msg)
            has_alpha = "A" in src.getbands() or src.has_transparency_data
            mode = ("LA" if has_alpha else "L") if yuv == "400" else ("RGBA" if has_alpha else "RGB")
            im = src.convert(mode)
            im.save(out, "AVIF", quality=q, speed=10)
    elif name == "jpegtran":
        data = Path(rest[-1]).read_bytes()
        if images.detect(data) != images.JPEG:
            msg = f"fake jpegtran: not a JPEG file: {rest[-1]}"
            raise ValueError(msg)
        if "-grayscale" in rest:
            if not pages.jpeg_gray(data):
                msg = f"fake jpegtran: -grayscale refused non-YCbCr/gray JPEG: {rest[-1]}"
                raise ValueError(msg)
            keep_icc = "-copy" in rest and _after(rest, "-copy") == "icc"
            Path(_after(rest, "-outfile")).write_bytes(_jpeg_grayscale(data, keep_icc=keep_icc))
        else:
            shutil.copyfile(rest[-1], _after(rest, "-outfile"))
    elif name == "oxipng":
        data = Path(rest[-1]).read_bytes()
        if images.detect(data) != images.PNG:
            msg = f"fake oxipng: not a PNG file: {rest[-1]}"
            raise ValueError(msg)
        shutil.copyfile(rest[-1], _after(rest, "--out"))
    else:
        msg = f"fake_run: no fake for tool {args[0]}"
        raise AssertionError(msg)


# ITU-T T.81 Table K.3: standard luminance DC Huffman table (covers all 8-bit JPEG DC categories 0..11).
_STD_DC_COUNTS = bytes([0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0])
_STD_DC_SYMS = bytes(range(12))


@dataclass(frozen=True)
class _JpegFrame:
    """Parsed markers of a baseline JPEG (SOF0) needed to strip Cb/Cr losslessly."""

    precision: int
    height: int
    width: int
    comps: list[tuple[int, int, int, int]]  # (cid, h_samp, v_samp, qtable_id)
    sos_comps: list[tuple[int, int, int]]  # (cid, dc_tbl, ac_tbl)
    dqts: dict[int, tuple[int, bytes]]
    dhts: dict[tuple[int, int], tuple[bytes, bytes]]
    iccs: list[bytes]
    scan_start: int


def _parse_dqt(seg: bytes, dqts: dict[int, tuple[int, bytes]]) -> None:
    i = 0
    while i < len(seg):
        pq, tq = seg[i] >> 4, seg[i] & 0xF
        i += 1
        size = 128 if pq else 64
        dqts[tq] = (pq, seg[i : i + size])
        i += size


def _parse_dht(seg: bytes, dhts: dict[tuple[int, int], tuple[bytes, bytes]]) -> None:
    i = 0
    while i < len(seg):
        tc, th = seg[i] >> 4, seg[i] & 0xF
        i += 1
        counts = seg[i : i + 16]
        i += 16
        total = sum(counts)
        dhts[(tc, th)] = (counts, seg[i : i + total])
        i += total


def _parse_jpeg(data: bytes, *, keep_icc: bool) -> _JpegFrame:
    if data[:2] != b"\xff\xd8":
        msg = "fake jpegtran: missing SOI"
        raise ValueError(msg)
    pos = 2
    dqts: dict[int, tuple[int, bytes]] = {}
    dhts: dict[tuple[int, int], tuple[bytes, bytes]] = {}
    iccs: list[bytes] = []
    sof: tuple[int, int, int, list[tuple[int, int, int, int]]] | None = None
    while pos < len(data):
        while pos < len(data) and data[pos] == 0xFF:
            pos += 1
        marker = data[pos]
        pos += 1
        if marker == 0xD9:
            break
        length = struct.unpack(">H", data[pos : pos + 2])[0]
        seg = data[pos + 2 : pos + length]
        pos += length
        if marker == 0xDB:
            _parse_dqt(seg, dqts)
        elif marker == 0xC0:
            prec, height, width, nf = struct.unpack(">BHHB", seg[:6])
            comps = [
                (cid, hv >> 4, hv & 0xF, tq)
                for k in range(nf)
                for cid, hv, tq in (struct.unpack(">BBB", seg[6 + 3 * k : 9 + 3 * k]),)
            ]
            sof = (prec, height, width, comps)
        elif marker == 0xC4:
            _parse_dht(seg, dhts)
        elif marker == 0xE2 and keep_icc and seg.startswith(b"ICC_PROFILE\x00"):
            iccs.append(seg)
        elif marker == 0xDA and sof is not None:
            ns = seg[0]
            sos_comps = [(seg[1 + 2 * k], seg[2 + 2 * k] >> 4, seg[2 + 2 * k] & 0xF) for k in range(ns)]
            return _JpegFrame(*sof, sos_comps, dqts, dhts, iccs, pos)
    msg = "fake jpegtran: unsupported non-baseline JPEG"
    raise ValueError(msg)


def _huffman_maps(counts: bytes, syms: bytes) -> tuple[dict[tuple[int, int], int], dict[int, tuple[int, int]]]:
    dec: dict[tuple[int, int], int] = {}
    enc: dict[int, tuple[int, int]] = {}
    code, idx = 0, 0
    for length in range(1, 17):
        for _ in range(counts[length - 1]):
            dec[(length, code)] = syms[idx]
            enc[syms[idx]] = (code, length)
            code += 1
            idx += 1
        code <<= 1
    return dec, enc


class _BitReader:
    def __init__(self, raw: bytes) -> None:
        self._raw = raw
        self._pos = 0

    def bits(self, n: int) -> int:
        val = 0
        for _ in range(n):
            val = (val << 1) | ((self._raw[self._pos >> 3] >> (7 - (self._pos & 7))) & 1)
            self._pos += 1
        return val

    def huff(self, tbl: dict[tuple[int, int], int]) -> tuple[int, int, int]:
        code = 0
        for length in range(1, 17):
            code = (code << 1) | ((self._raw[self._pos >> 3] >> (7 - (self._pos & 7))) & 1)
            self._pos += 1
            sym = tbl.get((length, code))
            if sym is not None:
                return sym, code, length
        msg = "fake jpegtran: bad Huffman code"
        raise ValueError(msg)


def _unstuff_scan(data: bytes, start: int) -> bytes:
    raw = bytearray()
    i = start
    while i < len(data):
        byte = data[i]
        i += 1
        if byte == 0xFF:
            nxt = data[i]
            i += 1
            if nxt == 0x00:
                raw.append(0xFF)
            elif nxt == 0xD9:
                break
            else:
                msg = f"fake jpegtran: unexpected marker FF {nxt:02x} in scan"
                raise ValueError(msg)
        else:
            raw.append(byte)
    return bytes(raw)


def _decode_block(
    reader: _BitReader,
    dc_tbl: dict[tuple[int, int], int],
    ac_tbl: dict[tuple[int, int], int],
    *,
    keep_ac: bool,
) -> tuple[int, list[tuple[int, int]]]:
    cat, _, _ = reader.huff(dc_tbl)
    diff = reader.bits(cat) if cat else 0
    if cat and diff < (1 << (cat - 1)):
        diff -= (1 << cat) - 1
    ac_ops: list[tuple[int, int]] = []
    k = 1
    while k < 64:
        sym, code, clen = reader.huff(ac_tbl)
        if keep_ac:
            ac_ops.append((code, clen))
        if sym == 0x00:
            break
        run, size = sym >> 4, sym & 0xF
        if size:
            extra = reader.bits(size)
            if keep_ac:
                ac_ops.append((extra, size))
        k += run + 1
    return diff, ac_ops


def _decode_y_blocks(frame: _JpegFrame, raw: bytes) -> list[list[tuple[int, list[tuple[int, int]]]]]:
    decs = {k: _huffman_maps(*v)[0] for k, v in frame.dhts.items()}
    comp_map = {cid: (ch, cv) for cid, ch, cv, _ in frame.comps}
    h_max = max(ch for _, ch, _, _ in frame.comps)
    v_max = max(cv for _, _, cv, _ in frame.comps)
    mcu_cols = math.ceil(frame.width / (8 * h_max))
    mcu_rows = math.ceil(frame.height / (8 * v_max))
    y_cid, y_h, y_v, _ = frame.comps[0]
    y_blocks: list[list[tuple[int, list[tuple[int, int]]]]] = [
        [(0, []) for _ in range(mcu_cols * y_h)] for _ in range(mcu_rows * y_v)
    ]
    reader = _BitReader(raw)
    dc_pred = {cid: 0 for cid, _, _, _ in frame.comps}
    for mr in range(mcu_rows):
        for mc in range(mcu_cols):
            for cid, td, ta in frame.sos_comps:
                ch, cv = comp_map[cid]
                dc_tbl, ac_tbl = decs[(0, td)], decs[(1, ta)]
                is_y = cid == y_cid
                for bv in range(cv):
                    for bh in range(ch):
                        diff, ac_ops = _decode_block(reader, dc_tbl, ac_tbl, keep_ac=is_y)
                        dc_pred[cid] += diff
                        if is_y:
                            y_blocks[mr * cv + bv][mc * ch + bh] = (dc_pred[cid], ac_ops)
    return y_blocks


def _encode_gray_scan(y_blocks: list[list[tuple[int, list[tuple[int, int]]]]], width: int, height: int) -> bytes:
    _, dc_enc = _huffman_maps(_STD_DC_COUNTS, _STD_DC_SYMS)
    scan = bytearray()
    acc, nbits, prev_dc = 0, 0, 0

    def put_bits(val: int, count: int) -> None:
        nonlocal acc, nbits
        acc = (acc << count) | val
        nbits += count
        while nbits >= 8:
            nbits -= 8
            byte = (acc >> nbits) & 0xFF
            scan.append(byte)
            if byte == 0xFF:
                scan.append(0x00)

    for by in range(math.ceil(height / 8)):
        for bx in range(math.ceil(width / 8)):
            dc_val, ac_ops = y_blocks[by][bx]
            diff = dc_val - prev_dc
            prev_dc = dc_val
            cat = abs(diff).bit_length()
            code, clen = dc_enc[cat]
            put_bits(code, clen)
            if cat:
                put_bits(diff if diff >= 0 else (1 << cat) - 1 + diff, cat)
            for val, length in ac_ops:
                put_bits(val, length)
    if nbits:
        put_bits((1 << (8 - nbits)) - 1, 8 - nbits)
    return bytes(scan)


def _jpeg_grayscale(data: bytes, *, keep_icc: bool = False) -> bytes:
    """Losslessly drop Cb/Cr from a baseline YCbCr JPEG (or strip metadata from a 1-component JPEG)."""
    frame = _parse_jpeg(data, keep_icc=keep_icc)
    y_cid, _, _, y_tq = frame.comps[0]
    _, y_dc_th, y_ac_th = next(c for c in frame.sos_comps if c[0] == y_cid)
    out = bytearray(b"\xff\xd8")
    for icc in frame.iccs:
        out += b"\xff\xe2" + struct.pack(">H", len(icc) + 2) + icc
    pq, qt = frame.dqts[y_tq]
    out += b"\xff\xdb" + struct.pack(">HB", len(qt) + 3, pq << 4) + qt
    out += b"\xff\xc0" + struct.pack(">HBHHBBBB", 11, frame.precision, frame.height, frame.width, 1, y_cid, 0x11, 0)
    if len(frame.comps) == 1:
        for tc, th in ((0, y_dc_th), (1, y_ac_th)):
            counts, syms = frame.dhts[(tc, th)]
            out += b"\xff\xc4" + struct.pack(">HB", 19 + len(syms), tc << 4) + counts + syms
        out += b"\xff\xda" + struct.pack(">HBBBBBB", 8, 1, y_cid, 0x00, 0, 63, 0)
        out += data[frame.scan_start :]
        return bytes(out)
    out += b"\xff\xc4" + struct.pack(">HB", 19 + len(_STD_DC_SYMS), 0x00) + _STD_DC_COUNTS + _STD_DC_SYMS
    ac_counts, ac_syms = frame.dhts[(1, y_ac_th)]
    out += b"\xff\xc4" + struct.pack(">HB", 19 + len(ac_syms), 0x10) + ac_counts + ac_syms
    out += b"\xff\xda" + struct.pack(">HBBBBBB", 8, 1, y_cid, 0x00, 0, 63, 0)
    y_blocks = _decode_y_blocks(frame, _unstuff_scan(data, frame.scan_start))
    out += _encode_gray_scan(y_blocks, frame.width, frame.height) + b"\xff\xd9"
    return bytes(out)


class FakeScorer:
    made: ClassVar[list[Path]] = []  # every construction's path: a test can count them

    def __init__(self, path, *, gpu: int, threads: int):
        FakeScorer.made.append(Path(path))
        self.path = Path(path)
        self.gpu = gpu
        self.threads_count = threads
        self.threads = ThreadPoolExecutor(threads, thread_name_prefix="fake-vship")

    def score_files(self, reference, distorted):
        ref_path, dist_path = Path(reference), Path(distorted)
        with Image.open(ref_path) as ref_im, Image.open(dist_path) as dist_im:
            ref_im.load()
            dist_im.load()
            if ref_im.size != dist_im.size:
                msg = f"fake scorer: size mismatch {ref_im.size} vs {dist_im.size}"
                raise ValueError(msg)
        return SCORE[0](ref_path, dist_path)


# What fleet.tool_versions reports for the fake tools (SPEC "State": the tools' versions enter the fleet digest).
FAKE_TOOL_VERSIONS = {"avifenc": "fake", "jpegtran": "fake", "oxipng": "fake", "vship": "fake"}


def _pickled_result(fn, args, kwargs):
    """Run fn in the worker and pickle its result or its error, as a spawned process sends either back."""
    try:
        result = fn(*args, **kwargs)
    except Exception as e:
        pickle.dumps(e)
        raise
    pickle.dumps(result)
    return result


class PicklingPool(ThreadPoolExecutor):
    """The page workers as threads (the fake tools reach them) that pickle each job as the real spawn pool does.

    image.pool is a spawn ProcessPoolExecutor: a job's function and arguments, and its result, cross a process boundary
    by pickle. A lambda or a closure sent to a worker fails there; it fails here too.
    """

    def submit(self, fn, /, *args, **kwargs) -> Future:
        """Pickle the job, then run it on a thread and pickle its result."""
        pickle.dumps((fn, args, kwargs))
        return super().submit(_pickled_result, fn, args, kwargs)


def _install_in_worker():
    install(setattr)


def spawned_pool(workers):
    """Return page workers as real spawned processes, the fake tools installed in each."""
    return ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"), initializer=_install_in_worker)


def die(_job):
    """Stand in for a page job whose worker is killed."""
    os._exit(1)


def beat(path):
    """Add a byte to the file at path every 50 ms, for 10 s: a page job that shows whether its worker lives."""
    for _ in range(200):
        with Path(path).open("ab") as f:
            f.write(b".")
        time.sleep(0.05)


def install(patch):
    """Put the fakes in place and create the tool files the config names.

    patch(target, name, value), e.g. monkeypatch.setattr, puts each fake in place; the tool files make the "image
    tools" preflight check pass.
    """
    for name in (*tools.NAMES, "vship"):
        path = config.abs_path(base_cfg()["tools"][name])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    patch(tools, "run", fake_run)
    patch(image, "pool", PicklingPool)  # threads: the fake tools reach the workers
    patch(vship, "Scorer", FakeScorer)
    patch(fleet, "tool_versions", lambda _cfg: dict(FAKE_TOOL_VERSIONS))  # the fakes have no version to print
    CALLS.clear()
    QUALITIES.clear()
    SCORE[0] = lambda _ref, _dec: DEFAULT_SCORE
