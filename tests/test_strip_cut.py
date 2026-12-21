"""Strip cuts (SPEC "Retroactive updates", strip cuts): row ranges cut out of a published strip file."""

import io
import json
import zipfile
from contextlib import closing, contextmanager
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from manga_pipeline import (
    archive,
    cli,
    comicinfo,
    config,
    db,
    errors,
    export,
    fleet,
    images,
    intake,
    measures,
    names,
    process,
    rewrite,
    strip,
    strip_cut,
    workflow,
)
from manga_pipeline.convert import tools
from manga_pipeline.junk import candidates, ml_features, ocr, redecide, review_run, store, strip_units
from manga_pipeline.stages import convert
from scripts import train_junk_ml

from tests.builders import add_series, config_file
from tests.fakes import convert as fake_convert
from tests.test_better_copies import through
from tests.test_page_removal import put_decision
from tests.test_rebuilds import file_row
from tests.test_restore import restore
from tests.test_rewrites import crash_after, progress, read, scan
from tests.timing import budget
from tests.world import LIBRARY_ID, World

SERIES = "Tower Climb"


@pytest.fixture
def world(tmp_path, monkeypatch):
    monkeypatch.setattr(ocr, "texts", lambda ims, _dev, _workers: [""] * len(ims))
    return World(tmp_path)


def _avif_bytes(im: Image.Image, *, subsampling: str | None = None) -> bytes:
    buf = io.BytesIO()
    if subsampling is None:
        im.save(buf, "AVIF", quality=85, speed=10)
    else:
        im.save(buf, "AVIF", quality=85, speed=10, subsampling=subsampling)
    return buf.getvalue()


def _png_bytes(im: Image.Image) -> bytes:
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


def _jpeg_bytes(im: Image.Image) -> bytes:
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=90)
    return buf.getvalue()


def _webp_bytes(im: Image.Image) -> bytes:
    buf = io.BytesIO()
    im.save(buf, "WEBP", quality=85)
    return buf.getvalue()


def _textured_block(seed: int, width: int, height: int, *, gray: bool = False) -> Image.Image:
    """Return a textured (signable) RGB image of `(width, height)`."""
    rng = np.random.default_rng(seed)
    if gray:
        vals = rng.integers(40, 210, (height, width), dtype=np.uint8)
        arr = np.stack([vals, vals, vals], axis=-1)
    else:
        arr = rng.integers(40, 210, (height, width, 3), dtype=np.uint8)
    return Image.fromarray(arr, "RGB")


def _strip_slice_im(width: int, segments: list[tuple[str, int, int]]) -> Image.Image:
    """Build 1 vertical slice image from segments: ('gap', h, 0) or ('block', h, seed) or ('uniform', h, shade)."""
    total_h = sum(h for _, h, _ in segments)
    out = Image.new("RGB", (width, total_h), (255, 255, 255))
    y = 0
    for kind, h, param in segments:
        if kind == "block":
            out.paste(_textured_block(param, width, h), (0, y))
        elif kind == "uniform":
            out.paste(Image.new("RGB", (width, h), (param, param, param)), (0, y))
        y += h
    return out


def _make_cbz(
    members: list[tuple[str, bytes]],
    *,
    series: str = SERIES,
    number: str = "1",
    with_pages_xml: bool = True,
    with_comicinfo: bool = True,
) -> bytes:
    """Build a store-mode CBZ with valid ComicInfo.xml and optional <Pages> entries."""
    page_names = archive.archive_pages([n for n, _ in members])
    by_name = dict(members)
    all_members = list(members)
    if with_comicinfo:
        entries = []
        if with_pages_xml:
            for idx, name in enumerate(page_names):
                raw = by_name[name]
                size = images.dimensions(raw) or images.open_image(raw)[0].size
                entry: dict[str, str | int] = {
                    "Image": idx,
                    "ImageSize": len(raw),
                    "ImageWidth": size[0],
                    "ImageHeight": size[1],
                }
                if archive.is_cover_name(name):
                    entry["Type"] = "FrontCover"
                entries.append(entry)
        xml = comicinfo.build(
            {"Series": series, "Number": number, "Title": f"Chapter {number}", "PageCount": len(page_names)},
            entries if with_pages_xml else None,
        )
        all_members.append((archive.COMICINFO, xml))
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:
        for n, d in all_members:
            z.writestr(n, d)
    return buf.getvalue()


def _seed_strip_file(world: World, members: list[tuple[str, bytes]], **opts) -> tuple[db.Row, int]:
    """Create a confirmed strip published_file in `world` with Kavita listing it; return (row, kavita_series_id)."""
    series: str = opts.pop("series", SERIES)
    origin: str = opts.pop("origin", "pipeline")
    junk: float | None = opts.pop("junk", 0.0)
    strip_length: int | None = opts.pop("strip_length", None)
    joined_parts: int | None = opts.pop("joined_parts", None)
    layout: str = opts.pop("layout", "strip")
    with_pages_xml: bool = opts.pop("with_pages_xml", True)
    with_comicinfo: bool = opts.pop("with_comicinfo", True)
    cal_q: int = opts.pop("cal_q", 75)
    bpp: float = opts.pop("bpp", 1.5)
    pages_in_opt = opts.pop("pages_in", None)
    assert not opts, f"unexpected _seed_strip_file options: {sorted(opts)}"
    folder = series
    file_name = "Ch.1.cbz"
    cbz_path = world.library / folder / file_name
    cbz_path.parent.mkdir(parents=True, exist_ok=True)
    raw_cbz = _make_cbz(members, series=series, with_pages_xml=with_pages_xml, with_comicinfo=with_comicinfo)
    cbz_path.write_bytes(raw_cbz)
    kid = world.kavita.add_series(series, folder, LIBRARY_ID)
    world.kavita.scan_library(LIBRARY_ID)
    world.kavita.run_scans()

    page_names = archive.archive_pages([n for n, _ in members])
    by_name = dict(members)
    content_idx = strip.content_indexes(page_names)
    content_sizes = [
        images.dimensions(by_name[page_names[i]]) or images.open_image(by_name[page_names[i]])[0].size
        for i in content_idx
    ]
    lib_len = measures.strip_length([{"width": w, "height": h} for w, h in content_sizes]) if content_sizes else 0
    stored_len = lib_len if (strip_length is None and origin == "pipeline") else strip_length
    pages_in = pages_in_opt if pages_in_opt is not None else (len(content_idx) if origin == "pipeline" else None)
    modal_w = content_sizes[0][0] if content_sizes else 200
    ident = names.identity(names.parse("Ch.1"))

    with closing(db.connect(world.cfg)) as conn:
        sid = add_series(conn, series)
        with db.transaction(conn):
            conn.execute(
                """UPDATE series SET kavita_series_id = %s, kavita_library_id = %s, rules_key = %s,
                    comicinfo_series = %s, folder = %s, baseline_at = %s WHERE id = %s""",
                (kid, LIBRARY_ID, series, series, f"library/{folder}", db.now(conn), sid),
            )
            conn.execute(
                "INSERT INTO series_conversion (series_id, layout, origin) VALUES (%s, %s, 'record')",
                (sid, layout),
            )
            for grp in ("gray", "colour"):
                conn.execute(
                    """INSERT INTO series_calibration (series_id, grp, q, fixed, origin, why)
                    VALUES (%s, %s, %s, 1, 'record', 'test')""",
                    (sid, grp, cal_q),
                )
            fid = db.one_row(
                conn,
                """INSERT INTO published_file (series_id, library_path, identity, state, size, pages_in, pages_out,
                    median_page_width, strip_length, junk, bpp, comicinfo_series, comicinfo_number,
                    comicinfo_title, origin, source, source_name, kind, cover_state, joined_parts)
                VALUES (%s, %s, %s, 'confirmed', %s, %s, %s, %s, %s, %s, %s, %s, '1',
                    'Chapter 1', %s, 'Src', 'Ch.1', 'main', %s, %s)
                RETURNING id""",
                (
                    sid,
                    f"library/{folder}/{file_name}",
                    ident,
                    len(raw_cbz),
                    pages_in,
                    len(page_names),
                    modal_w,
                    stored_len,
                    junk,
                    bpp,
                    series,
                    origin,
                    "volume:1" if any(archive.is_cover_name(n) for n in page_names) else "none",
                    joined_parts,
                ),
            )[0]
    return file_row(world, fid), kid


def cut_run(world: World, file_id: int, *ranges: str, decide: bool = False) -> list[str]:
    with closing(db.connect(world.cfg)) as conn:
        return strip_cut.run(world.context(conn, "export"), file_id, list(ranges), decide=decide)


def cut_preview(world: World, file_id: int, *ranges: str, decide: bool = False) -> list[str]:
    with closing(db.connect(world.cfg)) as conn:
        return strip_cut.preview(world.cfg, conn, file_id, list(ranges), decide=decide)


def settled(world: World) -> None:
    world.run(export)
    scan(world)
    world.run(export)


def path_of(world: World, row: db.Row):
    return config.to_local(world.cfg, row["library_path"])


def member_map(path) -> dict[str, bytes]:
    with zipfile.ZipFile(path) as z:
        return {n: z.read(n) for n in z.namelist()}


def staged_cuts(world: World) -> list[str]:
    return sorted(p.name for p in config.abs_path(world.cfg["paths"]["staging"]).glob("cut-strip-*"))


def scratch_work_dirs(world: World) -> list[str]:
    scratch = config.abs_path(world.cfg["paths"]["scratch"])
    if not scratch.exists():
        return []
    return sorted(p.name for p in scratch.glob("cut-strip-work-*"))


def run_cli(world: World, tmp_path, monkeypatch, capsys, *argv: str):
    monkeypatch.setattr(workflow, "context", lambda _cfg, conn, part: world.context(conn, part))
    cfg_path = str(config_file(tmp_path, world.cfg))
    code = cli.main(["--config", cfg_path, "rewrite", "cut-strip", *argv])
    cap = capsys.readouterr()
    return code, cap.out, cap.err


# ---------------------------------------------------------------- pure helpers


@budget(load="pure")
def test_avif_chroma_parses_av1c_box_for_all_subsamplings_and_non_avif():
    assert images.avif_chroma(_avif_bytes(Image.new("RGB", (32, 32), (100, 150, 200)), subsampling="4:2:0")) == "420"
    assert images.avif_chroma(_avif_bytes(Image.new("RGB", (32, 32), (100, 150, 200)), subsampling="4:4:4")) == "444"
    assert images.avif_chroma(_avif_bytes(Image.new("RGB", (32, 32), (100, 150, 200)), subsampling="4:2:2")) == "422"
    assert images.avif_chroma(_avif_bytes(Image.new("L", (32, 32), 128))) == "400"
    rgba = Image.new("RGBA", (32, 32), (100, 150, 200, 128))
    assert images.avif_chroma(_avif_bytes(rgba, subsampling="4:4:4")) == "444", "primary av1C read before alpha av1C"
    assert images.avif_chroma(_png_bytes(Image.new("RGB", (16, 16), (0, 0, 0)))) is None, "non-AVIF returns None"
    assert images.avif_chroma(b"not an avif") is None


@budget(load="pure")
def test_range_parsing_merges_touching_and_refuses_malformed_or_overlapping():
    assert strip_cut.resolve_ranges(strip_cut.parse_specs(["0:500", "500:1000"]), 3000) == [(0, 1000)], (
        "touching/adjacent ranges merge cleanly"
    )
    assert strip_cut.resolve_ranges(strip_cut.parse_specs(["head:300", "tail:400"]), 2000) == [
        (0, 300),
        (1600, 2000),
    ]
    for bad in ("head:0", "head:-5", "tail:0", "500:500", "600:400", "abc", "1:2:3", ""):
        with pytest.raises(workflow.Refused):
            strip_cut.parse_specs([bad])
    with pytest.raises(workflow.Refused):
        strip_cut.parse_specs([])
    with pytest.raises(workflow.Refused):
        strip_cut.resolve_ranges(strip_cut.parse_specs(["0:500", "400:900"]), 2000)
    with pytest.raises(workflow.Refused):
        strip_cut.resolve_ranges(strip_cut.parse_specs(["head:1200", "tail:1200"]), 2000)
    with pytest.raises(errors.CommandError):
        strip_cut.resolve_ranges(strip_cut.parse_specs(["0:2500"]), 2000)
    with pytest.raises(errors.CommandError):
        strip_cut.resolve_ranges(strip_cut.parse_specs(["head:2500"]), 2000)
    with pytest.raises(errors.CommandError):
        strip_cut.resolve_ranges(strip_cut.parse_specs(["tail:2500"]), 2000)


@budget(load="pure")
def test_guaranteed_edge_handles_pipeline_bulk_and_joined():
    # Non-joined pipeline: 2000 norm rows lost at width 800 -> shift_px = 1600 -> margin 4400
    pipe = db.row(origin="pipeline", strip_length=10000, joined_parts=None, previous=None, junk=2000.0)
    assert strip_cut.guaranteed_edge(pipe, width=800, height=6400, lib_strip_length=8000) == 4400
    # Non-joined bulk with junk==0 and previous None: full 6000 (even if validate populated strip_length)
    bulk_clean = db.row(origin="bulk", strip_length=8000, joined_parts=None, previous=None, junk=0.0)
    assert strip_cut.guaranteed_edge(bulk_clean, width=800, height=6400, lib_strip_length=8000) == strip_units.EDGE_PX
    # Non-joined bulk with junk > 0 or previous set: 0
    bulk_dirty = db.row(origin="bulk", strip_length=8000, joined_parts=None, previous=None, junk=500.0)
    assert strip_cut.guaranteed_edge(bulk_dirty, width=800, height=6400, lib_strip_length=8000) == 0
    bulk_prev = db.row(origin="bulk", strip_length=None, joined_parts=None, previous="retention/old.cbz", junk=0.0)
    assert strip_cut.guaranteed_edge(bulk_prev, width=800, height=6400, lib_strip_length=8000) == 0
    # Joined pipeline: 0
    joined = db.row(origin="pipeline", strip_length=10000, joined_parts=2, previous=None, junk=0.0)
    assert strip_cut.guaranteed_edge(joined, width=800, height=8000, lib_strip_length=10000) == 0


@budget(load="fs")
def test_copy_replacing_without_replace_is_byte_identical_and_rejects_conflicts(tmp_path):
    src = tmp_path / "src.cbz"
    ref, d1, d2 = tmp_path / "ref.cbz", tmp_path / "d1.cbz", tmp_path / "d2.cbz"
    pages = [
        ("001.png", _png_bytes(_textured_block(1, 60, 60))),
        ("002.png", _png_bytes(_textured_block(2, 60, 60))),
    ]
    src.write_bytes(_make_cbz(pages))
    xml = comicinfo.build({"Series": SERIES, "Number": "1", "PageCount": 2})
    archive.write(ref, [*pages, (archive.COMICINFO, xml)])
    rewrite.copy_replacing(src, d1, xml)
    rewrite.copy_replacing(src, d2, xml, replace=None)
    assert d1.read_bytes() == ref.read_bytes(), "copy_replacing without replace matches archive.write byte-for-byte"
    assert d2.read_bytes() == ref.read_bytes(), "replace=None matches archive.write byte-for-byte"
    with pytest.raises(ValueError, match="both omitted and replaced"):
        rewrite.copy_replacing(src, tmp_path / "bad1.cbz", xml, omit={"001.png"}, replace={"001.png": b"x"})
    with pytest.raises(ValueError, match="must not name"):
        rewrite.copy_replacing(src, tmp_path / "bad2.cbz", xml, replace={archive.COMICINFO: b"x"})
    with pytest.raises(ValueError, match="not found"):
        rewrite.copy_replacing(src, tmp_path / "bad3.cbz", xml, replace={"999.png": b"x"})


# ---------------------------------------------------------------- cuts, settle, restore


def _five_slice_strip(width: int = 200) -> list[tuple[str, bytes]]:
    """5 AVIF slices of 400 px each (total 2000 px): distinct textured blocks separated by white gaps."""
    return [
        ("001.avif", _avif_bytes(_strip_slice_im(width, [("block", 360, 11), ("gap", 40, 0)]))),
        ("002.avif", _avif_bytes(_strip_slice_im(width, [("block", 360, 12), ("gap", 40, 0)]))),
        ("003.avif", _avif_bytes(_strip_slice_im(width, [("block", 160, 13), ("gap", 40, 0), ("block", 200, 14)]))),
        ("004.avif", _avif_bytes(_strip_slice_im(width, [("gap", 40, 0), ("block", 360, 15)]))),
        ("005.avif", _avif_bytes(_strip_slice_im(width, [("gap", 40, 0), ("block", 360, 16)]))),
    ]


@budget(load="db", seconds=60)
def test_head_cut_dropping_two_slices_and_rebuilding_one_settles_updates_comicinfo_and_restores(world):
    """Head cut dropping 2 whole slices + rebuilding 1 settles as replace; untouched byte-identical; restore undoes."""
    row, _ = _seed_strip_file(world, _five_slice_strip())
    old_members = member_map(path_of(world, row))
    before_len = row["strip_length"]
    before_junk = row["junk"]

    # Cut 0:1000 -> omits 001.avif (0..400) and 002.avif (400..800), rebuilds 003.avif (800..1200 -> 1000..1200, h=200)
    lines = cut_run(world, row["id"], "head:1000", decide=False)
    assert any("dropping 2 slice(s)" in line and "re-encoding 1 slice(s)" in line for line in lines), lines
    assert file_row(world, row["id"])["pending_removed"] == [0, 1], "omitted archive indexes stored"
    assert file_row(world, row["id"])["pending_junk"] is None, "without --decide, pending_junk is None"
    assert file_row(world, row["id"])["carry_cover"] is True, "index 0 omitted -> carry_cover True"
    assert scratch_work_dirs(world) == [], "encoder work dir cleaned in finally"

    settled(world)
    after = file_row(world, row["id"])
    assert after["junk"] == before_junk, "without --decide, junk is unchanged"
    assert after["strip_length"] == before_len, "strip_length is unchanged"
    assert after["pages_out"] == 3, "pages_out drops 2 omitted slices"
    new_members = member_map(path_of(world, after))
    assert archive.archive_pages(new_members) == ["003.avif", "004.avif", "005.avif"]
    assert new_members["004.avif"] == old_members["004.avif"], "untouched 004.avif is byte-identical"
    assert new_members["005.avif"] == old_members["005.avif"], "untouched 005.avif is byte-identical"
    rebuilt_size = images.dimensions(new_members["003.avif"]) or images.open_image(new_members["003.avif"])[0].size
    assert rebuilt_size == (200, 200), "boundary slice 003.avif cropped to remaining 200 rows"
    assert images.detect(new_members["003.avif"]) == images.AVIF, "boundary slice re-encoded in its own AVIF format"

    xml = new_members[archive.COMICINFO]
    fields = comicinfo.read_all(xml)
    assert fields["PageCount"] == "3"
    entries = comicinfo.read_pages(xml)
    assert [e["Image"] for e in entries] == ["0", "1", "2"], "Page entries renumbered"
    assert entries[0]["ImageSize"] == str(len(new_members["003.avif"])), "rebuilt entry ImageSize updated"
    assert entries[0]["ImageWidth"] == "200", "rebuilt width updated"
    assert entries[0]["ImageHeight"] == "200", "rebuilt height updated"

    # Now restore puts old file and old junk back
    assert restore(world, row["id"]) == (1, [])
    settled(world)
    restored = file_row(world, row["id"])
    assert member_map(path_of(world, restored)) == old_members, "rewrite restore puts old file back byte for byte"
    assert restored["junk"] == before_junk, "rewrite restore puts old junk back"


@budget(load="db", seconds=60)
def test_head_cut_with_decide_grows_junk_by_guaranteed_blocks_and_restore_puts_old_junk_back(world):
    """With --decide, head cut grows junk by decided guaranteed-edge normalized rows; restore puts old junk back."""
    row, _ = _seed_strip_file(world, _five_slice_strip(width=200))
    # Blocks inside 0:1000: 0:360 (360px), 400:760 (360px), 800:960 (160px) -> total 880 px -> 880 * 1000 / 200 = 4400.0
    lines = cut_run(world, row["id"], "head:1000", decide=True)
    assert any("junk act " in line for line in lines), lines
    queued = file_row(world, row["id"])
    assert queued["pending_junk"] == pytest.approx(4400.0, abs=150.0), (
        f"expected ~4400 normalized junk rows, got {queued['pending_junk']}"
    )
    settled(world)
    after = file_row(world, row["id"])
    assert after["junk"] == pytest.approx(queued["pending_junk"]), "settle adds pending_junk to junk"
    assert after["strip_length"] == row["strip_length"], "strip_length unchanged"
    assert restore(world, row["id"]) == (1, [])
    settled(world)
    assert file_row(world, row["id"])["junk"] == 0.0, "restore puts old junk back"


@budget(load="db", seconds=60)
def test_tail_only_head_plus_tail_and_touching_ranges_merge_into_one_replace(world):
    """Tail-only cut, head+tail in 1 call, and touching ranges (0:200 200:400) each produce 1 replace cleanly."""
    # Case 1: tail-only cut
    row, _ = _seed_strip_file(world, _five_slice_strip())
    old = member_map(path_of(world, row))
    cut_run(world, row["id"], "tail:600")
    assert file_row(world, row["id"])["carry_cover"] is False, "tail cut does not touch index 0"
    settled(world)
    new = member_map(path_of(world, file_row(world, row["id"])))
    assert archive.archive_pages(new) == ["001.avif", "002.avif", "003.avif", "004.avif"]
    assert new["001.avif"] == old["001.avif"]
    assert new["002.avif"] == old["002.avif"]
    assert new["003.avif"] == old["003.avif"]
    assert (images.dimensions(new["004.avif"]) or images.open_image(new["004.avif"])[0].size) == (200, 200)

    # Case 2: head + tail + touching ranges on a fresh world-like file via restore first, then cut
    assert restore(world, row["id"]) == (1, [])
    settled(world)
    # 0:200 and 200:400 touch -> merge into 0:400 (drops 001.avif, decides block 0:360); plus tail:400 (drops 005.avif)
    lines = cut_run(world, row["id"], "0:200", "200:400", "tail:400", decide=True)
    assert any("0:400" in line and "1600:2000" in line for line in lines), lines
    assert file_row(world, row["id"])["pending_removed"] == [0, 4], "both head and tail in 1 replace"
    settled(world)
    after = file_row(world, row["id"])
    assert archive.archive_pages(member_map(path_of(world, after))) == ["002.avif", "003.avif", "004.avif"]
    # Both head block (0:360) and tail block (1640:2000) were decided (2 decisions in 1 act)
    assert len(world.rows("SELECT id FROM junk_decision")) == 2, "touching range merged so head block was wholly inside"
    assert len(world.rows("SELECT id FROM junk_act")) == 1, "1 act for head + tail"


@budget(load="db", seconds=60)
def test_interior_slice_cut_queues_empty_pending_removed_survives_crash_and_restores(world, monkeypatch):
    """A:B inside 1 slice queues pending_removed='{}', rebuilds only that slice, survives crash recovery & restores."""
    row, _ = _seed_strip_file(world, _five_slice_strip())
    old = member_map(path_of(world, row))
    # Cut 500:700 strictly inside slice 002.avif (rows 400..800 -> keeps native 0:100 + 300:400 = 200 px)
    cut_run(world, row["id"], "500:700")
    queued = file_row(world, row["id"])
    assert queued["pending_removed"] == [], "0 omitted slices stored as empty array '{}'"
    assert queued["carry_cover"] is False, "index 0 untouched"

    # Crash right after rename -> _staged_gone uses _restore_renamed (inode check) and settles cleanly
    crash_after(monkeypatch, rewrite.STEP_RENAMED, path_of(world, row).name)
    with pytest.raises(KeyboardInterrupt):
        world.run(export)
    monkeypatch.undo()
    world.run(export)
    scan(world)
    world.run(export)

    after = file_row(world, row["id"])
    assert after["pending_path"] is None, "settled after crash recovery"
    assert after["pending_removed"] is None, "pending_removed cleared on settle"
    assert after["previous_values"] is not None, "recorded as a replace"
    assert after["pages_out"] == 5, "all 5 slices still present"
    new = member_map(path_of(world, after))
    assert archive.archive_pages(new) == ["001.avif", "002.avif", "003.avif", "004.avif", "005.avif"]
    for untouched in ("001.avif", "003.avif", "004.avif", "005.avif"):
        assert new[untouched] == old[untouched], f"{untouched} untouched and byte-identical"
    assert (images.dimensions(new["002.avif"]) or images.open_image(new["002.avif"])[0].size) == (200, 200)

    # Restore puts old file back
    assert restore(world, row["id"]) == (1, [])
    settled(world)
    assert member_map(path_of(world, file_row(world, row["id"]))) == old


# ---------------------------------------------------------------- formats, chroma, encoder errors


@budget(load="db", seconds=60)
def test_png_boundary_slice_reencodes_lossless_preserving_gray_mark_colour(world):
    """A PNG boundary slice re-encodes lossless through oxipng, preserving colour on a gray-mark slice."""
    # Gray-mark PNG: 800x1100 gray background with 1 compact coloured badge (>= 5000 px^2, <= 1% tiles, <= 8% h)
    # 800x1000 cropped = 12500 tiles; 48x24 red box = 6x3 = 18 tiles; dilated by 3 = 96x72 = 6912 px^2 (7.2% <= 8% h)
    im = Image.new("RGB", (800, 1100), (220, 220, 220))
    for y in range(520, 544):
        for x in range(100, 148):
            im.putpixel((x, y), (220, 30, 30))
    # Verify our cropped half (rows 100..1100 -> 800x1000) classifies as gray-mark
    cropped_cls = images.page_class(
        np.asarray(im.crop((0, 100, 800, 1100))), images.COLOUR_BLOCK, images.TINT_P99, images.MARK_LIMITS
    )
    assert cropped_cls == images.GRAY_MARK, f"fixture must classify as gray-mark, got {cropped_cls}"

    members = [
        ("001.png", _png_bytes(im)),
        ("002.png", _png_bytes(_textured_block(2, 800, 600))),
    ]
    row, _ = _seed_strip_file(world, members)
    fake_convert.CALLS.clear()
    cut_run(world, row["id"], "head:100")
    assert any(name == "oxipng" for name, _ in fake_convert.CALLS), "PNG boundary slice goes through oxipng"
    settled(world)
    new = member_map(path_of(world, file_row(world, row["id"])))
    assert images.detect(new["001.png"]) == images.PNG
    rebuilt_im, _ = images.open_image(new["001.png"])
    assert rebuilt_im.size == (800, 1000)
    # Verify the red badge survived in colour (not stripped to grayscale)
    px = rebuilt_im.convert("RGB").getpixel((120, 430))
    assert px == (220, 30, 30), f"gray-mark colour must be preserved on lossless PNG re-encode, got {px}"


@budget(load="db", seconds=60)
def test_444_avif_boundary_slice_preserves_444_chroma(world):
    """A 444 AVIF colour boundary slice passes --yuv 444 to avifenc."""
    members = [
        ("001.avif", _avif_bytes(_textured_block(21, 200, 400), subsampling="4:4:4")),
        ("002.avif", _avif_bytes(_textured_block(22, 200, 400), subsampling="4:2:0")),
    ]
    row, _ = _seed_strip_file(world, members, cal_q=70)
    fake_convert.CALLS.clear()
    cut_run(world, row["id"], "head:100")
    avif_calls = [args for name, args in fake_convert.CALLS if name == "avifenc"]
    assert len(avif_calls) == 1, avif_calls
    yuv = avif_calls[0][avif_calls[0].index("--yuv") + 1]
    q = avif_calls[0][avif_calls[0].index("-q") + 1]
    assert yuv == "444", f"444 AVIF colour slice must preserve 444 chroma, got {yuv}"
    assert q == "70", f"must use series calibrated quality 70, got {q}"


@budget(load="db", seconds=60)
def test_avif_score_failure_after_q90_retry_raises_command_error_and_cleans_up(world):
    """AVIF failing SSIMULACRA2 after q90 retry fails fast with CommandError (no PNG fallback, cleaned up)."""
    row, _ = _seed_strip_file(world, _five_slice_strip())
    fake_convert.SCORE[0] = lambda _ref, _dec: 65.5
    with pytest.raises(errors.CommandError, match=r"001\.avif.*65\.5"):
        cut_run(world, row["id"], "head:100")
    assert file_row(world, row["id"])["pending_path"] is None, "nothing queued"
    assert staged_cuts(world) == [], "no staged CBZ left"
    assert scratch_work_dirs(world) == [], "encoder work dir cleaned in finally"


@budget(load="db", seconds=60)
def test_avif_failure_matches_slice_by_filename_when_earlier_slice_omitted_from_recs(world, monkeypatch):
    """When avif_pages omits an earlier slice from recs on stop_on_fail, error still names the failing slice."""
    row, _ = _seed_strip_file(world, _five_slice_strip())

    class _PartialFailEncoder:
        def avif_pages(self, tasks, *, stop_on_fail=False):
            del stop_on_fail
            assert len(tasks) == 2, f"expected 2 boundary AVIF tasks, got {len(tasks)}"
            second = Path(tasks[1]["src"]).name
            failed_rec = {"name": second, "score": 61.2, "q": 90, "ok": False}
            return [failed_rec], failed_rec

    @contextmanager
    def fake_enc(_cfg):
        yield _PartialFailEncoder()

    monkeypatch.setattr(convert, "encoder", fake_enc)
    # head:100 rebuilds 001.avif (task 0), tail:100 rebuilds 005.avif (task 1); task 1 fails alone in recs
    with pytest.raises(errors.CommandError, match=r"slice 4 \(005\.avif\).*61\.2"):
        cut_run(world, row["id"], "head:100", "tail:100")
    assert file_row(world, row["id"])["pending_path"] is None
    assert scratch_work_dirs(world) == []


@budget(load="db", seconds=60)
def test_unreadable_avif_chroma_raises_command_error(world, monkeypatch):
    """An AVIF boundary slice whose av1C chroma box cannot be read fails fast with CommandError."""
    row, _ = _seed_strip_file(world, _five_slice_strip())
    monkeypatch.setattr(images, "avif_chroma", lambda _data: None)
    with pytest.raises(errors.CommandError, match=r"001\.avif.*av1C"):
        cut_run(world, row["id"], "head:100")
    assert file_row(world, row["id"])["pending_path"] is None
    assert scratch_work_dirs(world) == []


@budget(load="db", seconds=60)
def test_tool_error_during_reencode_raises_command_error_and_cleans_up(world, monkeypatch):
    """A ToolError during boundary slice re-encoding raises CommandError and cleans up work dir and staging."""
    row, _ = _seed_strip_file(world, _five_slice_strip())

    def boom(*args, **kwargs):
        del kwargs
        raise tools.ToolError(1, list(args), b"", b"avifenc crashed")

    monkeypatch.setattr(tools, "run", boom)
    with pytest.raises(errors.CommandError, match="avifenc crashed"):
        cut_run(world, row["id"], "head:100")
    assert file_row(world, row["id"])["pending_path"] is None
    assert staged_cuts(world) == []
    assert scratch_work_dirs(world) == []


@budget(load="db", seconds=60)
@pytest.mark.parametrize("fmt", ["jpeg", "webp"], ids=["jpeg", "webp"])
def test_jpeg_or_webp_boundary_slice_raises_command_error(world, fmt):
    """Boundary slices in JPEG or WebP format are refused with CommandError naming slice and format."""
    im = _textured_block(31, 200, 400)
    raw = _jpeg_bytes(im) if fmt == "jpeg" else _webp_bytes(im)
    ext = ".jpg" if fmt == "jpeg" else ".webp"
    members = [
        (f"001{ext}", raw),
        ("002.avif", _avif_bytes(_textured_block(32, 200, 400))),
    ]
    row, _ = _seed_strip_file(world, members)
    with pytest.raises(errors.CommandError, match=rf"001{ext}.*{fmt.upper()}"):
        cut_run(world, row["id"], "head:100")
    assert file_row(world, row["id"])["pending_path"] is None
    assert staged_cuts(world) == []


# ---------------------------------------------------------------- cover & archive indexing & non-modal widths


@budget(load="db", seconds=60)
def test_cover_at_index_0_stays_untouched_archive_indexes_and_carry_cover_accurate(world):
    """With 000_cover.avif at index 0, cover stays untouched, archive indexes used, carry_cover False."""
    cover_bytes = _avif_bytes(_textured_block(99, 200, 300))
    members = [("000_cover.avif", cover_bytes), *_five_slice_strip()]
    row, kid = _seed_strip_file(world, members)
    read(world, kid, path_of(world, row).name, 4)  # read 4 of 6 pages

    # Cut head:500 -> drops content slice 0 (archive index 1 = 001.avif) and rebuilds archive index 2 (002.avif)
    cut_run(world, row["id"], "head:500")
    queued = file_row(world, row["id"])
    assert queued["pending_removed"] == [1], "archive index 1 (001.avif), not content index 0"
    assert queued["carry_cover"] is False, "000_cover.avif at index 0 is untouched -> carry_cover False"
    assert queued["carry_page_shift"] == -1, "archive index 1 < pages_read (4) -> shift -1"
    settled(world)

    after = file_row(world, row["id"])
    new = member_map(path_of(world, after))
    assert new["000_cover.avif"] == cover_bytes, "000_cover.avif untouched byte-for-byte"
    assert archive.archive_pages(new) == ["000_cover.avif", "002.avif", "003.avif", "004.avif", "005.avif"]
    entries = comicinfo.read_pages(new[archive.COMICINFO])
    assert [e["Image"] for e in entries] == ["0", "1", "2", "3", "4"]
    assert entries[0].get("Type") == "FrontCover", "cover entry stays at index 0"
    assert entries[1]["ImageHeight"] == "300", "rebuilt 002.avif now at index 1 has updated height"
    assert progress(world, kid)[path_of(world, after).name] == (3, 5), "progress shifted by -1"


@budget(load="db", seconds=60)
def test_cutting_index_0_content_slice_sets_carry_cover_true(world):
    """When archive index 0 is a content slice (no cover), rebuilding it sets carry_cover True."""
    row, _ = _seed_strip_file(world, _five_slice_strip())
    cut_run(world, row["id"], "head:100")
    queued = file_row(world, row["id"])
    assert queued["pending_removed"] == [], "001.avif rebuilt, not omitted"
    assert queued["carry_cover"] is True, "archive index 0 rebuilt -> carry_cover True"


@budget(load="db", seconds=60)
def test_non_modal_width_boundary_slice_crops_at_native_resolution(world):
    """A narrower slice (w=100, h=200 -> th=400 at modal w=200) crops at native width without resampling."""
    members = [
        ("001.avif", _avif_bytes(_textured_block(41, 100, 200))),  # th=400 at modal w=200
        ("002.avif", _avif_bytes(_textured_block(42, 200, 400))),  # modal w=200
        ("003.avif", _avif_bytes(_textured_block(43, 200, 400))),  # modal w=200
    ]
    row, _ = _seed_strip_file(world, members)
    cut_run(world, row["id"], "head:200")  # half of slice 001's 400 strip rows -> native rows 100..200 (100x100)
    settled(world)
    new = member_map(path_of(world, file_row(world, row["id"])))
    size = images.dimensions(new["001.avif"]) or images.open_image(new["001.avif"])[0].size
    assert size == (100, 100), f"cropped at native width 100 (not resampled to 200), got {size}"


# ---------------------------------------------------------------- --decide & judge & teaching


def _block_sig_at(path, start: int, end: int) -> str:
    layout = strip_cut.read_strip(path)
    sc = strip_cut.scan_edges(path, layout)
    for b in sc["blocks"]:
        if b["start"] == start and b["end"] == end:
            return b["sig"]
    msg = f"no edge block at {start}:{end} in {[(b['start'], b['end']) for b in sc['blocks']]}"
    raise AssertionError(msg)


@pytest.mark.skip(reason="ported in Phase 7")
@budget(load="db", seconds=60)
def test_decide_writes_block_decision_and_later_download_drops_matching_edge_block_at_junk(world):
    """End-to-end: --decide writes a block decision; a later download with the same card drops it at junk."""
    # Set up a bulk strip series with a Suwayomi manga and 1 confirmed pipeline file
    card = _textured_block(77, 200, 300)
    story1 = _textured_block(78, 200, 800)
    story2 = _textured_block(79, 200, 800)
    s1 = Image.new("RGB", (200, 1140), (255, 255, 255))
    s1.paste(card, (0, 0))
    s1.paste(story1, (0, 340))
    s2 = Image.new("RGB", (200, 840), (255, 255, 255))
    s2.paste(story2, (0, 40))

    row, _ = _seed_strip_file(world, [("001.avif", _avif_bytes(s1)), ("002.avif", _avif_bytes(s2))])
    lines = cut_run(world, row["id"], "head:340", decide=True)
    assert any("recorded block junk decision" in line for line in lines), lines
    ((act_id, cmd),) = world.rows("SELECT id, command FROM junk_act")
    assert cmd.startswith(f"rewrite cut-strip {row['id']}"), cmd
    assert any(f"junk act {act_id}: undo it with junk undo {act_id}" == line for line in lines), lines
    settled(world)

    # Link a Suwayomi manga to this series and download Chapter 2 carrying the same head card
    mid = world.manga(SERIES)
    with closing(db.connect(world.cfg)) as conn, db.transaction(conn):
        conn.execute(
            "INSERT INTO suwayomi_manga (manga_id, source_id, title, series_id) VALUES (%s, '1', %s, %s)",
            (mid, SERIES, row["series_id"]),
        )
    ch2_s1 = Image.new("RGB", (200, 1140), (255, 255, 255))
    ch2_s1.paste(card, (0, 0))
    ch2_s1.paste(_textured_block(88, 200, 800), (0, 340))
    ch2_s2 = Image.new("RGB", (200, 840), (255, 255, 255))
    ch2_s2.paste(_textured_block(89, 200, 800), (0, 40))
    ch2_cbz = _make_cbz(
        [("001.png", _png_bytes(ch2_s1)), ("002.png", _png_bytes(ch2_s2))],
        number="2",
        with_comicinfo=False,
    )
    world.download(mid, "Chapter 2", data=ch2_cbz)
    world.run(intake)
    world.run(process)
    ((edit_text,),) = world.rows(
        "SELECT e.edit FROM chapter_edit e JOIN chapter c ON c.id = e.chapter_id WHERE c.number = '2'"
    )
    removed = json.loads(edit_text)["strip_removed"]
    assert any(r["start"] == 0 and r["end"] == 300 and r["why"] == "match" for r in removed), (
        f"later download's matching head block must be dropped at junk, got {removed}"
    )


@pytest.mark.skip(reason="ported in Phase 7")
@budget(load="db", seconds=60)
def test_decide_settled_cut_lets_wider_later_download_replace_as_better(world):
    """After a --decide cut settles, a wider later download dropping the same card is judged Better."""
    # Width 200, total 2000 px (strip_length = 10000), head card 300 px (junk = 1500.0 norm rows > JUNK_ROWS=500)
    card = _textured_block(101, 200, 300)
    s1 = Image.new("RGB", (200, 1000), (255, 255, 255))
    s1.paste(card, (0, 0))
    s1.paste(_textured_block(102, 200, 660), (0, 340))
    s2 = Image.new("RGB", (200, 1000), (255, 255, 255))
    s2.paste(_textured_block(103, 200, 960), (0, 40))

    row, _ = _seed_strip_file(world, [("001.avif", _avif_bytes(s1)), ("002.avif", _avif_bytes(s2))])
    assert row["junk"] == 0.0
    assert row["median_page_width"] == 200
    cut_run(world, row["id"], "head:340", decide=True)
    settled(world)
    after_cut = file_row(world, row["id"])
    assert after_cut["junk"] == pytest.approx(1500.0, abs=50.0)

    mid = world.manga(SERIES)
    with closing(db.connect(world.cfg)) as conn, db.transaction(conn):
        conn.execute(
            "INSERT INTO suwayomi_manga (manga_id, source_id, title, series_id) VALUES (%s, '1', %s, %s)",
            (mid, SERIES, row["series_id"]),
        )
    # Wider later download: width 240 (+20% >= 10% WIDER), proportionally scaled (total 2400 px -> strip_length 10000)
    wider_card = card.resize((240, 360), Image.Resampling.LANCZOS)
    w_s1 = Image.new("RGB", (240, 1200), (255, 255, 255))
    w_s1.paste(wider_card, (0, 0))
    w_s1.paste(_textured_block(104, 240, 792), (0, 408))
    w_s2 = Image.new("RGB", (240, 1200), (255, 255, 255))
    w_s2.paste(_textured_block(105, 240, 1152), (0, 48))
    wider_cbz = _make_cbz(
        [("001.png", _png_bytes(w_s1)), ("002.png", _png_bytes(w_s2))],
        number="1",
        with_comicinfo=False,
    )
    world.download(mid, "Chapter 1", scanlator="BetterGrp", data=wider_cbz)
    through(world)
    replaced = file_row(world, row["id"])
    assert replaced["median_page_width"] == 240, "wider later download dropping the same card must be judged Better"


@pytest.mark.skip(reason="ported in Phase 7")
@budget(load="db", seconds=60)
def test_shifted_junk_gt_0_block_outside_download_edge_not_counted_and_same_width_copy_stays_duplicate(world):
    """On junk>0 file, block outside download [0,6000] adds 0 junk -> same-width copy stays Duplicate."""
    # Width 500, 6 slices of 2000 px = 12000 px tall (lib_strip_length = 24000).
    # Original download had 2000 px (4000 norm rows) head junk removed -> strip_length = 28000, junk = 4000.0.
    # shift_px = ceil(4000 * 500 / 1000) = 2000 -> guaranteed head <= 4000, tail >= 8000.
    # Library block at 4500..5100 (slice 2) sits inside library EDGE_PX (6000) but outside [0,4000] & [8000,12000].
    w = 500
    card = _textured_block(201, w, 600)
    s0 = _strip_slice_im(w, [("block", 1960, 210), ("gap", 40, 0)])
    s1 = _strip_slice_im(w, [("block", 1960, 211), ("gap", 40, 0)])
    s2 = Image.new("RGB", (w, 2000), (255, 255, 255))
    s2.paste(_textured_block(212, w, 460), (0, 0))
    s2.paste(card, (0, 500))  # library rows 4500..5100
    s2.paste(_textured_block(213, w, 860), (0, 1140))
    s3 = _strip_slice_im(w, [("gap", 40, 0), ("block", 1960, 214)])
    s4 = _strip_slice_im(w, [("gap", 40, 0), ("block", 1960, 215)])
    s5 = _strip_slice_im(w, [("gap", 40, 0), ("block", 1960, 216)])

    row, _ = _seed_strip_file(
        world,
        [(f"{i + 1:03d}.avif", _avif_bytes(im)) for i, im in enumerate((s0, s1, s2, s3, s4, s5))],
        junk=4000.0,
        strip_length=28000,
        bpp=24.0,
    )
    lines = cut_run(world, row["id"], "4500:5100", decide=True)
    not_counted = "not counted in this file's junk: not guaranteed inside the download's edge window"
    assert any(not_counted in ln for ln in lines), lines
    assert len(world.rows("SELECT id FROM junk_decision")) == 1, "block decision is still written"
    assert file_row(world, row["id"])["pending_junk"] is None, "non-guaranteed block adds 0 to pending_junk"
    settled(world)
    after = file_row(world, row["id"])
    assert after["junk"] == 4000.0, "published_file.junk stays 4000.0"

    # A same-width later download arrives with the original 2000 px head card (pre-decided) + the 4500..5100 card
    # (at download rows 6500..7100, outside download EDGE_PX=6000, so junk stage drops only the 2000 px head).
    mid = world.manga(SERIES)
    head_card = _textured_block(220, w, 1960)
    head_sig = images.sig_to_str(images.signature(head_card))
    put_decision(world, SERIES, ("block", head_sig), "junk", decider="human")
    with closing(db.connect(world.cfg)) as conn, db.transaction(conn):
        conn.execute(
            "INSERT INTO suwayomi_manga (manga_id, source_id, title, series_id) VALUES (%s, '1', %s, %s)",
            (mid, SERIES, row["series_id"]),
        )
    dl_head = Image.new("RGB", (w, 2000), (255, 255, 255))
    dl_head.paste(head_card, (0, 0))
    dl_members = [("000.png", _png_bytes(dl_head))] + [
        (f"{i + 1:03d}.png", _png_bytes(im)) for i, im in enumerate((s0, s1, s2, s3, s4, s5))
    ]
    dl_cbz = _make_cbz(
        dl_members,
        number="1",
        with_comicinfo=False,
    )
    world.download(mid, "Chapter 1", scanlator="SameWidth", data=dl_cbz)
    through(world)
    assert file_row(world, row["id"])["source_name"] == row["source_name"], "same-width later download stays Duplicate"
    ((stage, status, err),) = world.rows(
        "SELECT stage, status, last_error FROM chapter WHERE identity LIKE '%%samewidth%%'"
    )
    assert (stage, status) == ("junk", "done"), (stage, status, err)
    assert "a duplicate" in err, err


@pytest.mark.skip(reason="ported in Phase 7 (redecide on legacy junk_decision)")
@budget(load="db", seconds=60)
def test_decide_own_junk_already_decided_same_key_dedupe_and_ml_retire(world):
    """--decide handles own non-ml junk ('already decided'), same-key dedupe, and exact-key ml retirement."""
    # 3 blocks in 0:1200: block 0 (0:360) and block 1 (400:760) have the SAME image; block 2 (800:1160) has own junk
    same = _textured_block(51, 200, 360)
    b2 = _textured_block(52, 200, 360)
    s1 = Image.new("RGB", (200, 400), (255, 255, 255))
    s1.paste(same, (0, 0))
    s2 = Image.new("RGB", (200, 400), (255, 255, 255))
    s2.paste(same, (0, 0))
    s3 = Image.new("RGB", (200, 400), (255, 255, 255))
    s3.paste(b2, (0, 0))
    s4 = _strip_slice_im(200, [("block", 400, 53)])
    row, _ = _seed_strip_file(world, [(f"{i + 1:03d}.avif", _avif_bytes(im)) for i, im in enumerate((s1, s2, s3, s4))])
    sig_same = _block_sig_at(path_of(world, row), 0, 360)
    sig_b2 = _block_sig_at(path_of(world, row), 800, 1160)
    ml_id = put_decision(world, SERIES, ("block", sig_same), "junk", decider="ml")
    own_id = put_decision(world, SERIES, ("block", sig_b2), "junk", decider="human")

    lines = cut_run(world, row["id"], "head:1200", decide=True)
    assert any(f"retired ml decision {ml_id}" in ln for ln in lines), lines
    assert any("no second decision" in ln for ln in lines), lines
    assert any(f"already decided by decision {own_id}" in ln for ln in lines), lines
    ((act_id,),) = world.rows("SELECT id FROM junk_act WHERE command LIKE 'rewrite cut-strip%%'")
    rows = world.rows(
        "SELECT id, decider, retired_by, written_by FROM junk_decision WHERE series_key = %s ORDER BY id", SERIES
    )
    assert rows[0][0] == ml_id, "first row is ml"
    assert rows[0][2] == act_id, "ml row retired by act"
    assert rows[1][0] == own_id, "second row is own human"
    assert rows[1][2] is None, "own human row untouched"
    assert len(rows) == 3, "exactly 1 new row written"
    assert rows[2][1] == "human", "new row decider is human"
    assert rows[2][3] == act_id, "new row written by act"

    with closing(db.connect(world.cfg)) as conn:
        redecide.undo(conn, act_id, db.now(conn))
    after_undo = world.rows("SELECT id, retired_by FROM junk_decision WHERE series_key = %s ORDER BY id", SERIES)
    assert after_undo[0] == (ml_id, None), "junk undo restores ml"
    assert after_undo[2][1] is not None, "junk undo retires new row"


@budget(load="db", seconds=60)
@pytest.mark.parametrize(
    "case",
    [
        "series-block-keep",
        "series-probe-keep",
        "global-block-keep",
        "agreement-block-keep",
        "ml-over-global-keep",
        "ml-over-agreement-keep",
    ],
    ids=lambda x: x,
)
def test_decide_refuses_keeps_and_ml_over_keep_before_kavita_or_encode(world, monkeypatch, case):
    """Any keep (series/global/agreement, block/probe, or exposed by retiring ml) refuses before Kavita or encode."""
    row, _ = _seed_strip_file(world, _five_slice_strip())
    sig = _block_sig_at(path_of(world, row), 0, 360)
    if case == "series-block-keep":
        kid = put_decision(world, SERIES, ("block", sig), "keep", decider="human")
        want = f"decision {kid}"
    elif case == "series-probe-keep":
        kid = put_decision(world, SERIES, ("probe", sig), "keep", decider="human")
        want = f"decision {kid}"
    elif case == "global-block-keep":
        kid = put_decision(world, store.GLOBAL, ("block", sig), "keep", decider="human")
        want = f"decision {kid}"
    elif case == "agreement-block-keep":
        k1 = put_decision(world, "Other A", ("block", sig), "keep", decider="human")
        put_decision(world, "Other B", ("block", sig), "keep", decider="human")
        want = f"junk redecide {k1} junk --series {SERIES}"
    elif case == "ml-over-global-keep":
        put_decision(world, SERIES, ("block", sig), "junk", decider="ml")
        kid = put_decision(world, store.GLOBAL, ("block", sig), "keep", decider="human")
        want = f"decision {kid}"
    else:
        put_decision(world, SERIES, ("block", sig), "junk", decider="ml")
        k1 = put_decision(world, "Other A", ("block", sig), "keep", decider="human")
        put_decision(world, "Other B", ("block", sig), "keep", decider="human")
        want = f"junk redecide {k1} junk --series {SERIES}"

    acts_before = world.rows("SELECT id FROM junk_act")
    monkeypatch.setattr(world.kavita, "series_files", lambda _kid: pytest.fail("pre-check must stop before Kavita"))
    monkeypatch.setattr(rewrite, "copy_replacing", lambda *_a, **_kw: pytest.fail("pre-check must stop before copy"))
    fake_convert.CALLS.clear()
    with pytest.raises(errors.CommandError, match=want):
        cut_run(world, row["id"], "head:400", decide=True)
    assert fake_convert.CALLS == [], "pre-check stops before any encoding"
    assert file_row(world, row["id"])["pending_path"] is None
    assert world.rows("SELECT id FROM junk_act") == acts_before
    assert staged_cuts(world) == []


@budget(load="db", seconds=60)
def test_decide_hard_joined_partial_block_and_mid_strip_range_cut_with_no_act(world):
    """A partly covered block (hard-joined card) and a mid-strip range both cut cleanly with no act and explain why."""
    # Case 1: partly covered block (block is 0:360; cut only 0:200 -> hard-joined partial cover)
    row, _ = _seed_strip_file(world, _five_slice_strip())
    lines = cut_run(world, row["id"], "head:200", decide=True)
    assert any("partly covered" in ln and "no decision" in ln for ln in lines), lines
    assert not any("junk act" in ln for ln in lines), lines
    assert world.rows("SELECT id FROM junk_act") == []
    assert world.rows("SELECT id FROM junk_decision") == []
    assert file_row(world, row["id"])["pending_junk"] is None

    # Case 2: mid-strip range wholly outside 6000 px edge window (on a 14000 px strip, cut 6500:7500)
    w = 200
    tall_members = [
        (f"{i + 1:03d}.avif", _avif_bytes(_strip_slice_im(w, [("block", 1960, 300 + i), ("gap", 40, 0)])))
        for i in range(7)
    ]
    row2, _ = _seed_strip_file(world, tall_members, series="Tall Tower")
    lines2 = cut_run(world, row2["id"], "6500:7500", decide=True)
    assert any("outside the 6000 px edge window" in ln and "no decision" in ln for ln in lines2), lines2
    assert world.rows("SELECT id FROM junk_act") == []
    assert file_row(world, row2["id"])["pending_path"] is not None, "mid-strip range still queues the cut"
    assert file_row(world, row2["id"])["pending_junk"] is None


# ---------------------------------------------------------------- --dry-run & CLI preflight


@budget(load="db", seconds=60)
def test_dry_run_and_dry_run_decide_write_pngs_print_verdicts_exit_0_and_write_nothing(
    world, tmp_path, monkeypatch, capsys
):
    """--dry-run and --dry-run --decide (including keep-refused block) write PNGs, exit 0, and write nothing."""
    row, _ = _seed_strip_file(world, _five_slice_strip())
    sig0 = _block_sig_at(path_of(world, row), 0, 360)
    keep_id = put_decision(world, SERIES, ("block", sig0), "keep", decider="human")
    acts_before = world.rows("SELECT id FROM junk_act")

    # Pre-seed a stale file in the dry-run folder to confirm it gets cleared
    out_dir = config.abs_path(world.cfg["paths"]["scratch"]) / "cut-strip" / str(row["id"])
    out_dir.mkdir(parents=True, exist_ok=True)
    stale = out_dir / "stale.png"
    stale.write_bytes(b"old")

    code, out, _ = run_cli(world, tmp_path, monkeypatch, capsys, str(row["id"]), "head:800", "--dry-run", "--decide")
    assert code == 0, "--dry-run --decide exits 0 even with a keep refusal"
    assert not stale.exists(), "prior dry-run folder cleared"
    pngs = sorted(out_dir.glob("*.png"))
    assert len(pngs) == 1, f"1 PNG written for 1 merged range, got {pngs}"
    with Image.open(pngs[0]) as im:
        assert im.height > 0
        assert im.width > 0
    assert "kept:" in out, out
    assert f"decision {keep_id}" in out, out
    assert "would record a block junk decision" in out, out
    assert "drop 2 slice(s)" in out, out
    assert file_row(world, row["id"])["pending_path"] is None, "dry run queues nothing"
    assert world.rows("SELECT id FROM junk_act") == acts_before, "dry run writes no act"
    assert staged_cuts(world) == []


@budget(load="db", seconds=60)
def test_cli_preflight_skips_tools_on_dry_run_and_requires_fleet_version_on_decide(
    world, tmp_path, monkeypatch, capsys
):
    """--dry-run skips IMAGE_TOOLS/SCORER; --decide requires FLEET_VERSION."""
    row, _ = _seed_strip_file(world, _five_slice_strip())
    # Break tools.avifenc -> normal run exits 4, --dry-run exits 0
    world.cfg["tools"]["avifenc"] = str(tmp_path / "missing-avifenc")
    code, _, err = run_cli(world, tmp_path, monkeypatch, capsys, str(row["id"]), "head:200")
    assert code == 4, (code, err)
    assert "image tools" in err, err
    code, _, _ = run_cli(world, tmp_path, monkeypatch, capsys, str(row["id"]), "head:200", "--dry-run")
    assert code == 0, "--dry-run skips IMAGE_TOOLS and SCORER"

    # Drop fleet version -> --dry-run --decide exits 4, plain --dry-run still exits 0
    world.rows("DELETE FROM meta WHERE key = %s RETURNING key", fleet.META_KEY)
    code, _, err = run_cli(world, tmp_path, monkeypatch, capsys, str(row["id"]), "head:200", "--dry-run", "--decide")
    assert code == 4, (code, err)
    assert "fleet version" in err, err
    code, _, _ = run_cli(world, tmp_path, monkeypatch, capsys, str(row["id"]), "head:200", "--dry-run")
    assert code == 0


# ---------------------------------------------------------------- refusals


@budget(load="db", seconds=60)
def test_refusals_exit_codes_and_messages(world, tmp_path, monkeypatch, capsys):
    """Refusals: malformed/overlapping (exit 2), bounds, cover-only, all rows, Kavita mismatch, page layout (exit 1)."""
    row, _ = _seed_strip_file(world, _five_slice_strip())

    # Malformed & overlapping ranges -> exit 2 (Refused)
    for bad_args in (["head:0"], ["head:-5"], ["500:500"], ["600:400"], ["0:500", "400:900"]):
        code, _, _ = run_cli(world, tmp_path, monkeypatch, capsys, str(row["id"]), *bad_args)
        assert code == 2, f"{bad_args} must exit 2 (Refused), got {code}"

    # Range outside strip -> exit 1
    code, _, _ = run_cli(world, tmp_path, monkeypatch, capsys, str(row["id"]), "0:2500")
    assert code == 1, "range outside strip exits 1"

    # Ranges covering all content rows -> exit 1
    code, _, _ = run_cli(world, tmp_path, monkeypatch, capsys, str(row["id"]), "0:2000")
    assert code == 1, "ranges leaving 0 content rows exit 1"

    # Kavita page-count mismatch -> exit 1
    real_files = world.kavita.series_files
    monkeypatch.setattr(
        world.kavita, "series_files", lambda kid: [f | {"pages": f["pages"] + 1} for f in real_files(kid)]
    )
    code, _, err = run_cli(world, tmp_path, monkeypatch, capsys, str(row["id"]), "head:200")
    assert code == 1, (code, err)
    assert "let Kavita read it first" in err, err
    monkeypatch.setattr(world.kavita, "series_files", real_files)

    # Page-layout series -> exit 1
    world.rows("UPDATE series_conversion SET layout = 'pages' WHERE series_id = %s RETURNING 1", row["series_id"])
    code, _, err = run_cli(world, tmp_path, monkeypatch, capsys, str(row["id"]), "head:200")
    assert code == 1, (code, err)
    assert "not strip" in err, err
    world.rows("UPDATE series_conversion SET layout = 'strip' WHERE series_id = %s RETURNING 1", row["series_id"])

    # Cover-only strip -> exit 1
    cover_only = [("000_cover.avif", _avif_bytes(_textured_block(9, 200, 300)))]
    path_of(world, row).write_bytes(_make_cbz(cover_only))
    new_size = path_of(world, row).stat().st_size
    world.rows("UPDATE published_file SET size = %s WHERE id = %s RETURNING id", new_size, row["id"])
    code, _, err = run_cli(world, tmp_path, monkeypatch, capsys, str(row["id"]), "head:100")
    assert code == 1, (code, err)
    assert "no content" in err, err

    # retention_days == 0 -> exit 2
    world.cfg["export"]["retention_days"] = 0
    with pytest.raises(workflow.Refused):
        cut_run(world, row["id"], "head:100")


@budget(load="pure")
def test_non_modal_rounding_collapse_omits_slice_and_refuses_zero_remaining_content():
    """A tiny strip sliver that rounds to 0 native rows omits the slice (and refuses if no content remains)."""
    # Slice 0: w=50, h=50 -> th=200 at modal w=200 (4 strip rows per native row).
    # Keeping only rows 199..200 (1 strip row) maps to round(199*50/200)=50..50 -> 0 native rows -> omitted.
    s0 = strip_cut.ContentSlice(0, "001.avif", images.AVIF, 50, 50, 0, 200)
    s1 = strip_cut.ContentSlice(1, "002.avif", images.AVIF, 200, 200, 200, 200)
    layout = strip_cut.StripLayout(["001.avif", "002.avif"], [s0, s1], 200, 400, 2000, b"")
    plan = strip_cut.plan_slice_cuts(layout, [(0, 199)])
    assert plan.omitted == [s0], "rounding collapse to 0 native rows must omit slice 0 cleanly"
    assert plan.rebuilt == [], "collapsed slice is not rebuilt"
    assert plan.untouched == [s1], "other slice stays untouched"
    # If all remaining slices collapse to 0 native rows -> CommandError
    single = strip_cut.StripLayout(["001.avif"], [s0], 200, 200, 1000, b"")
    with pytest.raises(errors.CommandError, match="no content rows"):
        strip_cut.plan_slice_cuts(single, [(0, 199)])
    # If native-row rounding removes 0 rows across all slices -> CommandError
    with pytest.raises(errors.CommandError, match="not remove any native rows"):
        strip_cut.plan_slice_cuts(layout, [(0, 1)])


@budget(load="fs", seconds=2)
def test_scan_edges_on_long_strip_skips_middle_slices(tmp_path, monkeypatch):
    """On a strip taller than 2*(EDGE_PX+EDGE_PAD), scan_edges never decodes middle slices."""
    w = 100
    # 12 slices of 2000 px = 24000 px (> 2 * 8000 = 16000 px); 1 square block per slice keeps pHash fast
    slice_im = _strip_slice_im(w, [("gap", 40, 0), ("block", 100, 401), ("gap", 1860, 0)])
    raw = _png_bytes(slice_im)
    members = [(f"{i + 1:03d}.png", raw) for i in range(12)]
    cbz = tmp_path / "long.cbz"
    cbz.write_bytes(_make_cbz(members))
    layout = strip_cut.read_strip(cbz)
    read_names: list[str] = []
    real_read = zipfile.ZipFile.read

    def spy_read(self, name, pwd=None):
        read_names.append(name if isinstance(name, str) else name.filename)
        return real_read(self, name, pwd)

    monkeypatch.setattr(zipfile.ZipFile, "read", spy_read)
    sc = strip_cut.scan_edges(cbz, layout)
    assert "006.png" not in read_names, f"middle slice 006.png must never be read: {read_names}"
    assert "007.png" not in read_names, f"middle slice 007.png must never be read: {read_names}"
    assert any(b["where"] == "head" for b in sc["blocks"]), "head edge blocks scanned"
    assert any(b["where"] == "tail" for b in sc["blocks"]), "tail edge blocks scanned"
    assert sc["middle"] == [], "include_middle=False produces empty middle list"


@budget(load="db", seconds=60)
def test_decide_skips_short_and_unsignable_blocks_and_preserves_empty_pages_xml(world):
    """Short (<40 px) and unsignable blocks cut with no decision; empty <Pages> stays empty."""
    w = 200
    # Slice 1 (600 px): short block 20 px (0..20), gap 40 (20..60), unsignable 1-px vertical stripe 80 px (60..140),
    # gap 40 (140..180), story block 420 px (180..600)
    im = Image.new("RGB", (w, 600), (255, 255, 255))
    im.paste(_textured_block(61, w, 20), (0, 0))
    unsig_arr = np.full((80, w, 3), 80, dtype=np.uint8)
    unsig_arr[:, ::2] = 180
    im.paste(Image.fromarray(unsig_arr), (0, 60))
    im.paste(_textured_block(62, w, 420), (0, 180))

    row, _ = _seed_strip_file(
        world,
        [("001.png", _png_bytes(im)), ("002.png", _png_bytes(_textured_block(63, w, 600)))],
        with_pages_xml=False,
    )
    lines = cut_run(world, row["id"], "head:180", decide=True)
    assert any("under 40 px" in ln for ln in lines), lines
    assert any("unsignable (no key)" in ln for ln in lines), lines
    assert world.rows("SELECT id FROM junk_act") == [], "no act written when every block is non-decidable"
    assert file_row(world, row["id"])["pending_junk"] is None
    settled(world)
    xml = archive.read_comicinfo(path_of(world, file_row(world, row["id"])))
    assert xml is not None
    assert comicinfo.read_pages(xml) == [], "empty <Pages> stays empty"
    assert comicinfo.read_all(xml)["PageCount"] == "2"


@pytest.mark.skip(reason="ported in Phase 7")
@budget(load="db", seconds=60)
def test_bulk_file_decide_cut_grows_junk_and_wider_later_download_is_better(world):
    """On a bulk-origin strip file (pages_in=None, junk=0, previous=None), --decide grows junk -> wider copy Better."""
    card = _textured_block(101, 200, 300)
    s1 = Image.new("RGB", (200, 1000), (255, 255, 255))
    s1.paste(card, (0, 0))
    s1.paste(_textured_block(102, 200, 660), (0, 340))
    s2 = Image.new("RGB", (200, 1000), (255, 255, 255))
    s2.paste(_textured_block(103, 200, 960), (0, 40))

    row, _ = _seed_strip_file(
        world,
        [("001.avif", _avif_bytes(s1)), ("002.avif", _avif_bytes(s2))],
        origin="bulk",
        junk=0.0,
        strip_length=None,
    )
    assert row["origin"] == "bulk"
    assert row["pages_in"] is None
    assert row["previous"] is None
    cut_run(world, row["id"], "head:340", decide=True)
    settled(world)
    after_cut = file_row(world, row["id"])
    assert after_cut["junk"] == pytest.approx(1500.0, abs=50.0), "bulk junk grew by decided guaranteed-edge rows"

    mid = world.manga(SERIES)
    with closing(db.connect(world.cfg)) as conn, db.transaction(conn):
        conn.execute(
            "INSERT INTO suwayomi_manga (manga_id, source_id, title, series_id) VALUES (%s, '1', %s, %s)",
            (mid, SERIES, row["series_id"]),
        )
    wider_card = card.resize((240, 360), Image.Resampling.LANCZOS)
    w_s1 = Image.new("RGB", (240, 1200), (255, 255, 255))
    w_s1.paste(wider_card, (0, 0))
    w_s1.paste(_textured_block(174, 240, 792), (0, 408))
    w_s2 = Image.new("RGB", (240, 1200), (255, 255, 255))
    w_s2.paste(_textured_block(175, 240, 1152), (0, 48))
    wider_cbz = _make_cbz(
        [("001.png", _png_bytes(w_s1)), ("002.png", _png_bytes(w_s2))],
        number="1",
        with_comicinfo=False,
    )
    world.download(mid, "Chapter 1", scanlator="BetterBulk", data=wider_cbz)
    through(world)
    replaced = file_row(world, row["id"])
    assert replaced["median_page_width"] == 240, "wider later download dropping the card replaces bulk file as Better"


def _decided_folders(world) -> list[str]:
    decided_root = config.abs_path(world.cfg["paths"]["candidates"]) / candidates.DECIDED
    return sorted(p.name for p in decided_root.iterdir()) if decided_root.is_dir() else []


@budget(load="db", seconds=60)
def test_decide_writes_decided_images_with_ocr_text_and_strip_position(world, monkeypatch):
    """`cut-strip --decide` runs batched OCR on new blocks, writes decided images, and feeds train_junk_ml.prep_row."""
    card = _textured_block(201, 200, 300)
    s1 = Image.new("RGB", (200, 1000), (255, 255, 255))
    s1.paste(card, (0, 0))
    s1.paste(_textured_block(202, 200, 660), (0, 340))
    s2 = Image.new("RGB", (200, 1000), (255, 255, 255))
    s2.paste(_textured_block(203, 200, 960), (0, 40))
    row, _ = _seed_strip_file(world, [("001.avif", _avif_bytes(s1)), ("002.avif", _avif_bytes(s2))])

    seen_sizes: list[tuple[int, int]] = []

    def fake_ocr(ims, _dev, _workers):
        seen_sizes.extend(im.size for im in ims)
        return ["join our discord" for _ in ims]

    monkeypatch.setattr(ocr, "texts", fake_ocr)
    cut_run(world, row["id"], "head:340", decide=True)
    assert seen_sizes == [(200, 300)], "OCR must receive the exact new block crop"
    ((dec_id, folder_name),) = world.rows("SELECT id, images FROM junk_decision")
    assert isinstance(folder_name, str)
    assert folder_name
    decided_root = config.abs_path(world.cfg["paths"]["candidates"]) / candidates.DECIDED
    folder_path = decided_root / folder_name
    assert (folder_path / "unit.png").is_file()
    assert (folder_path / "context.png").is_file()
    info = candidates.read_info(folder_path)
    assert info == {
        "series": SERIES,
        "kind": "block",
        "reason": strip_cut.SOURCE,
        "text": "join our discord",
        "chapters": 1,
        "position": {"where": "head", "rows": [0, 300], "height": 2000},
        "removed": [],
        "cited": [],
    }
    prepped = train_junk_ml.prep_row(db.row(id=dec_id, images=folder_name), decided_root)
    assert prepped is not None
    assert prepped.unit.has_info is True
    assert prepped.unit.where == "head"
    assert prepped.unit.text == "join our discord"
    assert prepped.unit.rows == (0, 300)
    assert prepped.unit.chapters == 1
    assert ml_features.scorable("block", prepped.unit.rows[1] - prepped.unit.rows[0], rest=False) is True


@budget(load="db", seconds=60)
def test_decide_skips_ocr_and_decided_images_when_zero_new_blocks(world, monkeypatch):
    """When every cut block is already decided by own-series junk, OCR is skipped and 0 decided folders are written."""
    card = _textured_block(211, 200, 300)
    s1 = Image.new("RGB", (200, 1000), (255, 255, 255))
    s1.paste(card, (0, 0))
    s1.paste(_textured_block(212, 200, 660), (0, 340))
    s2 = Image.new("RGB", (200, 1000), (255, 255, 255))
    s2.paste(_textured_block(213, 200, 960), (0, 40))
    row, _ = _seed_strip_file(world, [("001.avif", _avif_bytes(s1)), ("002.avif", _avif_bytes(s2))])
    sig = _block_sig_at(path_of(world, row), 0, 300)
    put_decision(world, SERIES, ("block", sig), "junk", decider="human")

    def boom(*_a, **_kw):
        msg = "OCR must not run when 0 blocks are new"
        raise AssertionError(msg)

    monkeypatch.setattr(ocr, "texts", boom)
    cut_run(world, row["id"], "head:340", decide=True)
    assert _decided_folders(world) == []


@budget(load="db", seconds=60)
def test_decide_maps_ocr_error_to_command_error_with_no_staged_files(world, monkeypatch):
    """`ocr.OcrError` becomes `errors.CommandError` naming the block rows, leaving no staged CBZ or decided folders."""
    card = _textured_block(221, 200, 300)
    s1 = Image.new("RGB", (200, 1000), (255, 255, 255))
    s1.paste(card, (0, 0))
    s1.paste(_textured_block(222, 200, 660), (0, 340))
    s2 = Image.new("RGB", (200, 1000), (255, 255, 255))
    s2.paste(_textured_block(223, 200, 960), (0, 40))
    row, _ = _seed_strip_file(world, [("001.avif", _avif_bytes(s1)), ("002.avif", _avif_bytes(s2))])

    def fail_ocr(*_a, **_kw):
        raise ocr.OcrError(0, RuntimeError("engine boom"))

    monkeypatch.setattr(ocr, "texts", fail_ocr)
    with pytest.raises(errors.CommandError, match=r"OCR of strip rows 0-300 failed: RuntimeError: engine boom"):
        cut_run(world, row["id"], "head:340", decide=True)
    assert _decided_folders(world) == []
    assert staged_cuts(world) == []
    assert file_row(world, row["id"])["pending_path"] is None


@budget(load="db", seconds=60)
def test_decide_rolls_back_decided_folders_on_transaction_failure(world, monkeypatch):
    """An in-transaction file change rolls back the DB, staged CBZ, and pre-staged decided folders."""
    card = _textured_block(231, 200, 300)
    s1 = Image.new("RGB", (200, 1000), (255, 255, 255))
    s1.paste(card, (0, 0))
    s1.paste(_textured_block(232, 200, 660), (0, 340))
    s2 = Image.new("RGB", (200, 1000), (255, 255, 255))
    s2.paste(_textured_block(233, 200, 960), (0, 40))
    row, _ = _seed_strip_file(world, [("001.avif", _avif_bytes(s1)), ("002.avif", _avif_bytes(s2))])
    real_copy = rewrite.copy_replacing

    def copy_then_change(source, dest, xml, **kwargs):
        size = real_copy(source, dest, xml, **kwargs)
        assert _decided_folders(world), "decided folder must exist before failure tests rollback"
        world.rows("UPDATE published_file SET size = size + 1 WHERE id = %s RETURNING id", row["id"])
        return size

    monkeypatch.setattr(rewrite, "copy_replacing", copy_then_change)
    with pytest.raises(errors.CommandError, match="changed since it was read"):
        cut_run(world, row["id"], "head:340", decide=True)
    assert _decided_folders(world) == []
    assert staged_cuts(world) == []
    assert file_row(world, row["id"])["pending_path"] is None


@budget(load="db", seconds=60)
def test_decide_dry_run_skips_ocr_and_writes_no_decided_images(world, monkeypatch):
    """`rewrite cut-strip --dry-run --decide` never calls OCR and writes nothing under `decided/`."""
    card = _textured_block(241, 200, 300)
    s1 = Image.new("RGB", (200, 1000), (255, 255, 255))
    s1.paste(card, (0, 0))
    s1.paste(_textured_block(242, 200, 660), (0, 340))
    s2 = Image.new("RGB", (200, 1000), (255, 255, 255))
    s2.paste(_textured_block(243, 200, 960), (0, 40))
    row, _ = _seed_strip_file(world, [("001.avif", _avif_bytes(s1)), ("002.avif", _avif_bytes(s2))])

    def boom(*_a, **_kw):
        msg = "dry-run must not run OCR"
        raise AssertionError(msg)

    monkeypatch.setattr(ocr, "texts", boom)
    with closing(db.connect(world.cfg)) as conn:
        strip_cut.preview(world.cfg, conn, row["id"], ["head:340"], decide=True)
    assert _decided_folders(world) == []


@budget(load="db", seconds=60)
def test_decide_runs_ocr_only_on_new_blocks_when_mixed_with_decided(world, monkeypatch):
    """Cutting 1 decided head block and 1 new tail block runs OCR and saves images for the new block only."""
    head_card = _textured_block(251, 200, 300)
    tail_card = _textured_block(252, 200, 360)
    s1 = Image.new("RGB", (200, 1000), (255, 255, 255))
    s1.paste(head_card, (0, 0))
    s1.paste(_textured_block(253, 200, 660), (0, 340))
    s2 = Image.new("RGB", (200, 1000), (255, 255, 255))
    s2.paste(_textured_block(254, 200, 560), (0, 40))
    s2.paste(tail_card, (0, 640))
    row, _ = _seed_strip_file(world, [("001.avif", _avif_bytes(s1)), ("002.avif", _avif_bytes(s2))])
    head_sig = _block_sig_at(path_of(world, row), 0, 300)
    put_decision(world, SERIES, ("block", head_sig), "junk", decider="human")

    seen_sizes: list[tuple[int, int]] = []

    def fake_ocr(ims, _dev, _workers):
        seen_sizes.extend(im.size for im in ims)
        return ["tail credit" for _ in ims]

    monkeypatch.setattr(ocr, "texts", fake_ocr)
    cut_run(world, row["id"], "head:340", "tail:400", decide=True)
    assert seen_sizes == [(200, 360)], (
        "OCR must receive only the new tail block crop, not the already-decided head block"
    )
    ((folder_name,),) = world.rows("SELECT images FROM junk_decision WHERE source = %s", strip_cut.SOURCE)
    assert _decided_folders(world) == [folder_name]
    decided_root = config.abs_path(world.cfg["paths"]["candidates"]) / candidates.DECIDED
    info = candidates.read_info(decided_root / folder_name)
    assert info["text"] == "tail credit"
    assert info.get("position") == {"where": "tail", "rows": [1640, 2000], "height": 2000}


@budget(load="db", seconds=30)
def test_mixed_preview_writes_the_ruled_png_on_a_config_with_no_secret(world, tmp_path, capsys):
    """`junk mixed-preview` runs on Claude's child config (kavita.api_key null) and writes the preview, nothing else."""
    row, _ = _seed_strip_file(world, _five_slice_strip())
    child = review_run.child_config(world.cfg)
    assert child["kavita"]["api_key"] is None, "the child config holds no Kavita key"
    acts_before = world.rows("SELECT id FROM junk_act")
    path = str(config_file(tmp_path, child))
    code = cli.main(["--config", path, "junk", "mixed-preview", str(row["id"]), "cut-strip", "120:300"])
    out = capsys.readouterr().out
    assert code == 0, out
    pngs = sorted((config.abs_path(world.cfg["paths"]["scratch"]) / "cut-strip" / str(row["id"])).glob("*.png"))
    assert len(pngs) == 1, f"1 ruled PNG for 1 range, got {pngs}"
    assert str(pngs[0]) in out, "its path is printed"
    assert file_row(world, row["id"])["pending_path"] is None, "a preview queues nothing"
    assert world.rows("SELECT id FROM junk_act") == acts_before, "a preview writes no act"
