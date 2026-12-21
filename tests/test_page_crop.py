"""Page band crops (SPEC "Retroactive updates", page band crops): bands cropped off pages of a published page file."""

import io
import json
import zipfile
from contextlib import closing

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
    names,
    page_crop,
    rewrite,
    workflow,
)
from manga_pipeline.junk import candidates, chapter_scan, ocr, page_units, redecide, review_run, store
from scripts import train_junk_ml

from tests.builders import add_series, config_file
from tests.test_page_removal import put_decision
from tests.test_rebuilds import file_row
from tests.test_restore import restore
from tests.test_rewrites import scan
from tests.timing import budget
from tests.world import LIBRARY_ID, World

SERIES = "Banded Tales"


@pytest.fixture
def world(tmp_path, monkeypatch):
    monkeypatch.setattr(ocr, "texts", lambda ims, _dev, _workers: [""] * len(ims))
    return World(tmp_path)


def _textured(seed: int, width: int, height: int, *, gray: bool = False) -> Image.Image:
    rng = np.random.default_rng(seed)
    if gray:
        vals = rng.integers(30, 215, (height, width), dtype=np.uint8)
        return Image.fromarray(vals, "L")
    arr = rng.integers(30, 215, (height, width, 3), dtype=np.uint8)
    return Image.fromarray(arr, "RGB")


def _encode(im: Image.Image, fmt: str, **kwargs) -> bytes:
    buf = io.BytesIO()
    im.save(buf, fmt, **kwargs)
    return buf.getvalue()


def _avif(im: Image.Image) -> bytes:
    return _encode(im, "AVIF", quality=85, speed=10)


def _png(im: Image.Image) -> bytes:
    return _encode(im, "PNG")


def _jpeg(im: Image.Image) -> bytes:
    return _encode(im, "JPEG", quality=92)


def _webp_lossy(im: Image.Image) -> bytes:
    return _encode(im, "WEBP", quality=85)


def _webp_lossless(im: Image.Image) -> bytes:
    return _encode(im, "WEBP", lossless=True)


def _animated_webp() -> bytes:
    f1, f2 = _textured(1, 200, 300), _textured(2, 200, 300)
    buf = io.BytesIO()
    f1.save(buf, "WEBP", save_all=True, append_images=[f2], duration=100, loop=0)
    return buf.getvalue()


def _banded_page(
    size: tuple[int, int] = (400, 560),
    *,
    top_band: tuple[int, int, int] | None = None,
    bottom_band: tuple[int, int, int] | None = None,
    art_seed: int = 10,
    gray: bool = False,
) -> Image.Image:
    """Build a page image with optional top/bottom credit bands separated by white gutters.

    Each band tuple is `(band_height, gutter_height, seed)`.
    """
    width, art_h = size
    parts: list[tuple[str, int, int]] = []
    if top_band is not None:
        bh, gh, seed = top_band
        parts.extend([("band", bh, seed), ("gap", gh, 0)])
    parts.append(("art", art_h, art_seed))
    if bottom_band is not None:
        bh, gh, seed = bottom_band
        parts.extend([("gap", gh, 0), ("band", bh, seed)])
    total_h = sum(h for _, h, _ in parts)
    mode = "L" if gray else "RGB"
    bg: int | tuple[int, int, int] = 255 if gray else (255, 255, 255)
    out = Image.new(mode, (width, total_h), bg)
    y = 0
    for kind, h, seed in parts:
        if kind in ("art", "band"):
            out.paste(_textured(seed, width, h, gray=gray), (0, y))
        y += h
    return out


def _make_cbz(
    members: list[tuple[str, bytes]],
    *,
    series: str = SERIES,
    number: str = "1",
    with_pages_xml: bool = True,
) -> bytes:
    page_names = archive.archive_pages([n for n, _ in members])
    by_name = dict(members)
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
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:
        for n, d in [*members, (archive.COMICINFO, xml)]:
            z.writestr(n, d)
    return buf.getvalue()


def _seed_page_file(world: World, members: list[tuple[str, bytes]], **opts) -> tuple[db.Row, int]:
    """Create a confirmed page-layout published_file in `world` listed by Kavita; return `(row, kavita_series_id)`."""
    series: str = opts.pop("series", SERIES)
    origin: str = opts.pop("origin", "pipeline")
    layout: str = opts.pop("layout", "pages")
    page_aspect: list[float] | None = opts.pop("page_aspect", [1.4])
    junk: float | None = opts.pop("junk", 0.0)
    cal_q: int = opts.pop("cal_q", 75)
    with_pages_xml: bool = opts.pop("with_pages_xml", True)
    assert not opts, f"unexpected _seed_page_file options: {sorted(opts)}"

    folder = series
    file_name = "Ch.1.cbz"
    cbz_path = world.library / folder / file_name
    cbz_path.parent.mkdir(parents=True, exist_ok=True)
    raw_cbz = _make_cbz(members, series=series, with_pages_xml=with_pages_xml)
    cbz_path.write_bytes(raw_cbz)
    kid = world.kavita.add_series(series, folder, LIBRARY_ID)
    world.kavita.scan_library(LIBRARY_ID)
    world.kavita.run_scans()

    page_names = archive.archive_pages([n for n, _ in members])
    ident = names.identity(names.parse("Ch.1"))
    aspect_json = None if page_aspect is None else json.dumps(page_aspect)

    with closing(db.connect(world.cfg)) as conn:
        sid = add_series(conn, series)
        with db.transaction(conn):
            conn.execute(
                """UPDATE series SET kavita_series_id = %s, kavita_library_id = %s, rules_key = %s,
                    comicinfo_series = %s, folder = %s, baseline_at = %s WHERE id = %s""",
                (kid, LIBRARY_ID, series, series, f"library/{folder}", db.now(conn), sid),
            )
            conn.execute(
                "INSERT INTO series_conversion (series_id, layout, page_aspect, origin) VALUES (%s, %s, %s, 'record')",
                (sid, layout, aspect_json),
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
                    median_page_width, junk, bpp, comicinfo_series, comicinfo_number,
                    comicinfo_title, origin, source, source_name, kind, cover_state)
                VALUES (%s, %s, %s, 'confirmed', %s, %s, %s, 400, %s, 1.5, %s, '1',
                    'Chapter 1', %s, 'Src', 'Ch.1', 'main', %s)
                RETURNING id""",
                (
                    sid,
                    f"library/{folder}/{file_name}",
                    ident,
                    len(raw_cbz),
                    len(page_names),
                    len(page_names),
                    junk,
                    series,
                    origin,
                    "volume:1" if any(archive.is_cover_name(n) for n in page_names) else "none",
                ),
            )[0]
    return file_row(world, fid), kid


def crop_run(world: World, file_id: int, *specs: str, decide: bool = False) -> list[str]:
    with closing(db.connect(world.cfg)) as conn:
        return page_crop.run(world.context(conn, "export"), file_id, list(specs), decide=decide)


def crop_preview(world: World, file_id: int, *specs: str, decide: bool = False) -> list[str]:
    with closing(db.connect(world.cfg)) as conn:
        return page_crop.preview(world.cfg, conn, file_id, list(specs), decide=decide)


def settled(world: World) -> None:
    world.run(export)
    scan(world)
    world.run(export)


def path_of(world: World, row: db.Row):
    return config.to_local(world.cfg, row["library_path"])


def member_map(path) -> dict[str, bytes]:
    with zipfile.ZipFile(path) as z:
        return {n: z.read(n) for n in z.namelist()}


def staged_crops(world: World) -> list[str]:
    return sorted(p.name for p in config.abs_path(world.cfg["paths"]["staging"]).glob("crop-page-*"))


def run_cli(world: World, tmp_path, monkeypatch, capsys, *argv: str):
    monkeypatch.setattr(workflow, "context", lambda _cfg, conn, part: world.context(conn, part))
    cfg_path = str(config_file(tmp_path, world.cfg))
    code = cli.main(["--config", cfg_path, "rewrite", "crop-page", *argv])
    cap = capsys.readouterr()
    return code, cap.out, cap.err


# ---------------------------------------------------------------- pure helpers


@budget(load="pure")
def test_parse_specs_accepts_valid_and_refuses_malformed_or_duplicate():
    """parse_specs parses PAGE:top|bottom:ROW and raises Refused on bad syntax, non-positive row, or duplicate side."""
    parsed = page_crop.parse_specs(["0:top:120", "0:bottom:600", "2:bottom:580"])
    assert [(s.page, s.where, s.at) for s in parsed] == [(0, "top", 120), (0, "bottom", 600), (2, "bottom", 580)]

    for bad in ("", "0:top", "0:left:100", "-1:top:100", "0:top:0", "0:top:-5", "a:top:100", "0:top:100:extra"):
        with pytest.raises(workflow.Refused):
            page_crop.parse_specs([bad])
    with pytest.raises(workflow.Refused):
        page_crop.parse_specs([])
    with pytest.raises(workflow.Refused, match="twice"):
        page_crop.parse_specs(["1:bottom:500", "1:bottom:510"])


@budget(load="pure", seconds=1.0)
def test_same_band_gutter_matches_interior_row_of_band_edge_cut_and_rejects_other_gutter():
    """same_band_gutter matches an interior gutter row against find_band's band-edge cut, and rejects other gutters."""
    # Width 200, shape 1.4 -> page_h = 280.
    # Art 256 px, gutter 256..274 (just ABOVE naive=280 -> band_edge cut!), band 274..344,
    # second gutter 344..360, second band 360..410.
    im = Image.new("RGB", (200, 410), (255, 255, 255))
    im.paste(_textured(1, 200, 256), (0, 0))
    im.paste(_textured(2, 200, 70), (0, 274))
    im.paste(_textured(3, 200, 50), (0, 360))

    found = page_units.find_band(im, 1.4, "bottom")
    assert found is not None, "find_band must find bottom gap band"
    assert found["how"] == "gap", found
    # Interior of gutter 256..274 is row 265 -> same gutter as find_band
    assert page_units.same_band_gutter(im, 1.4, page_units.BandOffer("bottom", 265)) is True
    # Interior of second gutter 344..360 is row 352 -> different gutter
    assert page_units.same_band_gutter(im, 1.4, page_units.BandOffer("bottom", 352)) is False
    # Not taller than shape -> False
    short = _textured(4, 200, 280)
    assert page_units.same_band_gutter(short, 1.4, page_units.BandOffer("bottom", 250)) is False


# ---------------------------------------------------------------- core crop, settle, restore


@budget(load="db", seconds=60)
def test_bottom_band_cropped_off_avif_page_settles_updates_comicinfo_and_restores(world):
    """Cropping 1 AVIF bottom band settles as a replace, leaves other pages byte-identical, and restores."""
    normal = _textured(1, 400, 560)
    banded = _banded_page((400, 560), bottom_band=(140, 30, 2), art_seed=3)  # total h = 730, gutter 560..590
    members = [("001.avif", _avif(normal)), ("002.avif", _avif(banded)), ("003.avif", _avif(_textured(4, 400, 560)))]
    row, _ = _seed_page_file(world, members)
    old_members = member_map(path_of(world, row))

    lines = crop_run(world, row["id"], "1:bottom:575")
    assert any("002.avif" in ln and "bottom" in ln for ln in lines), lines
    queued = file_row(world, row["id"])
    assert queued["pending_removed"] == [], "0 omitted pages stored as '{}'"
    assert queued["pending_junk"] is None, "band crop never changes junk"
    assert queued["carry_cover"] is False, "page 1 cropped (not page 0) -> carry_cover False"

    settled(world)
    after = file_row(world, row["id"])
    assert after["junk"] == 0.0, "junk unchanged"
    assert after["pages_out"] == 3, "page count unchanged"
    new_members = member_map(path_of(world, after))
    assert new_members["001.avif"] == old_members["001.avif"], "untouched 001.avif byte-identical"
    assert new_members["003.avif"] == old_members["003.avif"], "untouched 003.avif byte-identical"
    assert images.detect(new_members["002.avif"]) == images.AVIF
    cropped_size = images.dimensions(new_members["002.avif"]) or images.open_image(new_members["002.avif"])[0].size
    assert cropped_size[0] == 400
    assert 555 <= cropped_size[1] <= 595, f"expected ~575 px after crop, got {cropped_size}"

    xml = new_members[archive.COMICINFO]
    assert comicinfo.read_all(xml)["PageCount"] == "3"
    entries = comicinfo.read_pages(xml)
    assert entries[1]["ImageSize"] == str(len(new_members["002.avif"]))
    assert entries[1]["ImageWidth"] == "400"
    assert entries[1]["ImageHeight"] == str(cropped_size[1])

    # Restore puts old file back byte-for-byte
    assert restore(world, row["id"]) == (1, [])
    settled(world)
    assert member_map(path_of(world, file_row(world, row["id"]))) == old_members


@budget(load="db", seconds=60)
def test_two_pages_and_both_sides_in_one_call_and_carry_cover_and_crossing_refusal(world):
    """2 pages + both sides of 1 page give 1 replace; page 0 sets carry_cover; crossing bands refused."""
    p0 = _banded_page((400, 560), top_band=(120, 30, 11), bottom_band=(120, 30, 12), art_seed=13)
    # p0: top band 0..120, gutter 120..150, art 150..710, gutter 710..740, bottom band 740..860
    p1 = _banded_page((400, 560), bottom_band=(120, 30, 14), art_seed=15)  # gutter 560..590
    members = [("001.avif", _avif(p0)), ("002.avif", _avif(p1))]
    row, _ = _seed_page_file(world, members)

    # Crossing bands (top at bottom gutter 725, bottom at top gutter 135) -> CommandError
    with pytest.raises(errors.CommandError, match=r"leave fewer than"):
        crop_run(world, row["id"], "0:top:725", "0:bottom:135")
    assert file_row(world, row["id"])["pending_path"] is None

    # Valid multi-page + both sides in 1 call -> 1 replace, carry_cover True (page 0 cropped)
    crop_run(world, row["id"], "0:top:135", "0:bottom:725", "1:bottom:575")
    queued = file_row(world, row["id"])
    assert queued["carry_cover"] is True, "page 0 cropped -> carry_cover True"
    settled(world)
    new_members = member_map(path_of(world, file_row(world, row["id"])))
    s0 = images.dimensions(new_members["001.avif"]) or images.open_image(new_members["001.avif"])[0].size
    s1 = images.dimensions(new_members["002.avif"]) or images.open_image(new_members["002.avif"])[0].size
    assert 560 <= s0[1] <= 620, f"p0 cropped top & bottom to ~590 px, got {s0}"
    assert 555 <= s1[1] <= 595, f"p1 cropped bottom to ~575 px, got {s1}"


# ---------------------------------------------------------------- page formats


@budget(load="db", seconds=60)
def test_jpeg_grayscale_stays_1_channel_and_webp_lossy_and_lossless_crop_and_settle(world):
    """Grayscale JPEG stays 1-channel 'L'; lossy WebP & lossless WebP crop & settle cleanly."""
    p_jpg = _banded_page((400, 560), bottom_band=(120, 30, 21), art_seed=22, gray=True)
    p_wlossy = _banded_page((400, 560), bottom_band=(120, 30, 23), art_seed=24)
    p_wll = _banded_page((400, 560), bottom_band=(120, 30, 25), art_seed=26)
    members = [
        ("001.jpg", _jpeg(p_jpg)),
        ("002.webp", _webp_lossy(p_wlossy)),
        ("003.webp", _webp_lossless(p_wll)),
    ]
    row, _ = _seed_page_file(world, members)
    crop_run(world, row["id"], "0:bottom:575", "1:bottom:575", "2:bottom:575")
    settled(world)
    new = member_map(path_of(world, file_row(world, row["id"])))

    assert images.detect(new["001.jpg"]) == images.JPEG
    with Image.open(io.BytesIO(new["001.jpg"])) as im_j:
        assert im_j.mode == "L", f"grayscale JPEG must stay 1-channel L, got {im_j.mode}"
        assert im_j.size == (400, 575)

    assert images.detect(new["002.webp"]) == images.WEBP_LOSSY
    im_wl, _ = images.open_image(new["002.webp"])
    assert im_wl.size == (400, 575)

    assert images.detect(new["003.webp"]) == images.WEBP_LOSSLESS
    im_ll, _ = images.open_image(new["003.webp"])
    assert im_ll.size == (400, 575)
    assert np.array_equal(np.asarray(im_ll.convert("RGB")), np.asarray(p_wll.crop((0, 0, 400, 575)))), (
        "lossless WebP crop must be pixel-exact"
    )


@budget(load="db", seconds=60)
@pytest.mark.parametrize("kind", ["gif", "animated-webp"], ids=["gif", "animated-webp"])
def test_disallowed_format_refused_before_kavita_and_copy(world, monkeypatch, kind):
    """GIF and animated WebP are refused before Kavita and copy with the message from rebuild_encode."""
    if kind == "gif":
        raw = _encode(_banded_page((400, 560), bottom_band=(120, 30, 31), art_seed=32), "GIF")
        name, expect = "001.gif", "GIF"
    else:
        raw = _animated_webp()
        name, expect = "001.webp", "WEBP_ANIMATED"
    members = [(name, raw), ("002.avif", _avif(_textured(33, 400, 560)))]
    row, _ = _seed_page_file(world, members)
    monkeypatch.setattr(world.kavita, "series_files", lambda _kid: pytest.fail("must refuse format before Kavita"))
    monkeypatch.setattr(rewrite, "copy_replacing", lambda *_a, **_kw: pytest.fail("must refuse format before copy"))
    with pytest.raises(errors.CommandError, match=rf"page 0 \({name}\).*{expect}"):
        crop_run(world, row["id"], "0:bottom:100")
    assert file_row(world, row["id"])["pending_path"] is None
    assert staged_crops(world) == []


# ---------------------------------------------------------------- --decide & end-to-end teaching


@budget(load="db", seconds=60)
def test_decide_writes_band_decision_and_later_download_crops_band_at_junk(world, tmp_path):
    """--decide records 1 band decision; a later download tall page with that band crops it in scan_pages + decide."""
    normal = _textured(41, 400, 560)
    banded = _banded_page((400, 560), bottom_band=(140, 30, 42), art_seed=43)
    members = [("001.avif", _avif(normal)), ("002.avif", _avif(banded)), ("003.avif", _avif(_textured(44, 400, 560)))]
    row, _ = _seed_page_file(world, members)

    lines = crop_run(world, row["id"], "1:bottom:575", decide=True)
    assert any("recorded band junk decision" in ln for ln in lines), lines
    ((act_id, cmd),) = world.rows("SELECT id, command FROM junk_act")
    assert cmd.startswith(f"rewrite crop-page {row['id']}"), cmd
    assert any(f"junk act {act_id}: undo it with junk undo {act_id}" == ln for ln in lines), lines
    ((kind, verdict, decider, source, imgs),) = world.rows(
        "SELECT kind, verdict, decider, source, images FROM junk_decision"
    )
    assert (kind, verdict, decider, source) == ("band", "junk", "human", page_crop.SOURCE)
    assert isinstance(imgs, str), "band decision must record its decided image folder"
    assert imgs, "band decision folder name must be non-empty"
    decided_root = config.abs_path(world.cfg["paths"]["candidates"]) / candidates.DECIDED
    folder_path = decided_root / imgs
    assert (folder_path / "unit.png").is_file()
    assert (folder_path / "context.png").is_file()
    expected_band = page_units.find_band(banded, 1.4, "bottom")
    assert expected_band is not None
    info = candidates.read_info(folder_path)
    assert info == {
        "series": SERIES,
        "kind": "band",
        "reason": page_crop.SOURCE,
        "text": "",
        "chapters": 1,
        "position": {"page": 1, "where": "bottom", "box": list(expected_band["box"])},
        "removed": [],
        "cited": [],
    }
    ((dec_id,),) = world.rows("SELECT id FROM junk_decision")
    prepped = train_junk_ml.prep_row(db.row(id=dec_id, images=imgs), decided_root)
    assert prepped is not None
    assert prepped.unit.has_info is True
    assert prepped.unit.where == "bottom"
    assert prepped.unit.text == ""
    bx0, by0, bx1, by1 = expected_band["box"]
    assert (prepped.unit.pix.width, prepped.unit.pix.height) == (bx1 - bx0, by1 - by0)
    assert world.rows("SELECT chapter_id FROM junk_offer") == [], "no junk_offer written"

    # End-to-end: a later download carrying a tall page with the same bottom credit band
    dl_dir = tmp_path / "dl_ch2"
    dl_dir.mkdir()
    dl_pages = [
        _textured(45, 400, 560),
        _banded_page((400, 560), bottom_band=(140, 30, 42), art_seed=46),  # same credit band seed=42
        _textured(47, 400, 560),
    ]
    paths = []
    names_ = []
    sizes = []
    for i, im in enumerate(dl_pages):
        p = dl_dir / f"{i + 1:03d}.png"
        im.save(p, "PNG")
        paths.append(p)
        names_.append(p.name)
        sizes.append(im.size)

    with closing(db.connect(world.cfg)) as conn:
        aspects, _ = chapter_scan.page_aspects(conn, row["series_id"], sizes)
        sc = chapter_scan.scan_pages(chapter_scan.Extracted(paths, names_, sizes), [False, False, False], aspects, {})
        decisions = store.Decisions(conn, SERIES)
        res = page_units.decide(sc, lambda k, text: decisions.decide(k, store.parse_key(k, text)))
    assert len(res["edit"]["bands"]) == 1, f"expected band cropped on later download, got {res['edit']}"
    assert res["edit"]["bands"][0]["page"] == 1
    assert res["edit"]["bands"][0]["box"][3] < 730


@budget(load="db", seconds=60)
def test_decide_matches_band_edge_gutter_at_different_interior_row_and_records_find_band_key(world):
    """A band-edge gutter where images.matches is False still matches via same_band_gutter and records find_band key."""
    # Width 800, shape 1.4 -> page_h = 1120. Gutter 1040..1110 sits above naive=1120 (band_edge cut!), with 3 soft
    # border rows at 1110..1113 so find_band tightens cut to 1113 while offered_band at interior 1080 keeps coarse run.
    rng = np.random.default_rng(51)
    im = Image.new("RGB", (800, 1180), (255, 255, 255))
    im.paste(Image.fromarray(rng.integers(30, 215, (1040, 800, 3), dtype=np.uint8)), (0, 0))
    im.paste(Image.new("RGB", (800, 3), (180, 180, 180)), (0, 1110))
    im.paste(Image.fromarray(rng.integers(30, 150, (67, 800, 3), dtype=np.uint8)), (0, 1113))
    members = [("001.avif", _avif(_textured(50, 800, 1120))), ("002.png", _png(im))]
    row, _ = _seed_page_file(world, members)
    expected_found = page_units.find_band(im, 1.4, "bottom")
    offered = page_units.offered_band(im, page_units.BandOffer("bottom", 1080))
    assert expected_found is not None
    assert expected_found["how"] == "gap"
    assert offered is not None
    assert offered["how"] == "gap"
    assert not images.matches(images.sig_from_str(expected_found["sig"]), images.sig_from_str(offered["sig"])), (
        "fixture must prove images.matches alone fails on this band_edge cut"
    )

    lines = crop_run(world, row["id"], "1:bottom:1080", decide=True)
    assert any("recorded band junk decision" in ln for ln in lines), lines
    ((stored_key,),) = world.rows("SELECT key FROM junk_decision")
    assert stored_key == expected_found["sig"], "must record find_band's key"


@budget(load="db", seconds=60)
def test_decide_non_tall_page_null_page_aspect_and_different_cut_location(world):
    """Non-tall page & cut-elsewhere crop with no decision; NULL page_aspect computes shape from file headers."""
    # Case 1: Page NOT taller than series shape (400x560 with shape 1.4) -> cropped, no decision, explains why
    not_tall = _banded_page((400, 400), bottom_band=(130, 30, 61), art_seed=62)  # total 560 -> h/w == 1.40
    row1, _ = _seed_page_file(
        world,
        [("001.png", _png(_textured(60, 400, 560))), ("002.png", _png(not_tall))],
        series="Flat Aspect",
    )
    lines1 = crop_run(world, row1["id"], "1:bottom:415", decide=True)
    assert any("not taller than series shape" in ln and "no decision" in ln for ln in lines1), lines1
    assert world.rows("SELECT id FROM junk_act") == []
    assert file_row(world, row1["id"])["pending_path"] is not None, "crop still queued"

    # Case 2: NULL series_conversion.page_aspect -> computed from file's content page headers (3 normal + 1 tall)
    tall = _banded_page((400, 560), bottom_band=(140, 30, 63), art_seed=64)
    row2, _ = _seed_page_file(
        world,
        [
            ("001.png", _png(_textured(65, 400, 560))),
            ("002.png", _png(_textured(66, 400, 560))),
            ("003.png", _png(_textured(67, 400, 560))),
            ("004.png", _png(tall)),
        ],
        series="Null Aspect",
        page_aspect=None,
    )
    lines2 = crop_run(world, row2["id"], "3:bottom:575", decide=True)
    assert any("recorded band junk decision" in ln for ln in lines2), lines2
    assert len(world.rows("SELECT id FROM junk_decision WHERE series_key = 'Null Aspect'")) == 1

    # Case 3: Tall page with 2 gutters; find_band cuts at gutter 1 (560..590), person names gutter 2 (710..740)
    two_gutters = Image.new("RGB", (400, 860), (255, 255, 255))
    two_gutters.paste(_textured(68, 400, 560), (0, 0))
    two_gutters.paste(_textured(69, 400, 120), (0, 590))
    two_gutters.paste(_textured(70, 400, 120), (0, 740))
    row3, _ = _seed_page_file(
        world,
        [("001.png", _png(_textured(71, 400, 560))), ("002.png", _png(two_gutters))],
        series="Two Gutters",
    )
    lines3 = crop_run(world, row3["id"], "1:bottom:725", decide=True)
    assert any("stage scan would cut it elsewhere" in ln and "no decision" in ln for ln in lines3), lines3
    assert world.rows("SELECT id FROM junk_decision WHERE series_key = 'Two Gutters'") == []
    assert file_row(world, row3["id"])["pending_path"] is not None, "crop still queued"


@budget(load="db", seconds=60)
@pytest.mark.parametrize(
    "case",
    [
        "series-band-keep",
        "own-block-keep",
        "own-probe-keep",
        "global-band-keep",
        "agreement-band-keep",
        "ml-over-own-block-keep",
    ],
    ids=lambda x: x,
)
def test_decide_refuses_keeps_and_ml_over_own_block_keep_before_kavita_or_copy(world, monkeypatch, case):
    """Series/block/probe/global/agreement keeps and ml shadowing own block keep each refuse before Kavita & copy."""
    banded = _banded_page((400, 560), bottom_band=(140, 30, 81), art_seed=82)
    row, _ = _seed_page_file(world, [("001.png", _png(_textured(80, 400, 560))), ("002.png", _png(banded))])
    found = page_units.find_band(banded, 1.4, "bottom")
    assert found is not None
    sig = found["sig"]

    if case == "series-band-keep":
        kid = put_decision(world, SERIES, ("band", sig), "keep", decider="human")
        want = f"decision {kid}"
    elif case == "own-block-keep":
        kid = put_decision(world, SERIES, ("block", sig), "keep", decider="human")
        want = f"decision {kid}"
    elif case == "own-probe-keep":
        kid = put_decision(world, SERIES, ("probe", sig), "keep", decider="human")
        want = f"decision {kid}"
    elif case == "global-band-keep":
        kid = put_decision(world, store.GLOBAL, ("band", sig), "keep", decider="human")
        want = f"decision {kid}"
    elif case == "agreement-band-keep":
        k1 = put_decision(world, "Other A", ("band", sig), "keep", decider="human")
        put_decision(world, "Other B", ("band", sig), "keep", decider="human")
        want = f"junk redecide {k1} junk --series {SERIES}"
    else:
        put_decision(world, SERIES, ("band", sig), "junk", decider="ml")
        kid = put_decision(world, SERIES, ("block", sig), "keep", decider="human")
        want = f"decision {kid}"

    acts_before = world.rows("SELECT id FROM junk_act")
    monkeypatch.setattr(world.kavita, "series_files", lambda _kid: pytest.fail("pre-check must stop before Kavita"))
    monkeypatch.setattr(rewrite, "copy_replacing", lambda *_a, **_kw: pytest.fail("pre-check must stop before copy"))
    with pytest.raises(errors.CommandError, match=want):
        crop_run(world, row["id"], "1:bottom:575", decide=True)
    assert file_row(world, row["id"])["pending_path"] is None
    assert world.rows("SELECT id FROM junk_act") == acts_before
    assert staged_crops(world) == []


@pytest.mark.skip(reason="ported in Phase 7 (redecide on legacy junk_decision)")
@budget(load="db", seconds=60)
def test_decide_retires_ml_dedupes_same_key_skips_own_junk_and_undo_restores_ml(world):
    """Own ml band row retired, same-key deduped, own human junk skipped ('already decided'), undo restores ml."""
    b1 = _banded_page((400, 560), bottom_band=(140, 30, 91), art_seed=92)
    b2 = _banded_page((400, 560), bottom_band=(140, 30, 91), art_seed=93)  # same credit band seed=91
    b3 = _banded_page((400, 560), bottom_band=(140, 30, 94), art_seed=95)  # already decided by own human junk
    row, _ = _seed_page_file(world, [("001.png", _png(b1)), ("002.png", _png(b2)), ("003.png", _png(b3))])
    found1 = page_units.find_band(b1, 1.4, "bottom")
    found3 = page_units.find_band(b3, 1.4, "bottom")
    assert found1 is not None
    assert found3 is not None
    ml_id = put_decision(world, SERIES, ("band", found1["sig"]), "junk", decider="ml")
    own_id = put_decision(world, SERIES, ("band", found3["sig"]), "junk", decider="human")

    lines = crop_run(world, row["id"], "0:bottom:575", "1:bottom:575", "2:bottom:575", decide=True)
    assert any(f"retired ml decision {ml_id}" in ln for ln in lines), lines
    assert any("no second decision" in ln for ln in lines), lines
    assert any(f"already decided by decision {own_id}" in ln for ln in lines), lines
    ((act_id,),) = world.rows("SELECT id FROM junk_act WHERE command LIKE 'rewrite crop-page%%'")
    rows = world.rows("SELECT id, decider, retired_by, written_by FROM junk_decision ORDER BY id")
    assert rows[0][:3] == (ml_id, "ml", act_id), "ml row retired by crop-page act"
    assert rows[1][:3] == (own_id, "human", None), "own human junk row untouched"
    assert len(rows) == 3
    assert rows[2][1] == "human"
    assert rows[2][3] == act_id

    with closing(db.connect(world.cfg)) as conn:
        redecide.undo(conn, act_id, db.now(conn))
    after_undo = world.rows("SELECT id, retired_by FROM junk_decision ORDER BY id")
    assert after_undo[0] == (ml_id, None), "junk undo restores retired ml row"
    assert after_undo[2][1] is not None, "junk undo retires new human row"


# ---------------------------------------------------------------- --dry-run, no-band & refusals


@budget(load="db", seconds=60)
def test_no_band_refuses_with_cut_points_and_dry_run_draws_ruled_png_and_exits_0(world, tmp_path, monkeypatch, capsys):
    """Row with no gutter/seam refuses with cut_points on run; --dry-run still draws ruled PNG and exits 0."""
    banded = _banded_page((400, 560), bottom_band=(140, 30, 101), art_seed=102)  # gutter at 560..590
    row, _ = _seed_page_file(world, [("001.png", _png(banded))])

    # Row 250 is mid-art (no gutter or seam within reach ~22 px)
    with pytest.raises(errors.CommandError) as exc:
        crop_run(world, row["id"], "0:bottom:250")
    msg = str(exc.value)
    assert "no band near row 250" in msg, msg
    assert "gutters (rows):" in msg, msg
    assert "seams (row, score):" in msg, msg

    # --dry-run on the same missed row still writes ruled PNG with cut_points and exits 0
    out_dir = config.abs_path(world.cfg["paths"]["scratch"]) / "crop-page" / str(row["id"])
    code, out, _ = run_cli(world, tmp_path, monkeypatch, capsys, str(row["id"]), "0:bottom:250", "--dry-run")
    assert code == 0, "--dry-run on missed row exits 0 so the person can inspect cut_points"
    assert "no band near row 250" in out, out
    assert "gutters (rows):" in out, out
    pngs = sorted(out_dir.glob("*.png"))
    assert len(pngs) == 1, f"expected 1 ruled PNG written, got {pngs}"
    assert file_row(world, row["id"])["pending_path"] is None


@budget(load="db", seconds=60)
def test_dry_run_decide_clears_stale_pngs_prints_verdicts_and_preflight_gates(world, tmp_path, monkeypatch, capsys):
    """--dry-run --decide clears old PNGs, prints keeps/verdicts, writes nothing; preflight gates tools & fleet."""
    b0 = _banded_page((400, 560), bottom_band=(140, 30, 111), art_seed=112)
    b1 = _banded_page((400, 560), bottom_band=(140, 30, 113), art_seed=114)
    row, _ = _seed_page_file(world, [("001.png", _png(b0)), ("002.png", _png(b1))])
    f0 = page_units.find_band(b0, 1.4, "bottom")
    assert f0 is not None
    keep_id = put_decision(world, SERIES, ("band", f0["sig"]), "keep", decider="human")
    acts_before = world.rows("SELECT id FROM junk_act")

    out_dir = config.abs_path(world.cfg["paths"]["scratch"]) / "crop-page" / str(row["id"])
    out_dir.mkdir(parents=True, exist_ok=True)
    stale = out_dir / "stale.png"
    stale.write_bytes(b"old")

    code, out, _ = run_cli(
        world, tmp_path, monkeypatch, capsys, str(row["id"]), "0:bottom:575", "1:bottom:575", "--dry-run", "--decide"
    )
    assert code == 0, "--dry-run --decide exits 0 even with keep refusal"
    assert not stale.exists(), "stale dry-run PNG cleared"
    assert len(sorted(out_dir.glob("*.png"))) == 2
    assert f"decision {keep_id}" in out, out
    assert "kept:" in out, out
    assert "would record a band junk decision" in out, out
    assert file_row(world, row["id"])["pending_path"] is None
    assert world.rows("SELECT id FROM junk_act") == acts_before

    # Preflight: broken avifenc stops normal run (exit 4), skipped by --dry-run (exit 0)
    world.cfg["tools"]["avifenc"] = str(tmp_path / "missing-avifenc")
    code, _, err = run_cli(world, tmp_path, monkeypatch, capsys, str(row["id"]), "1:bottom:575")
    assert code == 4, (code, err)
    assert "image tools" in err, err
    code, _, _ = run_cli(world, tmp_path, monkeypatch, capsys, str(row["id"]), "1:bottom:575", "--dry-run")
    assert code == 0

    # Preflight: missing fleet version stops --dry-run --decide (exit 4), plain --dry-run still exits 0
    world.rows("DELETE FROM meta WHERE key = %s RETURNING key", fleet.META_KEY)
    code, _, err = run_cli(
        world, tmp_path, monkeypatch, capsys, str(row["id"]), "1:bottom:575", "--dry-run", "--decide"
    )
    assert code == 4, (code, err)
    assert "fleet version" in err, err
    code, _, _ = run_cli(world, tmp_path, monkeypatch, capsys, str(row["id"]), "1:bottom:575", "--dry-run")
    assert code == 0


@budget(load="db", seconds=60)
def test_refusals_cover_out_of_range_layout_kavita_and_retention_zero(world, tmp_path, monkeypatch, capsys):
    """Cover page, out-of-range index, Kavita mismatch, strip layout exit 1; bad specs & retention 0 exit 2."""
    cover = _avif(_textured(120, 400, 560))
    banded = _banded_page((400, 560), bottom_band=(140, 30, 121), art_seed=122)
    row, _ = _seed_page_file(world, [("000_cover.avif", cover), ("001.avif", _avif(banded))])

    # Malformed / duplicate -> exit 2
    for bad in (["0:left:100"], ["1:bottom:0"], ["1:bottom:575", "1:bottom:580"]):
        code, _, _ = run_cli(world, tmp_path, monkeypatch, capsys, str(row["id"]), *bad)
        assert code == 2, f"{bad} must exit 2, got {code}"

    # Cover page -> exit 1
    code, _, err = run_cli(world, tmp_path, monkeypatch, capsys, str(row["id"]), "0:bottom:100")
    assert code == 1, (code, err)
    assert "cover" in err, err

    # Out of range -> exit 1
    code, _, err = run_cli(world, tmp_path, monkeypatch, capsys, str(row["id"]), "5:bottom:100")
    assert code == 1, (code, err)
    assert "outside" in err, err

    # Kavita page-count mismatch -> exit 1
    real_files = world.kavita.series_files
    monkeypatch.setattr(
        world.kavita, "series_files", lambda kid: [f | {"pages": f["pages"] + 1} for f in real_files(kid)]
    )
    code, _, err = run_cli(world, tmp_path, monkeypatch, capsys, str(row["id"]), "1:bottom:575")
    assert code == 1, (code, err)
    assert "let Kavita read it first" in err, err
    monkeypatch.setattr(world.kavita, "series_files", real_files)

    # Strip-layout series -> exit 1
    world.rows("UPDATE series_conversion SET layout = 'strip' WHERE series_id = %s RETURNING 1", row["series_id"])
    code, _, err = run_cli(world, tmp_path, monkeypatch, capsys, str(row["id"]), "1:bottom:575")
    assert code == 1, (code, err)
    assert "not pages" in err, err
    world.rows("UPDATE series_conversion SET layout = 'pages' WHERE series_id = %s RETURNING 1", row["series_id"])

    # retention_days == 0 -> exit 2
    world.cfg["export"]["retention_days"] = 0
    with pytest.raises(workflow.Refused):
        crop_run(world, row["id"], "1:bottom:575")


@budget(load="db", seconds=60)
def test_non_crossing_top_and_bottom_leaving_under_band_min_px_is_refused(world):
    """Non-crossing top+bottom bands leaving 0 < remaining < band_min_px (14 px) are refused with CommandError."""
    # Top band 0..130, gutter 130..152, thin art 152..162 (10 px), gutter 162..184, bottom band 184..314.
    im = Image.new("RGB", (400, 314), (255, 255, 255))
    im.paste(_textured(131, 400, 130), (0, 0))
    im.paste(_textured(132, 400, 10), (0, 152))
    im.paste(_textured(133, 400, 130), (0, 184))
    top_b = page_units.offered_band(im, page_units.BandOffer("top", 150))
    bot_b = page_units.offered_band(im, page_units.BandOffer("bottom", 164))
    assert top_b is not None
    assert bot_b is not None
    remaining = bot_b["cut"] - top_b["cut"]
    assert 0 < remaining < page_units.BAND["band_min_px"], f"expected 0 < remaining < 16, got {remaining}"

    row, _ = _seed_page_file(world, [("001.png", _png(im))])
    with pytest.raises(errors.CommandError, match=rf"leave fewer than {page_units.BAND['band_min_px']} rows"):
        crop_run(world, row["id"], "0:top:150", "0:bottom:164")
    assert file_row(world, row["id"])["pending_path"] is None
    assert staged_crops(world) == []


@budget(load="db", seconds=60)
@pytest.mark.parametrize("case", ["concurrent-keep", "concurrent-file-change"], ids=lambda x: x)
def test_in_transaction_refusal_unlinks_staged_and_writes_nothing(world, monkeypatch, case):
    """A concurrent keep or file change between pre-check and _queue_crop rolls back and unlinks the staged CBZ."""
    banded = _banded_page((400, 560), bottom_band=(140, 30, 141), art_seed=142)
    row, _ = _seed_page_file(world, [("001.png", _png(_textured(140, 400, 560))), ("002.png", _png(banded))])
    found = page_units.find_band(banded, 1.4, "bottom")
    assert found is not None
    real_copy = rewrite.copy_replacing

    decided_root = config.abs_path(world.cfg["paths"]["candidates"]) / candidates.DECIDED

    def copy_then_race(source, dest, xml, **kwargs):
        size = real_copy(source, dest, xml, **kwargs)
        assert dest.exists(), "staged CBZ must exist before in-transaction refusal tests cleanup"
        assert decided_root.is_dir(), "decided folder must exist before in-transaction refusal tests rollback"
        assert len(list(decided_root.iterdir())) == 1, "1 pre-staged band folder must exist before rollback"
        if case == "concurrent-keep":
            put_decision(world, SERIES, ("band", found["sig"]), "keep", decider="human")
        else:
            world.rows("UPDATE published_file SET size = size + 1 WHERE id = %s RETURNING id", row["id"])
        return size

    monkeypatch.setattr(rewrite, "copy_replacing", copy_then_race)
    want = "kept:" if case == "concurrent-keep" else "changed since it was read"
    with pytest.raises(errors.CommandError, match=want):
        crop_run(world, row["id"], "1:bottom:575", decide=True)
    assert staged_crops(world) == [], "staged CBZ must be unlinked on in-transaction refusal"
    assert not decided_root.is_dir() or list(decided_root.iterdir()) == [], "decided folder must be rolled back"
    assert file_row(world, row["id"])["pending_path"] is None, "nothing queued"
    assert world.rows("SELECT id FROM junk_act WHERE command LIKE 'rewrite crop-page%%'") == [], "no crop-page act"


@budget(load="db", seconds=60)
def test_crop_without_pages_xml_leaves_pages_absent_and_updates_metadata(world):
    """Cropping a file whose ComicInfo.xml has no <Pages> element succeeds and keeps <Pages> absent."""
    normal = _textured(150, 400, 560)
    banded = _banded_page((400, 560), bottom_band=(140, 30, 151), art_seed=152)
    row, _ = _seed_page_file(
        world,
        [("001.avif", _avif(normal)), ("002.avif", _avif(banded))],
        with_pages_xml=False,
    )
    old_members = member_map(path_of(world, row))
    crop_run(world, row["id"], "1:bottom:575")
    settled(world)
    new_members = member_map(path_of(world, file_row(world, row["id"])))
    assert new_members["001.avif"] == old_members["001.avif"], "untouched member byte-identical"
    xml = new_members[archive.COMICINFO]
    assert comicinfo.read_pages(xml) == [], "empty <Pages> stays absent"
    fields = comicinfo.read_all(xml)
    assert fields["PageCount"] == "2"
    assert fields["Series"] == SERIES


@budget(load="db", seconds=60)
def test_decide_on_adjacent_banded_pages_writes_both_decided_folders(world):
    """Cropping bands on adjacent pages (0 and 1) builds context.png for both and writes 2 distinct decided folders."""
    b0 = _banded_page((400, 560), bottom_band=(140, 30, 160), art_seed=161)
    b1 = _banded_page((400, 560), bottom_band=(140, 30, 162), art_seed=163)
    row, _ = _seed_page_file(
        world, [("001.png", _png(b0)), ("002.png", _png(b1)), ("003.png", _png(_textured(164, 400, 560)))]
    )
    crop_run(world, row["id"], "0:bottom:575", "1:bottom:575", decide=True)
    imgs = [r[0] for r in world.rows("SELECT images FROM junk_decision ORDER BY id")]
    assert len(imgs) == 2
    assert all(imgs)
    assert len(set(imgs)) == 2
    decided_root = config.abs_path(world.cfg["paths"]["candidates"]) / candidates.DECIDED
    for name in imgs:
        assert (decided_root / name / "unit.png").is_file()
        assert (decided_root / name / "context.png").is_file()


@budget(load="db", seconds=60)
def test_decide_dry_run_writes_no_decided_images(world):
    """`rewrite crop-page --dry-run --decide` writes nothing under `paths.candidates/decided/`."""
    banded = _banded_page((400, 560), bottom_band=(140, 30, 170), art_seed=171)
    row, _ = _seed_page_file(world, [("001.png", _png(_textured(172, 400, 560))), ("002.png", _png(banded))])
    with closing(db.connect(world.cfg)) as conn:
        page_crop.preview(world.cfg, conn, row["id"], ["1:bottom:575"], decide=True)
    decided_root = config.abs_path(world.cfg["paths"]["candidates"]) / candidates.DECIDED
    assert not decided_root.is_dir() or list(decided_root.iterdir()) == []


@budget(load="db", seconds=60)
def test_decide_refuses_on_corrupt_neighbour_page_with_command_error(world):
    """A corrupt neighbour page needed for band context.png fails with CommandError and leaves no staged files."""
    banded = _banded_page((400, 560), bottom_band=(140, 30, 180), art_seed=181)
    row, _ = _seed_page_file(world, [("001.png", _png(_textured(182, 400, 560))), ("002.png", _png(banded))])
    cbz_path = path_of(world, row)
    with zipfile.ZipFile(cbz_path) as zin:
        entries = [(info.filename, zin.read(info.filename)) for info in zin.infolist()]
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as zout:
        for name, data in entries:
            zout.writestr(name, b"corrupt-neighbour" if name == "001.png" else data)
    cbz_path.write_bytes(buf.getvalue())
    world.rows("UPDATE published_file SET size = %s WHERE id = %s RETURNING id", cbz_path.stat().st_size, row["id"])
    with pytest.raises(errors.CommandError, match="neighbour cannot be decoded"):
        crop_run(world, row["id"], "1:bottom:575", decide=True)
    decided_root = config.abs_path(world.cfg["paths"]["candidates"]) / candidates.DECIDED
    assert not decided_root.is_dir() or list(decided_root.iterdir()) == []
    assert staged_crops(world) == []
    assert file_row(world, row["id"])["pending_path"] is None


@budget(load="db", seconds=60)
def test_decide_writes_band_ocr_text_into_info_json_and_maps_ocr_error(world, monkeypatch):
    """`rewrite crop-page --decide` stores RapidOCR text in info.json and maps OcrError to CommandError."""
    normal = _textured(75, 400, 560)
    banded = _banded_page((400, 560), bottom_band=(140, 30, 77), art_seed=76)
    row, _ = _seed_page_file(world, [("001.png", _png(normal)), ("002.png", _png(banded))])

    def fail_ocr(*_a, **_kw):
        raise ocr.OcrError(0, RuntimeError("engine boom"))

    monkeypatch.setattr(ocr, "texts", fail_ocr)
    with pytest.raises(errors.CommandError, match="OCR of page 1 bottom band failed"):
        crop_run(world, row["id"], "1:bottom:575", decide=True)

    monkeypatch.setattr(ocr, "texts", lambda ims, _dev, _workers: ["Read on ExampleScans" for _ in ims])
    crop_run(world, row["id"], "1:bottom:575", decide=True)
    ((imgs,),) = world.rows("SELECT images FROM junk_decision")
    decided_root = config.abs_path(world.cfg["paths"]["candidates"]) / candidates.DECIDED
    info = candidates.read_info(decided_root / imgs)
    assert info["text"] == "Read on ExampleScans"


@budget(load="db", seconds=30)
def test_mixed_preview_writes_the_ruled_page_on_a_config_with_no_secret(world, tmp_path, capsys):
    """`junk mixed-preview FILE crop-page` runs on Claude's child config and writes the ruled page."""
    banded = _banded_page((400, 560), bottom_band=(140, 30, 101), art_seed=102)
    row, _ = _seed_page_file(world, [("001.png", _png(banded))])
    path = str(config_file(tmp_path, review_run.child_config(world.cfg)))
    code = cli.main(["--config", path, "junk", "mixed-preview", str(row["id"]), "crop-page", "0:bottom:560"])
    out = capsys.readouterr().out
    assert code == 0, out
    pngs = sorted((config.abs_path(world.cfg["paths"]["scratch"]) / "crop-page" / str(row["id"])).glob("*.png"))
    assert len(pngs) == 1, f"1 ruled PNG for 1 page, got {pngs}"
    assert file_row(world, row["id"])["pending_path"] is None, "a preview queues nothing"
