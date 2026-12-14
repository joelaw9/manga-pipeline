"""`junk sweep` (SPEC "Junk decisions", decision commands): read-only sweep of a series' published files."""

import errno
import io
import json
import zipfile
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageCms, ImageDraw

from manga_pipeline import archive, cli, comicinfo, config, db, errors, images, names, strip_cut, workflow
from manga_pipeline.junk import band_cut, chains, chapter_scan, frames, page_units, store
from manga_pipeline.junk import sweep as junk_sweep

from tests.builders import add_series, config_file, site_cfg
from tests.timing import budget
from tests.world import LIBRARY_ID, World

PAGE_SERIES = "SweepPages"
STRIP_SERIES = "SweepStrip"
DECIDED_AT = "2026-12-01T00:00:00+00:00"
TOTAL_SUFFIX = "not swept: cut chains, tail pieces, logos"


@pytest.fixture
def world(tmp_path):
    return World(tmp_path)


def _png(im: Image.Image) -> bytes:
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


def _textured(seed: int, w: int, h: int, *, low: int = 30, high: int = 220) -> Image.Image:
    rng = np.random.default_rng(seed)
    arr = rng.integers(low, high, (h, w, 3), dtype=np.uint8)
    return Image.fromarray(arr, "RGB")


def _framed_page(border_seed: int, inner_seed: int, w: int = 120, h: int = 168) -> Image.Image:
    """Build a page with a textured outer border (frame key) and an independent textured interior."""
    im = _textured(border_seed, w, h)
    inner = _textured(inner_seed, w - 36, h - 48)
    im.paste(inner, (18, 24))
    draw = ImageDraw.Draw(im)
    draw.rectangle([2, 2, w - 3, h - 3], outline=(10, 10, 10), width=4)
    return im


def _banded_page(story_seed: int, band_seed: int, *, where: str = "bottom") -> Image.Image:
    """Build a 200x360 tall page with a 280px story area, 20px white gutter, and 60px band at top or bottom."""
    w, story_h, gutter_h, band_h = 200, 280, 20, 60
    im = Image.new("RGB", (w, story_h + gutter_h + band_h), (255, 255, 255))
    story = _textured(story_seed, w, story_h)
    band = _textured(band_seed, w, band_h)
    if where == "bottom":
        im.paste(story, (0, 0))
        im.paste(band, (0, story_h + gutter_h))
    else:
        im.paste(band, (0, 0))
        im.paste(story, (0, band_h + gutter_h))
    return im


def _crossing_bands_page(seed_a: int, seed_b: int, *, w: int = 200) -> Image.Image:
    """Build a 200x500 tall page (shape 1.4, page height 280) whose top and bottom band cuts cross."""
    # With page height 280 and 12% search reach (~34px), top and bottom naive cuts (220 and 280) both reach
    # the single white gutter at rows 247..253, so the top cut lands at or below the bottom cut.
    h = 500
    im = Image.new("RGB", (w, h), (255, 255, 255))
    im.paste(_textured(seed_a, w, 247), (0, 0))
    im.paste(_textured(seed_b, w, h - 253), (0, 253))
    return im


def _make_cbz(
    members: list[tuple[str, bytes]], *, series: str, number: str = "1", with_comicinfo: bool = True
) -> bytes:
    page_names = archive.archive_pages([n for n, _ in members])
    all_members = list(members)
    if with_comicinfo:
        xml = comicinfo.build(
            {"Series": series, "Number": number, "Title": f"Chapter {number}", "PageCount": len(page_names)}
        )
        all_members.append((archive.COMICINFO, xml))
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:
        for n, d in all_members:
            z.writestr(n, d)
    return buf.getvalue()


def _create_series(world: World, name: str, **opts) -> int:
    layout: str | None = opts.pop("layout", "pages")
    page_aspect: list[float] | None = opts.pop("page_aspect", None)
    rules_key: str | None = opts.pop("rules_key", name)
    status: str = opts.pop("status", "ok")
    library_id: int = opts.pop("library_id", LIBRARY_ID)
    assert not opts, f"unexpected _create_series options: {sorted(opts)}"
    with closing(db.connect(world.cfg)) as conn:
        sid = add_series(conn, name)
        with db.transaction(conn):
            folder = f"library/{name}" if rules_key is not None else None
            conn.execute(
                """UPDATE series SET kavita_series_id = %s, kavita_library_id = %s, rules_key = %s,
                    comicinfo_series = %s, folder = %s, status = %s, baseline_at = %s WHERE id = %s""",
                (sid + 100, library_id, rules_key, name, folder, status, db.now(conn), sid),
            )
            if layout is not None:
                conn.execute(
                    """INSERT INTO series_conversion (series_id, layout, page_aspect, origin)
                    VALUES (%s, %s, %s, 'record')""",
                    (sid, layout, None if page_aspect is None else json.dumps(page_aspect)),
                )
    return sid


def _add_file(world: World, series_id: int, series_name: str, data: bytes | None, **opts) -> int:
    number: str = opts.pop("number", "1")
    file_name: str = opts.pop("file_name", f"Ch.{number}.cbz")
    origin: str = opts.pop("origin", "pipeline")
    state: str = opts.pop("state", "confirmed")
    pending_error: str | None = opts.pop("pending_error", None)
    library_path: str | None = opts.pop("library_path", None)
    assert not opts, f"unexpected _add_file options: {sorted(opts)}"
    stored = library_path or f"library/{series_name}/{file_name}"
    if data is not None:
        local = config.to_local(world.cfg, stored)
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_bytes(data)
    ident = names.identity(names.parse(f"Ch.{number}"))
    with closing(db.connect(world.cfg)) as conn, db.transaction(conn):
        fid = db.one_row(
            conn,
            """INSERT INTO published_file (series_id, library_path, identity, state, size, pages_out,
                comicinfo_series, comicinfo_number, comicinfo_title, origin, source, source_name, kind, cover_state)
            VALUES (%s, %s, %s, %s, %s, 4, %s, %s, %s, %s, 'Src', %s, 'main', 'none')
            RETURNING id""",
            (
                series_id,
                stored,
                ident,
                state,
                len(data) if data is not None else 100,
                series_name,
                number,
                f"Chapter {number}",
                origin,
                f"Ch.{number}",
            ),
        )[0]
        if pending_error is not None:
            conn.execute("UPDATE published_file SET pending_error = %s WHERE id = %s", (pending_error, fid))
    return int(fid)


def _add_decision(world: World, series_key: str, kind: str, key: str, **opts) -> int:
    verdict: str = opts.pop("verdict", "junk")
    decider: str = opts.pop("decider", "human")
    chain: str | None = opts.pop("chain", None)
    assert not opts, f"unexpected _add_decision options: {sorted(opts)}"
    with closing(db.connect(world.cfg)) as conn, db.transaction(conn):
        row: store.Decision = {
            "series_key": series_key,
            "kind": kind,
            "key": key,
            "verdict": verdict,
            "decider": decider,
            "decided_at": DECIDED_AT,
            "source": "test",
        }
        if chain is not None:
            row["chain"] = chain
        store.upsert(conn, [row])
        found = store.active_on(conn, series_key, kind, key)
        assert found is not None, "decision must be inserted as active"
        return int(found["id"])


def _sweep(world: World, series_id: int, file_ids: list[int] | None = None) -> list[str]:
    with closing(db.read_only(world.cfg)) as conn:
        return junk_sweep.run(world.cfg, conn, series_id, file_ids)


def _run_cli(world: World, tmp_path: Path, capsys, *argv: str) -> tuple[int, str, str]:
    cfg_path = str(config_file(tmp_path, world.cfg))
    capsys.readouterr()
    code = cli.main(["--config", cfg_path, "junk", "sweep", *argv])
    cap = capsys.readouterr()
    return code, cap.out, cap.err


def _strip_image(width: int, segments: list[tuple[str, int, int]]) -> Image.Image:
    total_h = sum(h for _, h, _ in segments)
    out = Image.new("RGB", (width, total_h), (255, 255, 255))
    y = 0
    for kind, h, param in segments:
        if kind == "block":
            out.paste(_textured(param, width, h), (0, y))
        elif kind == "dark":
            out.paste(_textured(param, width, h, low=0, high=60), (0, y))
        elif kind == "light":
            out.paste(_textured(param, width, h, low=180, high=245), (0, y))
        y += h
    return out


def _numbered(pages: list[bytes], start: int = 1) -> list[tuple[str, bytes]]:
    return [(f"{start + i:03d}.png", data) for i, data in enumerate(pages)]


def _seed_page_non_listed_files(world: World, sid: int, story: list[bytes], credit_im: Image.Image) -> int:
    """Seed clean, keep-decided, crossing-band, white-end, and cover-only-credit files; return clean file id."""
    f_clean = _add_file(
        world, sid, PAGE_SERIES, _make_cbz(_numbered(story), series=PAGE_SERIES, number="5"), number="5"
    )

    kept_im = _textured(601, 200, 280)
    kept_sig = images.junk_key(kept_im)
    assert kept_sig is not None
    _add_decision(world, PAGE_SERIES, "page", kept_sig, verdict="keep")
    _add_file(
        world,
        sid,
        PAGE_SERIES,
        _make_cbz([("001.png", _png(kept_im)), *_numbered(story, 2)], series=PAGE_SERIES, number="6"),
        number="6",
    )

    cross_im = _crossing_bands_page(801, 802)
    cross_top = page_units.find_band(cross_im, 1.4, "top")
    cross_bot = page_units.find_band(cross_im, 1.4, "bottom")
    assert cross_top is not None, "set up: crossing page must have a top band"
    assert cross_bot is not None, "set up: crossing page must have a bottom band"
    assert cross_bot["cut"] - cross_top["cut"] < page_units.BAND["band_min_px"], "set up: bands must cross"
    _add_decision(world, PAGE_SERIES, "band", cross_top["sig"])
    _add_decision(world, PAGE_SERIES, "band", cross_bot["sig"])
    _add_file(
        world,
        sid,
        PAGE_SERIES,
        _make_cbz([*_numbered(story), ("005.png", _png(cross_im))], series=PAGE_SERIES, number="8"),
        number="8",
    )

    white = _png(Image.new("RGB", (200, 280), (255, 255, 255)))
    _add_file(
        world,
        sid,
        PAGE_SERIES,
        _make_cbz([("001.png", white), *_numbered(story, 2), ("006.png", white)], series=PAGE_SERIES, number="9"),
        number="9",
    )

    _add_file(
        world,
        sid,
        PAGE_SERIES,
        _make_cbz([("000_cover.png", _png(credit_im)), *_numbered(story)], series=PAGE_SERIES, number="10"),
        number="10",
    )
    return f_clean


# ---------------------------------------------------------------- page-layout sweep


@budget(load="db", seconds=30)
def test_seeded_page_series_lists_only_seeded_units_and_skips_guards(world):
    """Seeds page, frame, band, and agreement junk alongside clean/keep/dropped-band/crossing/white/cover files."""
    sid = _create_series(world, PAGE_SERIES, layout="pages", page_aspect=[1.4], rules_key=PAGE_SERIES)
    story = [_png(_textured(10 + i, 200, 280)) for i in range(4)]

    credit_im = _textured(101, 200, 280)
    credit_sig = images.junk_key(credit_im)
    assert credit_sig is not None
    id_page = _add_decision(world, PAGE_SERIES, "page", credit_sig)
    f_page = _add_file(
        world,
        sid,
        PAGE_SERIES,
        _make_cbz([("001.png", _png(credit_im)), *_numbered(story, 2)], series=PAGE_SERIES, number="1"),
        number="1",
    )

    frame_key = frames.key_text(frames.frame(_framed_page(201, 202, 200, 280)))
    id_frame = _add_decision(world, PAGE_SERIES, "frame", frame_key)
    frame_other = _framed_page(201, 299, 200, 280)
    f_frame = _add_file(
        world,
        sid,
        PAGE_SERIES,
        _make_cbz([("001.png", _png(frame_other)), *_numbered(story, 2)], series=PAGE_SERIES, number="2"),
        number="2",
    )

    band_page = _banded_page(301, 302, where="bottom")
    found_band = page_units.find_band(band_page, 1.4, "bottom")
    assert found_band is not None, "set up: tall page must produce a bottom band"
    id_band = _add_decision(world, PAGE_SERIES, "band", found_band["sig"])
    f_band = _add_file(
        world,
        sid,
        PAGE_SERIES,
        _make_cbz([*_numbered(story), ("005.png", _png(band_page))], series=PAGE_SERIES, number="3"),
        number="3",
    )

    agreed_im = _textured(401, 200, 280)
    agreed_sig = images.junk_key(agreed_im)
    assert agreed_sig is not None
    id_ag1 = _add_decision(world, "OtherBeta", "page", agreed_sig)
    id_ag2 = _add_decision(world, "OtherGamma", "page", agreed_sig)
    f_agreed = _add_file(
        world,
        sid,
        PAGE_SERIES,
        _make_cbz([("001.png", _png(agreed_im)), *_numbered(story, 2)], series=PAGE_SERIES, number="4"),
        number="4",
    )

    drop_band_im = _banded_page(701, 302, where="bottom")
    drop_band_sig = images.junk_key(drop_band_im)
    assert drop_band_sig is not None
    id_drop_band = _add_decision(world, PAGE_SERIES, "page", drop_band_sig)
    f_drop_band = _add_file(
        world,
        sid,
        PAGE_SERIES,
        _make_cbz([("001.png", _png(drop_band_im)), *_numbered(story, 2)], series=PAGE_SERIES, number="7"),
        number="7",
    )

    f_clean = _seed_page_non_listed_files(world, sid, story, credit_im)

    lines = _sweep(world, sid)
    by_file = {int(line.split()[1]): line for line in lines[:-1]}
    assert set(by_file) == {f_page, f_frame, f_band, f_agreed, f_drop_band}, f"unexpected files listed: {lines}"
    assert f"page 0 (page junk #{id_page}, human, series)" in by_file[f_page], by_file[f_page]
    assert f"page 0 (frame junk #{id_frame}, human, series)" in by_file[f_frame], by_file[f_frame]
    y0, y1 = found_band["box"][1], found_band["box"][3]
    want_band = f"page 4 bottom band rows {y0}:{y1} (band junk #{id_band}, human, series)"
    assert want_band in by_file[f_band], by_file[f_band]
    assert f"page 0 (page junk, agreement of #{id_ag1}, #{id_ag2})" in by_file[f_agreed], by_file[f_agreed]
    assert f"page 0 (page junk #{id_drop_band}, human, series)" in by_file[f_drop_band], by_file[f_drop_band]
    assert "band" not in by_file[f_drop_band], "dropped page's band must be skipped"
    assert lines[-1] == f"files 10, with junk 5, busy 0, adopted 0, unreadable 0; {TOTAL_SUFFIX}"

    sub = _sweep(world, sid, [f_clean, f_page])
    assert len(sub) == 2, f"subset must emit 1 file line + total, got {sub}"
    assert sub[0] == by_file[f_page], "subset lists only the requested file with junk"
    assert sub[-1] == f"files 2, with junk 1, busy 0, adopted 0, unreadable 0; {TOTAL_SUFFIX}"

    scratch_sweep = config.abs_path(world.cfg["paths"]["scratch"]) / junk_sweep.FOLDER
    assert not scratch_sweep.exists() or list(scratch_sweep.iterdir()) == [], "sweep must clean up its scratch dir"


@budget(load="db", seconds=15)
def test_stitched_page_file_lists_nothing(world):
    """A stitched page-layout file gets no units from page_units.scan and lists nothing."""
    sid = _create_series(world, PAGE_SERIES, layout="pages", page_aspect=[1.4], rules_key=PAGE_SERIES)
    tall = [_textured(900 + i, 200, 600) for i in range(4)]
    sig = images.junk_key(tall[0])
    assert sig is not None
    _add_decision(world, PAGE_SERIES, "page", sig)
    _add_file(world, sid, PAGE_SERIES, _make_cbz(_numbered([_png(im) for im in tall]), series=PAGE_SERIES))
    assert _sweep(world, sid) == [f"files 1, with junk 0, busy 0, adopted 0, unreadable 0; {TOTAL_SUFFIX}"]


@budget(load="db", seconds=15)
def test_page_file_dropping_every_page_is_listed_as_problem_not_junk(world):
    """A page file whose decisions drop every content page is listed with DROPS_EVERY_PAGE, not as junk."""
    sid = _create_series(world, PAGE_SERIES, layout="pages", page_aspect=[1.4], rules_key=PAGE_SERIES)
    im1, im2 = _textured(910, 200, 280), _textured(911, 200, 280)
    sig1, sig2 = images.junk_key(im1), images.junk_key(im2)
    assert sig1 is not None
    assert sig2 is not None
    _add_decision(world, PAGE_SERIES, "page", sig1)
    _add_decision(world, PAGE_SERIES, "page", sig2)
    fid = _add_file(
        world, sid, PAGE_SERIES, _make_cbz([("001.png", _png(im1)), ("002.png", _png(im2))], series=PAGE_SERIES)
    )
    lines = _sweep(world, sid)
    assert len(lines) == 2
    assert f"file {fid} " in lines[0], lines[0]
    assert "the chapter edit drops every page" in lines[0], lines[0]
    assert "page junk" not in lines[0], "DROPS_EVERY_PAGE is listed as a problem, not as junk"
    assert lines[-1] == f"files 1, with junk 0, busy 0, adopted 0, unreadable 0; {TOTAL_SUFFIX}"


@budget(load="db", seconds=15)
def test_page_series_with_null_page_aspect_computes_shape_from_file(world):
    """When series_conversion.page_aspect is NULL, sweep computes aspects from the file's content page sizes."""
    sid = _create_series(world, PAGE_SERIES, layout="pages", page_aspect=None, rules_key=PAGE_SERIES)
    story = [_png(_textured(920 + i, 200, 280)) for i in range(4)]
    band_page = _banded_page(930, 931, where="bottom")
    found_band = page_units.find_band(band_page, 1.4, "bottom")
    assert found_band is not None
    id_band = _add_decision(world, PAGE_SERIES, "band", found_band["sig"])
    fid = _add_file(
        world,
        sid,
        PAGE_SERIES,
        _make_cbz([*_numbered(story), ("005.png", _png(band_page))], series=PAGE_SERIES),
    )
    lines = _sweep(world, sid)
    assert len(lines) == 2
    assert f"file {fid} " in lines[0], lines[0]
    assert f"band junk #{id_band}" in lines[0], lines[0]
    assert lines[-1] == f"files 1, with junk 1, busy 0, adopted 0, unreadable 0; {TOTAL_SUFFIX}"


@budget(load="db", seconds=15)
def test_cover_bearing_page_file_reports_archive_indexes_and_skips_kept_band(world):
    """Cover at index 0 shifts reported junk page and band indexes; a keep band beside a junk band is not listed."""
    sid = _create_series(world, PAGE_SERIES, layout="pages", page_aspect=[1.4], rules_key=PAGE_SERIES)
    story = [_png(_textured(940 + i, 200, 280)) for i in range(3)]
    cover = _png(_textured(949, 200, 280))
    credit = _textured(950, 200, 280)
    credit_sig = images.junk_key(credit)
    assert credit_sig is not None
    id_page = _add_decision(world, PAGE_SERIES, "page", credit_sig)

    # 200x340 page with non-crossing top (keep) and bottom (junk) bands around 20px white gutters
    both_im = Image.new("RGB", (200, 340), (255, 255, 255))
    both_im.paste(_textured(951, 200, 50), (0, 0))
    both_im.paste(_textured(952, 200, 200), (0, 70))
    both_im.paste(_textured(953, 200, 50), (0, 290))
    top_band = page_units.find_band(both_im, 1.4, "top")
    bot_band = page_units.find_band(both_im, 1.4, "bottom")
    assert top_band is not None, "set up: top band must be found"
    assert bot_band is not None, "set up: bottom band must be found"
    assert bot_band["cut"] - top_band["cut"] >= page_units.BAND["band_min_px"], "set up: bands must not cross"
    _add_decision(world, PAGE_SERIES, "band", top_band["sig"], verdict="keep")
    id_bot = _add_decision(world, PAGE_SERIES, "band", bot_band["sig"])

    # Archive order: 0=000_cover.png, 1=001.png (credit), 2..4=story, 5=005.png (both_im)
    members = [("000_cover.png", cover), ("001.png", _png(credit)), *_numbered(story, 2), ("005.png", _png(both_im))]
    fid = _add_file(world, sid, PAGE_SERIES, _make_cbz(members, series=PAGE_SERIES))
    lines = _sweep(world, sid)
    assert len(lines) == 2, lines
    assert f"file {fid} " in lines[0], lines[0]
    assert f"page 1 (page junk #{id_page}, human, series)" in lines[0], (
        f"must report archive index 1, not content index 0: {lines[0]}"
    )
    y0, y1 = bot_band["box"][1], bot_band["box"][3]
    want_bot = f"page 5 bottom band rows {y0}:{y1} (band junk #{id_bot}, human, series)"
    assert want_bot in lines[0], f"must report archive index 5 bottom band: {lines[0]}"
    assert "top band" not in lines[0], f"keep-decided top band must not be listed: {lines[0]}"
    assert lines[-1] == f"files 1, with junk 1, busy 0, adopted 0, unreadable 0; {TOTAL_SUFFIX}"


# ---------------------------------------------------------------- strip-layout sweep


@budget(load="db", seconds=30)
def test_seeded_strip_series_lists_head_card_short_tail_and_probe_under_whole_keep_and_skips_cut_chain(world):
    """Strip sweep lists head card, short tail block, and probe under whole-block keep; skips cut-chain-only strip."""
    sid = _create_series(world, STRIP_SERIES, layout="strip", rules_key=STRIP_SERIES)
    w = 200

    # File 1: head card (120px) + gap + story (2000px) + gap + short tail block (25px)
    im1 = _strip_image(
        w,
        [("block", 120, 1001), ("gap", 30, 0), ("block", 2000, 1002), ("gap", 30, 0), ("block", 25, 1003)],
    )
    cbz1 = _make_cbz([("001.png", _png(im1))], series=STRIP_SERIES, number="1")
    f_blocks = _add_file(world, sid, STRIP_SERIES, cbz1, number="1")
    sc1 = strip_cut.scan_edges(config.to_local(world.cfg, f"library/{STRIP_SERIES}/Ch.1.cbz"))
    head_blk = next(b for b in sc1["blocks"] if b["where"] == "head" and b["start"] < 200)
    assert len(sc1["short"]) == 1, f"set up: expected 1 short tail block, got {sc1['short']}"
    short_blk = sc1["short"][0]
    id_head = _add_decision(world, STRIP_SERIES, "block", head_blk["sig"])
    id_short = _add_decision(world, STRIP_SERIES, "block", short_blk["sig"])

    # File 2: dark card (160px) hard-joined to light story (2000px) -> probe junk under whole-block keep
    im2 = _strip_image(w, [("dark", 160, 2001), ("light", 2000, 2002)])
    cbz2 = _make_cbz([("001.png", _png(im2))], series=STRIP_SERIES, number="2")
    f_probe = _add_file(world, sid, STRIP_SERIES, cbz2, number="2")
    sc2 = strip_cut.scan_edges(config.to_local(world.cfg, f"library/{STRIP_SERIES}/Ch.2.cbz"))
    joined_blk = next(b for b in sc2["blocks"] if b["joins"])
    probe = next(j for j in joined_blk["joins"] if not j["uniform"])
    _add_decision(world, STRIP_SERIES, "block", joined_blk["sig"], verdict="keep")
    id_probe = _add_decision(world, STRIP_SERIES, "probe", probe["sig"])

    # File 3: strip whose only matching decision is a cut chain (must not be listed)
    im3 = _strip_image(w, [("block", 140, 3001), ("gap", 30, 0), ("block", 2000, 3002)])
    cbz3 = _make_cbz([("001.png", _png(im3))], series=STRIP_SERIES, number="3")
    _add_file(world, sid, STRIP_SERIES, cbz3, number="3")
    sc3 = strip_cut.scan_edges(config.to_local(world.cfg, f"library/{STRIP_SERIES}/Ch.3.cbz"))
    cut_blk = sc3["blocks"][0]
    cut_tiles, _ = images.sig_from_str(cut_blk["sig"])
    cut_h = round((cut_blk["end"] - cut_blk["start"]) / w, 4)
    tile_str = ":".join(f"{t:016x}" for t in cut_tiles)
    cut_chain_obj: chains.Chain = {
        "below": [
            {
                "segments": [{"kind": "cut", "h": cut_h, "tiles": tile_str}],
                "ref": [(STRIP_SERIES, "Ch.3", 0)],
                "src": {"file": "Ch.3.cbz", "sha256": "0" * 64},
            }
        ]
    }
    cut_key = chains.key_span(cut_chain_obj)
    cut_text = json.dumps(cut_chain_obj, sort_keys=True, separators=(",", ":"))
    _add_decision(world, STRIP_SERIES, "cut", cut_key, chain=cut_text)

    # File 4: clean strip
    cbz4 = _make_cbz([("001.png", _png(_strip_image(w, [("block", 2000, 4001)])))], series=STRIP_SERIES, number="4")
    _add_file(world, sid, STRIP_SERIES, cbz4, number="4")

    lines = _sweep(world, sid)
    by_file = {int(line.split()[1]): line for line in lines[:-1]}
    assert set(by_file) == {f_blocks, f_probe}, f"only block/short and probe files should be listed, got {lines}"
    assert f"rows {head_blk['start']}:{head_blk['end']} (block junk #{id_head}, human, series)" in by_file[f_blocks]
    assert f"rows {short_blk['start']}:{short_blk['end']} (block junk #{id_short}, human, series)" in by_file[f_blocks]
    assert f"probe rows {probe['start']}:{probe['end']} (probe junk #{id_probe}, human, series)" in by_file[f_probe]
    assert lines[-1] == f"files 4, with junk 2, busy 0, adopted 0, unreadable 0; {TOTAL_SUFFIX}"


@budget(load="db", seconds=15)
def test_comicinfo_less_adopted_strip_cbz_is_swept_and_probe_shows_deciding_row_kind(world):
    """A strip CBZ lacking ComicInfo.xml is still swept; a probe decided by a block row prints both unit and row."""
    sid = _create_series(world, STRIP_SERIES, layout="strip", rules_key=STRIP_SERIES)
    w = 200
    im = _strip_image(w, [("dark", 160, 5101), ("light", 2000, 5102)])
    cbz_no_ci = _make_cbz([("001.png", _png(im))], series=STRIP_SERIES, with_comicinfo=False)
    fid = _add_file(world, sid, STRIP_SERIES, cbz_no_ci, origin="library")
    laid = strip_cut.read_strip(config.to_local(world.cfg, f"library/{STRIP_SERIES}/Ch.1.cbz"), require_comicinfo=False)
    sc = strip_cut.scan_edges(config.to_local(world.cfg, f"library/{STRIP_SERIES}/Ch.1.cbz"), laid)
    joined_blk = next(b for b in sc["blocks"] if b["joins"])
    probe = next(j for j in joined_blk["joins"] if not j["uniform"])
    _add_decision(world, STRIP_SERIES, "block", joined_blk["sig"], verdict="keep")
    id_block_row = _add_decision(world, STRIP_SERIES, "block", probe["sig"])

    lines = _sweep(world, sid)
    assert len(lines) == 2, lines
    assert f"file {fid} " in lines[0], lines[0]
    assert "[adopted]" in lines[0], lines[0]
    want = f"probe rows {probe['start']}:{probe['end']} (block junk #{id_block_row}, human, series)"
    assert want in lines[0], lines[0]
    assert lines[-1] == f"files 1, with junk 1, busy 0, adopted 1, unreadable 0; {TOTAL_SUFFIX}"


@budget(load="db", seconds=15)
def test_strip_file_failing_kept_problem_is_listed_as_problem_not_junk(world):
    """A strip file whose matched blocks leave under MIN_PAGE is listed with kept_problem, not as junk."""
    sid = _create_series(world, STRIP_SERIES, layout="strip", rules_key=STRIP_SERIES)
    w = 200
    im = _strip_image(w, [("block", 700, 5001), ("gap", 30, 0), ("block", 1270, 5002)])
    fid = _add_file(world, sid, STRIP_SERIES, _make_cbz([("001.png", _png(im))], series=STRIP_SERIES))
    sc = strip_cut.scan_edges(config.to_local(world.cfg, f"library/{STRIP_SERIES}/Ch.1.cbz"))
    head_blk = next(b for b in sc["blocks"] if b["start"] < 100)
    _add_decision(world, STRIP_SERIES, "block", head_blk["sig"])

    lines = _sweep(world, sid)
    assert len(lines) == 2
    assert f"file {fid} " in lines[0], lines[0]
    assert "junk removal would leave" in lines[0], lines[0]
    assert "block junk" not in lines[0], "kept_problem is listed as a problem, not as normal junk"
    assert lines[-1] == f"files 1, with junk 0, busy 0, adopted 0, unreadable 0; {TOTAL_SUFFIX}"


# ---------------------------------------------------------------- status markers, errors, share drop, snapshot


@budget(load="db", seconds=20)
def test_busy_adopted_unusable_and_unreadable_files_are_marked_and_run_continues(world, monkeypatch):
    """Busy, adopted, and unusable files are marked; an unreadable file is listed with its error and sweep continues."""
    sid = _create_series(world, PAGE_SERIES, layout="pages", page_aspect=[1.4], rules_key=PAGE_SERIES)
    story = [_png(_textured(6000 + i, 200, 280)) for i in range(3)]
    credit = _textured(6010, 200, 280)
    credit_sig = images.junk_key(credit)
    assert credit_sig is not None
    id_junk = _add_decision(world, PAGE_SERIES, "page", credit_sig)
    junk_cbz = _make_cbz([("001.png", _png(credit)), *_numbered(story, 2)], series=PAGE_SERIES)

    f_busy = _add_file(world, sid, PAGE_SERIES, junk_cbz, number="1", pending_error="stuck")
    f_adopted = _add_file(world, sid, PAGE_SERIES, junk_cbz, number="2", origin="library")
    f_unusable = _add_file(
        world,
        sid,
        PAGE_SERIES,
        None,
        number="3",
        library_path=f"library/{PAGE_SERIES}/Ch.3?.cbz",
    )
    f_corrupt = _add_file(world, sid, PAGE_SERIES, b"not a zip archive", number="4")
    f_missing = _add_file(world, sid, PAGE_SERIES, None, number="5")
    f_cover_only = _add_file(
        world,
        sid,
        PAGE_SERIES,
        _make_cbz([("000_cover.png", _png(credit))], series=PAGE_SERIES, number="6"),
        number="6",
    )
    f_after = _add_file(world, sid, PAGE_SERIES, junk_cbz, number="7")

    monkeypatch.setattr(workflow, "_is_windows", lambda: True)
    lines = _sweep(world, sid)
    by_file = {int(line.split()[1]): line for line in lines[:-1]}
    assert set(by_file) == {f_busy, f_adopted, f_unusable, f_corrupt, f_missing, f_cover_only, f_after}, lines
    assert "[busy]" in by_file[f_busy], by_file[f_busy]
    assert f"page junk #{id_junk}" in by_file[f_busy], by_file[f_busy]
    assert "[adopted]" in by_file[f_adopted], by_file[f_adopted]
    assert f"page junk #{id_junk}" in by_file[f_adopted], by_file[f_adopted]
    assert "[unusable]" in by_file[f_unusable], by_file[f_unusable]
    assert "cannot be opened on this machine" in by_file[f_unusable], by_file[f_unusable]
    assert "unreadable" in by_file[f_corrupt], by_file[f_corrupt]
    assert "missing" in by_file[f_missing], by_file[f_missing]
    assert "no content pages" in by_file[f_cover_only], by_file[f_cover_only]
    assert f"page junk #{id_junk}" in by_file[f_after], "run must continue past unreadable files"
    assert lines[-1] == f"files 7, with junk 3, busy 1, adopted 1, unreadable 3; {TOTAL_SUFFIX}"
    assert Image.DecompressionBombError in band_cut.DECODE_ERRORS, "decompression bombs must be decode errors"
    assert ImageCms.PyCMSError in band_cut.DECODE_ERRORS, "malformed ICC profiles must be decode errors"


@budget(load="db", seconds=15)
def test_local_scratch_error_propagates_and_empty_series_skips_store_index(world, monkeypatch):
    """Local scratch I/O errors are not swallowed as corrupt CBZs, and a 0-file series skips loading store.index."""
    sid_empty = _create_series(world, "EmptySeries", layout="pages", page_aspect=[1.4], rules_key="EmptySeries")
    index_calls: list[int] = []
    orig_index = store.index

    def spy_index(conn):
        index_calls.append(1)
        return orig_index(conn)

    monkeypatch.setattr(store, "index", spy_index)
    assert _sweep(world, sid_empty) == [f"files 0, with junk 0, busy 0, adopted 0, unreadable 0; {TOTAL_SUFFIX}"]
    assert index_calls == [], "0-file sweep must skip loading store.index"

    sid = _create_series(world, PAGE_SERIES, layout="pages", page_aspect=[1.4], rules_key=PAGE_SERIES)
    _add_file(
        world,
        sid,
        PAGE_SERIES,
        _make_cbz([("001.png", _png(_textured(6901, 200, 280)))], series=PAGE_SERIES),
    )

    def boom(_names, _decoded, _work):
        msg = "scratch permission denied"
        raise PermissionError(msg)

    monkeypatch.setattr(junk_sweep, "_write_extracted", boom)
    with pytest.raises(PermissionError, match="scratch permission denied"):
        _sweep(world, sid)


@budget(load="db", seconds=15)
def test_share_error_stops_sweep_with_unreachable(world, monkeypatch):
    """A share error during page or strip reads raises errors.Unreachable and stops the sweep."""
    sid_p = _create_series(world, PAGE_SERIES, layout="pages", page_aspect=[1.4], rules_key=PAGE_SERIES)
    _add_file(
        world,
        sid_p,
        PAGE_SERIES,
        _make_cbz([("001.png", _png(_textured(7001, 200, 280)))], series=PAGE_SERIES),
    )
    sid_s = _create_series(world, STRIP_SERIES, layout="strip", rules_key=STRIP_SERIES)
    _add_file(
        world,
        sid_s,
        STRIP_SERIES,
        _make_cbz([("001.png", _png(_strip_image(200, [("block", 1600, 7002)])))], series=STRIP_SERIES),
    )

    def share_down(_path):
        raise OSError(errno.EIO, "share gone")

    monkeypatch.setattr(errors, "exists", share_down)
    with pytest.raises(errors.Unreachable):
        _sweep(world, sid_p)
    with pytest.raises(errors.Unreachable):
        _sweep(world, sid_s)


@budget(load="db", seconds=15)
def test_no_snapshot_is_open_during_file_reads(world, monkeypatch):
    """The DB connection must be idle (no open transaction/snapshot) during every page and strip file read."""
    sid_p = _create_series(world, PAGE_SERIES, layout="pages", page_aspect=[1.4], rules_key=PAGE_SERIES)
    _add_file(
        world,
        sid_p,
        PAGE_SERIES,
        _make_cbz([("001.png", _png(_textured(8001, 200, 280)))], series=PAGE_SERIES),
    )
    sid_s = _create_series(world, STRIP_SERIES, layout="strip", rules_key=STRIP_SERIES)
    _add_file(
        world,
        sid_s,
        STRIP_SERIES,
        _make_cbz([("001.png", _png(_strip_image(200, [("block", 1600, 8002)])))], series=STRIP_SERIES),
    )

    seen_page: list[bool] = []
    orig_scan_pages = chapter_scan.scan_pages
    with closing(db.read_only(world.cfg)) as conn:

        def hook_pages(*args, **kwargs):
            seen_page.append(db.in_transaction(conn))
            return orig_scan_pages(*args, **kwargs)

        monkeypatch.setattr(chapter_scan, "scan_pages", hook_pages)
        junk_sweep.run(world.cfg, conn, sid_p)
    assert seen_page == [False], "snapshot must be ended before page file reads"

    seen_strip: list[bool] = []
    orig_scan_edges = strip_cut.scan_edges
    with closing(db.read_only(world.cfg)) as conn:

        def hook_strip(*args, **kwargs):
            seen_strip.append(db.in_transaction(conn))
            return orig_scan_edges(*args, **kwargs)

        monkeypatch.setattr(strip_cut, "scan_edges", hook_strip)
        junk_sweep.run(world.cfg, conn, sid_s)
    assert seen_strip == [False], "snapshot must be ended before strip file reads"


# ---------------------------------------------------------------- refusals & CLI exit codes


def _refusal_argv(world: World, case: str) -> tuple[list[str], str]:
    """Build (cli argv after `junk sweep`, expected stderr substring) for 1 refusal case."""
    ok_sid = _create_series(world, PAGE_SERIES, layout="pages", page_aspect=[1.4], rules_key=PAGE_SERIES)
    other_sid = _create_series(world, "OtherSeries", layout="pages", page_aspect=[1.4], rules_key="OtherSeries")
    sample = _make_cbz([("001.png", _png(_textured(9001, 200, 280)))], series=PAGE_SERIES)
    f_ok = _add_file(world, ok_sid, PAGE_SERIES, sample, number="1")
    f_unconf = _add_file(world, ok_sid, PAGE_SERIES, sample, number="2", state="unconfirmed")
    f_other = _add_file(world, other_sid, "OtherSeries", sample, number="1")
    if case == "out-of-scope-only":
        world.cfg["series"]["only"] = ["OnlySomeoneElse"]
        return [str(ok_sid)], "out of scope"
    if case == "override-layout-mismatch":
        overrides = config.abs_path(world.cfg["paths"]["naming_overrides"])
        overrides.mkdir(parents=True, exist_ok=True)
        (overrides / f"{PAGE_SERIES}.yaml").write_text("layout: strip\n", encoding="utf-8")
        return [str(ok_sid)], "override layout"
    if case == "override-malformed":
        overrides = config.abs_path(world.cfg["paths"]["naming_overrides"])
        overrides.mkdir(parents=True, exist_ok=True)
        (overrides / f"{PAGE_SERIES}.yaml").write_text("layout: bogus\n", encoding="utf-8")
        return [str(ok_sid)], "overrides layout"
    cases: dict[str, tuple[list[str], str]] = {
        "unknown-series": (["99999"], "no series"),
        "no-layout": ([str(_create_series(world, "NoLayout", layout=None, rules_key="NoLayout"))], "no layout"),
        "no-rules-key": ([str(_create_series(world, "NoKey", layout="pages", rules_key=None))], "no rules key"),
        "not-ok": (
            [str(_create_series(world, "NotOk", layout="pages", rules_key="NotOk", status="needs_human"))],
            "not ok",
        ),
        "out-of-scope-lib": (
            [str(_create_series(world, "OtherLib", layout="pages", rules_key="OtherLib", library_id=999))],
            "out of scope",
        ),
        "unknown-file": ([str(ok_sid), "--file", "99999"], "no published file"),
        "other-series-file": ([str(ok_sid), "--file", str(f_other)], f"not {ok_sid}"),
        "unconfirmed-file": ([str(ok_sid), "--file", str(f_unconf)], "not confirmed"),
        "duplicate-file-same-flag": ([str(ok_sid), "--file", str(f_ok), str(f_ok)], "twice"),
        "duplicate-file-two-flags": ([str(ok_sid), "--file", str(f_ok), "--file", str(f_ok)], "twice"),
    }
    return cases[case]


@budget(load="db", seconds=15)
@pytest.mark.parametrize(
    "case",
    [
        "unknown-series",
        "no-layout",
        "no-rules-key",
        "not-ok",
        "out-of-scope-lib",
        "out-of-scope-only",
        "override-layout-mismatch",
        "override-malformed",
        "unknown-file",
        "other-series-file",
        "unconfirmed-file",
        "duplicate-file-same-flag",
        "duplicate-file-two-flags",
    ],
)
def test_refusal_exits_2(world, tmp_path, capsys, case):
    """Each invalid series or `--file` refusal exits 2 via CLI with a descriptive stderr message."""
    argv, want = _refusal_argv(world, case)
    code, _out, err = _run_cli(world, tmp_path, capsys, *argv)
    assert code == 2, f"{case}: expected exit 2, got {code} (err={err!r})"
    assert want in err, f"{case}: expected {want!r} in stderr, got {err!r}"


@budget(load="db", seconds=10)
def test_unbuilt_database_exits_2(tmp_path, capsys):
    """Running `junk sweep` against an unbuilt database exits 2."""
    unbuilt = site_cfg(tmp_path / "unbuilt", built=False)
    code = cli.main(["--config", str(config_file(tmp_path / "unbuilt", unbuilt)), "junk", "sweep", "1"])
    assert code == 2, "unbuilt database must exit 2"
    assert "no database" in capsys.readouterr().err


@budget(load="db", seconds=15)
def test_cli_exits_0_with_or_without_junk_and_handles_missing_and_unreadable_strip_files(world, tmp_path, capsys):
    """CLI exits 0 when sweep runs, formats global rows, and continues past missing/unreadable strip files."""
    sid = _create_series(world, STRIP_SERIES, layout="strip", rules_key=STRIP_SERIES)
    w = 200
    im = _strip_image(w, [("block", 120, 9501), ("gap", 30, 0), ("block", 2000, 9502)])
    f_corrupt = _add_file(world, sid, STRIP_SERIES, b"corrupt zip", number="1")
    f_missing = _add_file(world, sid, STRIP_SERIES, None, number="2")
    cbz_ok = _make_cbz([("001.png", _png(im))], series=STRIP_SERIES, number="3")
    f_ok = _add_file(world, sid, STRIP_SERIES, cbz_ok, number="3")
    sc = strip_cut.scan_edges(config.to_local(world.cfg, f"library/{STRIP_SERIES}/Ch.3.cbz"))
    head_blk = next(b for b in sc["blocks"] if b["start"] < 200)
    id_global = _add_decision(world, store.GLOBAL, "block", head_blk["sig"], decider="import")

    code, out, err = _run_cli(world, tmp_path, capsys, str(sid))
    assert code == 0, f"expected exit 0, got {code} (err={err!r})"
    lines = out.strip().splitlines()
    by_file = {int(line.split()[1]): line for line in lines[:-1]}
    assert set(by_file) == {f_corrupt, f_missing, f_ok}, lines
    assert "unreadable:" in by_file[f_corrupt], by_file[f_corrupt]
    assert "unreadable:" in by_file[f_missing], by_file[f_missing]
    want_global = f"rows {head_blk['start']}:{head_blk['end']} (block junk #{id_global}, import, global)"
    assert want_global in by_file[f_ok], by_file[f_ok]
    assert lines[-1] == f"files 3, with junk 1, busy 0, adopted 0, unreadable 2; {TOTAL_SUFFIX}"

    cbz_clean = _make_cbz(
        [("001.png", _png(_strip_image(w, [("block", 2000, 9503)])))], series=STRIP_SERIES, number="4"
    )
    f_clean = _add_file(world, sid, STRIP_SERIES, cbz_clean, number="4")
    code, out, err = _run_cli(world, tmp_path, capsys, str(sid), "--file", str(f_clean))
    assert code == 0, f"clean sweep must exit 0, got {code} (err={err!r})"
    assert out.strip().splitlines() == [f"files 1, with junk 0, busy 0, adopted 0, unreadable 0; {TOTAL_SUFFIX}"]


@budget(load="db", seconds=15)
def test_sweep_attributes_dropped_reserve_page_when_leading_page_drops(world):
    """Dropping p0 activates reserve p2; sweep attributes both dropped pages to their deciding rows."""
    sid = _create_series(world, PAGE_SERIES, layout="pages", page_aspect=[1.4], rules_key=PAGE_SERIES)
    ims = [_textured(960 + i, 200, 280) for i in range(8)]
    sig0, sig2 = images.junk_key(ims[0]), images.junk_key(ims[2])
    assert sig0 is not None
    assert sig2 is not None
    id0 = _add_decision(world, PAGE_SERIES, "page", sig0)
    id2 = _add_decision(world, PAGE_SERIES, "page", sig2)
    fid = _add_file(
        world, sid, PAGE_SERIES, _make_cbz(_numbered([_png(im) for im in ims]), series=PAGE_SERIES, number="1")
    )
    lines = _sweep(world, sid)
    assert len(lines) == 2, lines
    assert f"file {fid} " in lines[0], lines[0]
    assert f"page 0 (page junk #{id0}, human, series)" in lines[0], lines[0]
    assert f"page 2 (page junk #{id2}, human, series)" in lines[0], lines[0]
