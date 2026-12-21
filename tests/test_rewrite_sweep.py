"""`rewrite sweep` (SPEC "Retroactive updates"): sweep a series' published files and queue junk edits."""

import errno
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
    images,
    measures,
    names,
    page_crop,
    page_removal,
    rewrite,
    rewrite_sweep,
    strip,
    strip_cut,
    workflow,
)
from manga_pipeline.clients import http
from manga_pipeline.junk import badges, page_units, store
from manga_pipeline.junk import sweep as junk_sweep
from manga_pipeline.stages import convert

from tests.builders import add_chapter, add_series, config_file
from tests.pages import manga_page
from tests.test_better_copies import through
from tests.test_junk_stage import INK, INK_AT, INK_BOX, inked
from tests.test_rebuilds import file_row
from tests.test_rewrites import scan
from tests.timing import budget
from tests.world import LIBRARY_ID, World

PAGE_SERIES = "SweepQueuePages"
STRIP_SERIES = "SweepQueueStrip"
DECIDED_AT = "2026-12-01T00:00:00+00:00"
TOTAL_SUFFIX = "not swept: cut chains, tail pieces, logos"


@pytest.fixture
def world(tmp_path):
    return World(tmp_path)


def _encode(im: Image.Image, fmt: str, **kwargs) -> bytes:
    buf = io.BytesIO()
    im.save(buf, fmt, **kwargs)
    return buf.getvalue()


def _png(im: Image.Image) -> bytes:
    return _encode(im, "PNG")


def _avif(im: Image.Image) -> bytes:
    return _encode(im, "AVIF", quality=85, speed=10)


def _jpeg(im: Image.Image) -> bytes:
    return _encode(im, "JPEG", quality=92)


def _webp_lossy(im: Image.Image) -> bytes:
    return _encode(im, "WEBP", quality=85)


def _gif(im: Image.Image) -> bytes:
    return _encode(im.convert("P"), "GIF")


def _textured(seed: int, w: int, h: int, *, low: int = 30, high: int = 220) -> Image.Image:
    rng = np.random.default_rng(seed)
    arr = rng.integers(low, high, (h, w, 3), dtype=np.uint8)
    return Image.fromarray(arr, "RGB")


def _banded_page(story_seed: int, band_seed: int, *, where: str = "bottom", w: int = 200) -> Image.Image:
    """Build a w x (280+20+60) tall page with story art, a 20px white gutter, and a 60px band."""
    story_h, gutter_h, band_h = 280, 20, 60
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


def _numbered(pages: list[bytes], *, ext: str = "png", start: int = 1) -> list[tuple[str, bytes]]:
    return [(f"{start + i:03d}.{ext}", data) for i, data in enumerate(pages)]


def _make_cbz(
    members: list[tuple[str, bytes]],
    *,
    series: str,
    number: str = "1",
    with_comicinfo: bool = True,
    with_pages_xml: bool = True,
) -> bytes:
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


def _create_series(world: World, name: str, **opts) -> tuple[int, int | None]:
    layout: str | None = opts.pop("layout", "pages")
    page_aspect: list[float] | None = opts.pop("page_aspect", None)
    rules_key: str | None = opts.pop("rules_key", name)
    status: str = opts.pop("status", "ok")
    library_id: int = opts.pop("library_id", LIBRARY_ID)
    in_kavita: bool = opts.pop("in_kavita", True)
    cal_q: int = opts.pop("cal_q", 75)
    assert not opts, f"unexpected _create_series options: {sorted(opts)}"
    kid = world.kavita.add_series(name, name, library_id) if in_kavita else None
    with closing(db.connect(world.cfg)) as conn:
        sid = add_series(conn, name)
        with db.transaction(conn):
            folder = f"library/{name}" if rules_key is not None else None
            conn.execute(
                """UPDATE series SET kavita_series_id = %s, kavita_library_id = %s, rules_key = %s,
                    comicinfo_series = %s, folder = %s, status = %s, baseline_at = %s WHERE id = %s""",
                (kid, library_id, rules_key, name, folder, status, db.now(conn), sid),
            )
            if layout is not None:
                conn.execute(
                    """INSERT INTO series_conversion (series_id, layout, page_aspect, origin)
                    VALUES (%s, %s, %s, 'record')""",
                    (sid, layout, None if page_aspect is None else json.dumps(page_aspect)),
                )
            for grp in ("gray", "colour"):
                conn.execute(
                    """INSERT INTO series_calibration (series_id, grp, q, fixed, origin, why)
                    VALUES (%s, %s, %s, 1, 'record', 'test')""",
                    (sid, grp, cal_q),
                )
    return sid, kid


def _add_file(world: World, series_id: int, series_name: str, data: bytes | None, **opts) -> int:
    number: str = opts.pop("number", "1")
    file_name: str = opts.pop("file_name", f"Ch.{number}.cbz")
    origin: str = opts.pop("origin", "pipeline")
    state: str = opts.pop("state", "confirmed")
    pending_error: str | None = opts.pop("pending_error", None)
    library_path: str | None = opts.pop("library_path", None)
    junk: float | None = opts.pop("junk", 0.0)
    bpp: float = opts.pop("bpp", 1.5)
    pages_in_opt: int | None = opts.pop("pages_in", None)
    strip_length_opt: int | None = opts.pop("strip_length", None)
    median_width: int = opts.pop("median_page_width", 200)
    scan_kavita: bool = opts.pop("scan_kavita", True)
    assert not opts, f"unexpected _add_file options: {sorted(opts)}"
    stored = library_path or f"library/{series_name}/{file_name}"
    pages_out = 4
    content_count = 4
    lib_len: int | None = None
    if data is not None:
        local = config.to_local(world.cfg, stored)
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_bytes(data)
        try:
            with zipfile.ZipFile(local) as z:
                pnames = archive.archive_pages(z.namelist())
                pages_out = len(pnames)
                cidx = strip.content_indexes(pnames)
                content_count = len(cidx)
                csizes = [
                    images.dimensions(z.read(pnames[i])) or images.open_image(z.read(pnames[i]))[0].size for i in cidx
                ]
                if csizes:
                    median_width = csizes[0][0]
                    lib_len = measures.strip_length([{"width": w, "height": h} for w, h in csizes])
        except archive.UNREADABLE:
            pass
    if scan_kavita:
        world.kavita.scan_library(LIBRARY_ID)
        world.kavita.run_scans()
    pages_in = pages_in_opt if pages_in_opt is not None else (content_count if origin == "pipeline" else None)
    stored_len = strip_length_opt if strip_length_opt is not None else (lib_len if origin == "pipeline" else None)
    ident = names.identity(names.parse(f"Ch.{number}"))
    with closing(db.connect(world.cfg)) as conn, db.transaction(conn):
        fid = db.one_row(
            conn,
            """INSERT INTO published_file (series_id, library_path, identity, state, size, pages_in, pages_out,
                median_page_width, strip_length, junk, bpp, comicinfo_series, comicinfo_number,
                comicinfo_title, origin, source, source_name, kind, cover_state)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, 'Src', %s, 'main', 'none')
            RETURNING id""",
            (
                series_id,
                stored,
                ident,
                state,
                len(data) if data is not None else 100,
                pages_in,
                pages_out,
                median_width,
                stored_len,
                junk,
                bpp,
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
        store.upsert(conn, [row])
        found = store.active_on(conn, series_key, kind, key)
        assert found is not None, "decision must be inserted as active"
        return int(found["id"])


def _run_sweep(world: World, series_id: int, file_ids: list[int] | None = None) -> list[str]:
    with closing(db.connect(world.cfg)) as conn:
        return list(rewrite_sweep.run(world.context(conn, "export"), series_id, file_ids))


def _junk_sweep(world: World, series_id: int, file_ids: list[int] | None = None) -> list[str]:
    with closing(db.read_only(world.cfg)) as conn:
        return junk_sweep.run(world.cfg, conn, series_id, file_ids)


def _settle(world: World) -> None:
    world.run(export)
    scan(world)
    world.run(export)


def _run_cli(world: World, tmp_path: Path, monkeypatch, capsys, *argv: str) -> tuple[int, str, str]:
    monkeypatch.setattr(workflow, "context", lambda _cfg, conn, part: world.context(conn, part))
    cfg_path = str(config_file(tmp_path, world.cfg))
    capsys.readouterr()
    code = cli.main(["--config", cfg_path, "rewrite", "sweep", *argv])
    cap = capsys.readouterr()
    return code, cap.out, cap.err


def _staged_files(world: World) -> list[str]:
    return sorted(
        p.name
        for p in config.abs_path(world.cfg["paths"]["staging"]).iterdir()
        if p.name.startswith(("remove-", "cut-strip-", "crop-page-"))
    )


def _member_names(path: Path) -> list[str]:
    with zipfile.ZipFile(path) as z:
        return archive.archive_pages(z.namelist())


# ---------------------------------------------------------------- page series convergence & Better copy


def _seed_page_convergence_series(world: World) -> tuple[int, Image.Image, dict[str, int]]:
    """Seed a page series with drop, band, both, white+drop, clean, busy, and adopted files."""
    sid, _ = _create_series(world, PAGE_SERIES, layout="pages", page_aspect=[1.4], rules_key=PAGE_SERIES)
    story = [_png(_textured(10 + i, 200, 280)) for i in range(4)]

    credit_im = _textured(101, 200, 280)
    credit_sig = images.junk_key(credit_im)
    assert credit_sig is not None
    _add_decision(world, PAGE_SERIES, "page", credit_sig)

    banded_im = _banded_page(201, 202, where="bottom")
    bot_band = page_units.find_band(banded_im, 1.4, "bottom")
    assert bot_band is not None, "set up: bottom band must be detected"
    _add_decision(world, PAGE_SERIES, "band", bot_band["sig"])

    white_im = Image.new("RGB", (200, 280), (255, 255, 255))
    ids = {
        "drop": _add_file(
            world,
            sid,
            PAGE_SERIES,
            _make_cbz([("001.png", _png(credit_im)), *_numbered(story, start=2)], series=PAGE_SERIES, number="1"),
            number="1",
        ),
        "band": _add_file(
            world,
            sid,
            PAGE_SERIES,
            _make_cbz([*_numbered(story), ("005.jpg", _jpeg(banded_im))], series=PAGE_SERIES, number="2"),
            number="2",
        ),
        "both": _add_file(
            world,
            sid,
            PAGE_SERIES,
            _make_cbz(
                [("001.png", _png(credit_im)), *_numbered(story, start=2), ("006.jpg", _jpeg(banded_im))],
                series=PAGE_SERIES,
                number="3",
            ),
            number="3",
        ),
        "white": _add_file(
            world,
            sid,
            PAGE_SERIES,
            _make_cbz(
                [("001.png", _png(white_im)), ("002.png", _png(credit_im)), *_numbered(story, start=3)],
                series=PAGE_SERIES,
                number="4",
            ),
            number="4",
        ),
        "clean": _add_file(
            world, sid, PAGE_SERIES, _make_cbz(_numbered(story), series=PAGE_SERIES, number="5"), number="5"
        ),
        "busy": _add_file(
            world,
            sid,
            PAGE_SERIES,
            _make_cbz([("001.png", _png(credit_im)), *_numbered(story, start=2)], series=PAGE_SERIES, number="6"),
            number="6",
            pending_error="stuck",
        ),
        "adopted": _add_file(
            world,
            sid,
            PAGE_SERIES,
            _make_cbz([("001.png", _png(credit_im)), *_numbered(story, start=2)], series=PAGE_SERIES, number="7"),
            number="7",
            origin="library",
        ),
    }
    return sid, credit_im, ids


def _download_wider_page_ch1(world: World, sid: int, credit_im: Image.Image) -> None:
    """Download a 240px wider Ch.1 carrying `credit_im` and run it through intake/process/export."""
    mid = world.manga(PAGE_SERIES)
    with closing(db.connect(world.cfg)) as conn, db.transaction(conn):
        conn.execute(
            "INSERT INTO suwayomi_manga (manga_id, source_id, title, series_id) VALUES (%s, '1', %s, %s)",
            (mid, PAGE_SERIES, sid),
        )
    wider_credit = credit_im.resize((240, 336), Image.Resampling.LANCZOS)
    wider_story = [_png(_textured(300 + i, 240, 336)) for i in range(4)]
    wider_cbz = _make_cbz(
        [("001.png", _png(wider_credit)), *_numbered(wider_story, start=2)],
        series=PAGE_SERIES,
        number="1",
        with_comicinfo=False,
    )
    world.download(mid, "Chapter 1", scanlator="BetterGrp", data=wider_cbz)
    through(world)


@pytest.mark.skip(reason="ported in Phase 7")
@budget(load="db", seconds=60)
def test_page_series_two_export_convergence_white_end_excluded_and_better_copy(world):
    """Page series converges in 2 sweeps/exports; white ends excluded; no decisions written; Better copy passes."""
    sid, credit_im, ids = _seed_page_convergence_series(world)
    f_drop, f_band, f_both, f_white = ids["drop"], ids["band"], ids["both"], ids["white"]
    f_clean, f_busy, f_adopted = ids["clean"], ids["busy"], ids["adopted"]

    acts_before = len(world.rows("SELECT id FROM junk_act"))
    decisions_before = len(world.rows("SELECT id FROM junk_decision"))

    lines1 = _run_sweep(world, sid)
    by_id = {int(ln.split()[1]): ln for ln in lines1[:-1]}
    assert set(by_id) == {f_drop, f_band, f_both, f_white, f_busy, f_adopted}, lines1
    assert f_clean not in by_id, "clean file must not be listed"
    assert by_id[f_drop].endswith("-> queued"), by_id[f_drop]
    assert by_id[f_band].endswith("-> queued"), by_id[f_band]
    assert by_id[f_both].endswith("-> queued page removal (bands and blanks wait for next sweep after export)"), by_id[
        f_both
    ]
    assert by_id[f_white].endswith("-> queued"), by_id[f_white]
    assert "[busy]" in by_id[f_busy], by_id[f_busy]
    assert "-> queued" not in by_id[f_busy], by_id[f_busy]
    assert "[adopted]" in by_id[f_adopted], by_id[f_adopted]
    assert "-> queued" not in by_id[f_adopted], by_id[f_adopted]
    assert lines1[-1] == (
        f"files 7, queued 4, capped 0, refused 0, busy 1, adopted 1, unreadable 0, problems 0; {TOTAL_SUFFIX}"
    )

    assert len(world.rows("SELECT id FROM junk_act")) == acts_before, "rewrite sweep writes no junk_act"
    assert len(world.rows("SELECT id FROM junk_decision")) == decisions_before, "rewrite sweep writes no decisions"
    assert (
        file_row(world, f_drop)["pending_junk"],
        file_row(world, f_band)["pending_junk"],
        file_row(world, f_both)["pending_junk"],
        file_row(world, f_white)["pending_removed"],
        file_row(world, f_white)["pending_junk"],
    ) == (1.0, None, 1.0, [1], 1.0)

    _settle(world)
    assert (
        file_row(world, f_drop)["junk"],
        file_row(world, f_band)["junk"],
        file_row(world, f_both)["junk"],
        file_row(world, f_white)["junk"],
    ) == (1.0, 0.0, 1.0, 1.0)
    assert len(_member_names(config.to_local(world.cfg, file_row(world, f_white)["library_path"]))) == 5, (
        "white end kept, credit dropped: 6 -> 5 pages"
    )

    elig = [f_drop, f_band, f_both, f_white, f_clean]
    js1 = _junk_sweep(world, sid, elig)
    assert len(js1) == 2, js1
    assert f"file {f_both} " in js1[0], js1
    assert "bottom band" in js1[0], js1

    lines2 = _run_sweep(world, sid, elig)
    assert len(lines2) == 2, lines2
    assert f"file {f_both} " in lines2[0], lines2
    assert lines2[0].endswith("-> queued"), lines2
    assert file_row(world, f_both)["pending_junk"] is None
    _settle(world)
    assert file_row(world, f_both)["junk"] == 1.0, "band crop keeps junk at 1.0"
    assert _junk_sweep(world, sid, elig) == [f"files 5, with junk 0, busy 0, adopted 0, unreadable 0; {TOTAL_SUFFIX}"]

    _download_wider_page_ch1(world, sid, credit_im)
    assert file_row(world, f_drop)["median_page_width"] == 240, (
        "wider later download dropping the same credit page must be judged Better after sweep settle"
    )


# ---------------------------------------------------------------- strip series: final cut, matched_units, Better copy


def _seed_strip_sweep_series(world: World) -> tuple[int, int, int, Image.Image, Image.Image, float, float]:
    """Seed a strip series with head+short-tail blocks (and join_rule gap) plus a hard-joined probe file."""
    sid, _ = _create_series(world, STRIP_SERIES, layout="strip", rules_key=STRIP_SERIES)
    w = 200
    card = Image.new("RGB", (w, 300), (240, 240, 240))
    for band_y in range(0, 300, 30):
        shade = 40 if (band_y // 30) % 2 == 0 else 190
        card.paste(Image.new("RGB", (w, 24), (shade, shade, shade)), (0, band_y))
    card.paste(Image.new("RGB", (80, 120), (30, 80, 180)), (20, 40))
    card.paste(Image.new("RGB", (60, 100), (180, 50, 40)), (120, 160))
    short_tail = Image.new("RGB", (w, 25), (220, 220, 220))
    short_tail.paste(Image.new("RGB", (70, 18), (40, 40, 40)), (15, 3))
    short_tail.paste(Image.new("RGB", (60, 18), (150, 40, 40)), (115, 4))
    im1 = Image.new("RGB", (w, 1995), (255, 255, 255))
    im1.paste(card, (0, 0))
    im1.paste(_textured(1002, w, 1600), (0, 340))
    im1.paste(short_tail, (0, 1970))
    f_blocks = _add_file(
        world,
        sid,
        STRIP_SERIES,
        _make_cbz(
            [("001.avif", _avif(im1.crop((0, 0, w, 1000)))), ("002.avif", _avif(im1.crop((0, 1000, w, 1995))))],
            series=STRIP_SERIES,
            number="1",
        ),
        number="1",
    )
    sc1 = strip_cut.scan_edges(config.to_local(world.cfg, file_row(world, f_blocks)["library_path"]))
    head_blk = next(b for b in sc1["blocks"] if b["where"] == "head" and b["start"] < 200)
    assert len(sc1["short"]) == 1, f"set up: expected 1 short tail block, got {sc1['short']}"
    short_blk = sc1["short"][0]
    _add_decision(world, STRIP_SERIES, "block", head_blk["sig"])
    _add_decision(world, STRIP_SERIES, "block", short_blk["sig"])

    im2 = _strip_image(w, [("dark", 160, 2001), ("light", 2000, 2002)])
    f_probe = _add_file(
        world,
        sid,
        STRIP_SERIES,
        _make_cbz([("001.png", _png(im2))], series=STRIP_SERIES, number="2"),
        number="2",
    )
    sc2 = strip_cut.scan_edges(config.to_local(world.cfg, file_row(world, f_probe)["library_path"]))
    joined_blk = next(b for b in sc2["blocks"] if b["joins"])
    probe = next(j for j in joined_blk["joins"] if not j["uniform"])
    _add_decision(world, STRIP_SERIES, "block", joined_blk["sig"], verdict="keep")
    _add_decision(world, STRIP_SERIES, "probe", probe["sig"])

    want_blocks = ((head_blk["end"] - head_blk["start"]) + (short_blk["end"] - short_blk["start"])) * 1000 / w
    want_probe = (probe["end"] - probe["start"]) * 1000 / w
    return sid, f_blocks, f_probe, card, short_tail, want_blocks, want_probe


@budget(load="db", seconds=60)
def test_strip_series_cuts_settled_ranges_counts_guaranteed_matched_units_and_better_copy(world):
    """Strip sweep cuts settled ranges (join_rule included), counts matched_units only, and lets Better copy pass."""
    sid, f_blocks, f_probe, card, short_tail, want_blocks_junk, want_probe_junk = _seed_strip_sweep_series(world)

    acts_before = len(world.rows("SELECT id FROM junk_act"))
    lines = _run_sweep(world, sid)
    by_id = {int(ln.split()[1]): ln for ln in lines[:-1]}
    assert set(by_id) == {f_blocks, f_probe}, lines
    assert by_id[f_blocks].endswith("-> queued"), by_id[f_blocks]
    assert by_id[f_probe].endswith("-> queued"), by_id[f_probe]
    assert lines[-1] == (
        f"files 2, queued 2, capped 0, refused 0, busy 0, adopted 0, unreadable 0, problems 0; {TOTAL_SUFFIX}"
    )
    assert len(world.rows("SELECT id FROM junk_act")) == acts_before, "strip sweep writes no junk_act"

    assert file_row(world, f_blocks)["pending_junk"] == pytest.approx(want_blocks_junk, abs=0.1), (
        "pending_junk must count matched_units only, excluding join_rule blank rows"
    )
    assert file_row(world, f_probe)["pending_junk"] == pytest.approx(want_probe_junk, abs=0.1)

    _settle(world)
    assert file_row(world, f_blocks)["junk"] == pytest.approx(want_blocks_junk, abs=0.1)
    assert file_row(world, f_probe)["junk"] == pytest.approx(want_probe_junk, abs=0.1)

    laid_after = strip_cut.read_strip(config.to_local(world.cfg, file_row(world, f_blocks)["library_path"]))
    assert laid_after.height < 1995 - 325, f"join_rule blank rows must be cut too, got height {laid_after.height}"
    assert _junk_sweep(world, sid) == [f"files 2, with junk 0, busy 0, adopted 0, unreadable 0; {TOTAL_SUFFIX}"]

    mid = world.manga(STRIP_SERIES)
    with closing(db.connect(world.cfg)) as conn, db.transaction(conn):
        conn.execute(
            "INSERT INTO suwayomi_manga (manga_id, source_id, title, series_id) VALUES (%s, '1', %s, %s)",
            (mid, STRIP_SERIES, sid),
        )
    wider_card = card.resize((240, 360), Image.Resampling.LANCZOS)
    wider_short = short_tail.resize((240, 30), Image.Resampling.LANCZOS)
    w_s1 = Image.new("RGB", (240, 1200), (255, 255, 255))
    w_s1.paste(wider_card, (0, 0))
    w_s1.paste(_textured(1004, 240, 792), (0, 408))
    w_s2 = Image.new("RGB", (240, 1194), (255, 255, 255))
    w_s2.paste(_textured(1005, 240, 1128), (0, 0))
    w_s2.paste(wider_short, (0, 1164))
    wider_cbz = _make_cbz(
        [("001.png", _png(w_s1)), ("002.png", _png(w_s2))],
        series=STRIP_SERIES,
        number="1",
        with_comicinfo=False,
    )
    world.download(mid, "Chapter 1", scanlator="BetterGrp", data=wider_cbz)
    through(world)
    assert file_row(world, f_blocks)["median_page_width"] == 240, (
        "wider later download dropping the same card must be judged Better after strip sweep settle"
    )


# ---------------------------------------------------------------- enclosing-block margin guarantee (Finding 1)


@budget(load="db", seconds=45)
def test_strip_probe_inside_margin_whose_enclosing_block_straddles_margin_adds_zero_pending_junk(world):
    """A probe inside margin whose enclosing edge block straddles margin is cut cleanly with 0 pending_junk."""
    sid, _ = _create_series(world, STRIP_SERIES, layout="strip", rules_key=STRIP_SERIES)
    w = 500
    # 6 slices x 2000px = 12000px tall (lib_strip_length = 24000).
    # Stored strip_length = 28000 -> lost_norm = 4000 -> shift_px = 2000 -> guaranteed margin = 4000.
    # Head edge block runs [0, 4500) (inside library EDGE_PX=6000, straddles margin=4000!):
    # hard-joined dark head probe [0, 400) (end 400 <= margin 4000) + light story [400, 4500) (end 4500 > 4000).
    im_head = _strip_image(w, [("dark", 400, 3001), ("light", 4100, 3002), ("gap", 40, 0), ("block", 1460, 3003)])
    s0 = im_head.crop((0, 0, w, 2000))
    s1 = im_head.crop((0, 2000, w, 4000))
    s2 = im_head.crop((0, 4000, w, 6000))
    s3 = _strip_image(w, [("gap", 40, 0), ("block", 1960, 3004)])
    s4 = _strip_image(w, [("gap", 40, 0), ("block", 1960, 3005)])
    s5 = _strip_image(w, [("gap", 40, 0), ("block", 1960, 3006)])

    fid = _add_file(
        world,
        sid,
        STRIP_SERIES,
        _make_cbz(
            [(f"{i + 1:03d}.png", _png(im)) for i, im in enumerate((s0, s1, s2, s3, s4, s5))],
            series=STRIP_SERIES,
            number="1",
        ),
        number="1",
        junk=4000.0,
        strip_length=28000,
    )
    sc = strip_cut.scan_edges(config.to_local(world.cfg, file_row(world, fid)["library_path"]))
    enclosing = next(b for b in sc["blocks"] if b["start"] == 0 and b["joins"])
    assert enclosing["end"] > 4000, f"set up: enclosing block must straddle margin=4000, got {enclosing['end']}"
    probe = next(j for j in enclosing["joins"] if not j["uniform"])
    assert probe["end"] <= 4000, f"set up: probe must lie inside margin=4000, got {probe['end']}"
    _add_decision(world, STRIP_SERIES, "block", enclosing["sig"], verdict="keep")
    _add_decision(world, STRIP_SERIES, "probe", probe["sig"])

    lines = _run_sweep(world, sid)
    assert len(lines) == 2, lines
    assert lines[0].endswith("-> queued"), lines
    row = file_row(world, fid)
    assert row["pending_path"] is not None, "probe must still be queued for cutting"
    assert row["pending_junk"] is None, (
        "probe inside margin whose enclosing edge block straddles margin must add 0 to pending_junk"
    )


# ---------------------------------------------------------------- exact-box crop & box/range boundary refusals


@budget(load="db", seconds=30)
def test_exact_box_crop_honors_find_band_box_and_refuses_invalid_boxes(world):
    """run_boxes crops at find_band's exact box even when offered_band would snap elsewhere; refuses invalid boxes."""
    sid, _ = _create_series(world, PAGE_SERIES, layout="pages", page_aspect=[1.4], rules_key=PAGE_SERIES)
    # Build a 200x360 page with a white gutter at rows 280..300 and crop at an exact custom box
    # (0, 0, 200, 270) inside story where offered_band(bottom, 270) snaps to the 280..300 gutter.
    w = 200
    im = Image.new("RGB", (w, 360), (255, 255, 255))
    im.paste(_textured(4001, w, 280), (0, 0))
    im.paste(_textured(4002, w, 60), (0, 300))
    # Verify offered_band at row 270 snaps away from 270 (to the white gutter at 280..300)
    snapped = page_units.offered_band(im, page_units.BandOffer("bottom", 270))
    assert snapped is not None, "set up: offered_band(bottom, 270) should find the nearby gutter"
    assert snapped["cut"] != 270, f"set up: offered_band(bottom, 270) should snap away from 270, got {snapped}"
    exact_box: images.Box = (0, 0, w, 270)
    story = [_png(_textured(4010 + i, w, 280)) for i in range(3)]
    fid = _add_file(
        world,
        sid,
        PAGE_SERIES,
        _make_cbz(
            [("000_cover.png", _png(_textured(4099, w, 280))), *_numbered(story), ("004.jpg", _jpeg(im))],
            series=PAGE_SERIES,
            number="1",
        ),
        number="1",
    )

    with closing(db.connect(world.cfg)) as conn:
        ctx = world.context(conn, "export")
        swept = file_row(world, fid)
        batch = page_removal.SweepBatch(swept_row=swept, listing=None, cap=10)
        # Invalid boxes must all raise CommandError
        for bad_boxes, why in [
            ({}, "empty boxes"),
            ({99: exact_box}, "out-of-range page"),
            ({0: exact_box}, "cover-named page"),
            ({4: (10, 0, w, 260)}, "x0 != 0"),
            ({4: (0, 0, w - 1, 260)}, "x1 != width"),
            ({4: (0, 260, w, 260)}, "y0 >= y1"),
            ({4: (0, 0, w, 361)}, "y1 > height"),
            ({4: (0, 0, w, 10)}, "shorter than band_min_px"),
            ({4: (0, 0, w, 360)}, "no-op full-height box"),
        ]:
            with pytest.raises(errors.CommandError):
                page_crop.run_boxes(ctx, fid, page_crop.BoxEdits(bad_boxes, (), "pages"), batch)
            assert _staged_files(world) == [], f"failed {why} must leave staging empty"

        # Exact box succeeds and produces exact height 270 (NOT snapped cut 280..300)
        page_crop.run_boxes(ctx, fid, page_crop.BoxEdits({4: exact_box}, (), "pages"), batch)

    _settle(world)
    cbz_path = config.to_local(world.cfg, file_row(world, fid)["library_path"])
    with zipfile.ZipFile(cbz_path) as z:
        cropped_im = images.open_image(z.read("004.jpg"))[0]
    assert cropped_im.size == (w, 270), f"run_boxes must crop at exact box (200x270), got {cropped_im.size}"


@budget(load="db", seconds=20)
def test_strip_queue_from_sweep_refuses_bad_cut_ranges_and_zero_retention(world):
    """strip_cut.queue_from_sweep refuses empty, out-of-bounds, overlapping/unsorted ranges, and retention_days=0."""
    sid, _ = _create_series(world, STRIP_SERIES, layout="strip", rules_key=STRIP_SERIES)
    im = _strip_image(200, [("block", 1000, 4101)])
    fid = _add_file(
        world, sid, STRIP_SERIES, _make_cbz([("001.png", _png(im))], series=STRIP_SERIES, number="1"), number="1"
    )
    swept = file_row(world, fid)
    batch = page_removal.SweepBatch(swept_row=swept, listing=None, cap=10)
    with closing(db.connect(world.cfg)) as conn:
        ctx = world.context(conn, "export")
        for bad_ranges in [[], [(-1, 100)], [(100, 100)], [(0, 1001)], [(0, 200), (150, 300)], [(200, 300), (0, 100)]]:
            with pytest.raises(errors.CommandError):
                strip_cut.queue_from_sweep(ctx, fid, bad_ranges, [], batch)
        world.cfg["export"]["retention_days"] = 0
        with pytest.raises(workflow.Refused, match="retention_days"):
            strip_cut.queue_from_sweep(ctx, fid, [(0, 100)], [], batch)


# ---------------------------------------------------------------- concurrent UNCHANGED guard (Finding 3)


@budget(load="db", seconds=30)
def test_concurrent_unchanged_file_replacement_refused_cleanly(world):
    """If a file changes (UNCHANGED columns) after open_sweep's snapshot, all 3 sweep entry points refuse cleanly."""
    sid_p, _ = _create_series(world, PAGE_SERIES, layout="pages", page_aspect=[1.4], rules_key=PAGE_SERIES)
    story = [_png(_textured(5000 + i, 200, 280)) for i in range(4)]
    credit = _textured(5010, 200, 280)
    sig = images.junk_key(credit)
    assert sig is not None
    _add_decision(world, PAGE_SERIES, "page", sig)
    banded = _banded_page(5020, 5021, where="bottom")
    band = page_units.find_band(banded, 1.4, "bottom")
    assert band is not None
    _add_decision(world, PAGE_SERIES, "band", band["sig"])

    f_drop = _add_file(
        world,
        sid_p,
        PAGE_SERIES,
        _make_cbz([("001.png", _png(credit)), *_numbered(story, start=2)], series=PAGE_SERIES, number="1"),
        number="1",
    )
    f_band = _add_file(
        world,
        sid_p,
        PAGE_SERIES,
        _make_cbz([*_numbered(story), ("005.jpg", _jpeg(banded))], series=PAGE_SERIES, number="2"),
        number="2",
    )

    sid_s, _ = _create_series(world, STRIP_SERIES, layout="strip", rules_key=STRIP_SERIES)
    im_s = _strip_image(200, [("block", 200, 5030), ("gap", 30, 0), ("block", 1500, 5031)])
    f_strip = _add_file(
        world, sid_s, STRIP_SERIES, _make_cbz([("001.png", _png(im_s))], series=STRIP_SERIES, number="1"), number="1"
    )
    sc_s = strip_cut.scan_edges(config.to_local(world.cfg, file_row(world, f_strip)["library_path"]))
    _add_decision(world, STRIP_SERIES, "block", sc_s["blocks"][0]["sig"])

    with closing(db.connect(world.cfg)) as conn:
        _, p_entries = junk_sweep.open_sweep(world.cfg, conn, sid_p, None, junk_sweep.SweepOptions(require_kavita=True))
        p_by_id = {e.file.id: e for e in p_entries}
        _, s_entries = junk_sweep.open_sweep(world.cfg, conn, sid_s, None, junk_sweep.SweepOptions(require_kavita=True))
        s_entry = next(iter(s_entries))

        # Simulate concurrent export replace + re-index changing size & previous
        with db.transaction(conn):
            conn.execute(
                "UPDATE published_file SET size = size + 99, previous = 'retention/old.cbz' WHERE id = ANY(%s)",
                ([f_drop, f_band, f_strip],),
            )

        ctx = world.context(conn, "export")
        with pytest.raises(errors.CommandError, match="changed since it was read"):
            page_removal.queue_from_sweep(
                ctx,
                f_drop,
                p_by_id[f_drop].drop_pages,
                page_removal.SweepBatch(p_by_id[f_drop].file.row, None, cap=10),
            )
        with pytest.raises(errors.CommandError, match="changed since it was read"):
            page_crop.run_boxes(
                ctx,
                f_band,
                page_crop.BoxEdits(dict(p_by_id[f_band].band_crops), (), "pages"),
                page_removal.SweepBatch(p_by_id[f_band].file.row, None, cap=10),
            )
        with pytest.raises(errors.CommandError, match="changed since it was read"):
            strip_cut.queue_from_sweep(
                ctx,
                f_strip,
                s_entry.cut_ranges,
                s_entry.matched_units,
                page_removal.SweepBatch(s_entry.file.row, None, cap=10),
            )
    assert _staged_files(world) == [], "refused concurrent change must leave staging clean"
    for fid in (f_drop, f_band, f_strip):
        assert file_row(world, fid)["pending_path"] is None


# ---------------------------------------------------------------- cap & concurrent cap fill


@budget(load="db", seconds=30)
def test_cap_counts_open_rewrites_and_pending_files_and_concurrent_cap_fill_cleans_staging(world, monkeypatch):
    """Cap counts OPEN_REWRITES + pending_path; stops queueing at cap (exit 0); concurrent fill cleans staging."""
    world.cfg["export"]["rewrites_open"] = 3
    sid, _ = _create_series(world, PAGE_SERIES, layout="pages", page_aspect=[1.4], rules_key=PAGE_SERIES)
    story = [_png(_textured(6000 + i, 200, 280)) for i in range(4)]
    credit = _textured(6010, 200, 280)
    sig = images.junk_key(credit)
    assert sig is not None
    _add_decision(world, PAGE_SERIES, "page", sig)
    junk_cbz = _make_cbz([("001.png", _png(credit)), *_numbered(story, start=2)], series=PAGE_SERIES)

    f_open_ch = _add_file(
        world, sid, PAGE_SERIES, _make_cbz(_numbered(story), series=PAGE_SERIES, number="1"), number="1"
    )
    f_pending = _add_file(
        world, sid, PAGE_SERIES, _make_cbz(_numbered(story), series=PAGE_SERIES, number="2"), number="2"
    )
    f_q1 = _add_file(world, sid, PAGE_SERIES, junk_cbz, number="3")
    f_q2 = _add_file(world, sid, PAGE_SERIES, junk_cbz, number="4")

    # 1 open rewrite chapter + 1 published_file with pending_path IS NOT NULL -> in_flight_count == 2
    with closing(db.connect(world.cfg)) as conn:
        ch_id = add_chapter(conn, sid, "rw1", "comicinfo", number=1, kind="rewrite")
        pend_row = file_row(world, f_pending)
        with db.transaction(conn):
            conn.execute("UPDATE chapter SET published_file_id = %s WHERE id = %s", (f_open_ch, ch_id))
            rewrite.queue_pending(
                conn,
                f_pending,
                rewrite.Pending(
                    path=pend_row["library_path"],
                    staged="staging/x.cbz",
                    size=10,
                    volume=None,
                    volume_source=None,
                    cover=None,
                    pages_read=0,
                    old_pages=4,
                    new_pages=4,
                    page_shift=0,
                    kavita_modified="2026-12-01T00:00:00Z",
                    carry_cover=False,
                    copy=None,
                    title="Chapter 2",
                    unedited=None,
                    removed=[],
                ),
            )
        assert rewrite.in_flight_count(conn) == 2, "in_flight_count must sum OPEN_REWRITES (1) + pending_path (1)"

    lines = _run_sweep(world, sid, [f_q1, f_q2])
    assert len(lines) == 3, lines
    assert f"file {f_q1} " in lines[0], lines[0]
    assert lines[0].endswith("-> queued"), lines[0]
    assert f"file {f_q2} " in lines[1], lines[1]
    assert lines[1].endswith("-> not queued: cap"), lines[1]
    assert lines[2] == (
        f"files 2, queued 1, capped 1, refused 0, busy 0, adopted 0, unreadable 0, problems 0; {TOTAL_SUFFIX}"
    )

    # Now simulate concurrent cap fill inside the transaction for a 3rd file
    world.cfg["export"]["rewrites_open"] = 4  # room for 1 before tx (currently 3)
    f_q3 = _add_file(world, sid, PAGE_SERIES, junk_cbz, number="5")
    real_count = rewrite.in_flight_count
    calls = {"n": 0}

    def race_count(conn):
        calls["n"] += 1
        # 1st call is pre-check in rewrite_sweep (returns 3 < 4); 2nd call is inside db.transaction (returns 4 >= 4!)
        return real_count(conn) if calls["n"] == 1 else 4

    monkeypatch.setattr(rewrite, "in_flight_count", race_count)
    lines_race = _run_sweep(world, sid, [f_q3])
    assert len(lines_race) == 2, lines_race
    assert f"file {f_q3} " in lines_race[0], lines_race[0]
    assert lines_race[0].endswith("-> not queued: cap"), lines_race[0]
    assert lines_race[1] == (
        f"files 1, queued 0, capped 1, refused 0, busy 0, adopted 0, unreadable 0, problems 0; {TOTAL_SUFFIX}"
    )
    assert file_row(world, f_q3)["pending_path"] is None
    assert not [p for p in _staged_files(world) if p.startswith(f"remove-{f_q3}-")], (
        "concurrent CapReachedError must unlink staged copy"
    )


# ---------------------------------------------------------------- cost: 1 Kavita listing, 1 lazy encoder, fail-fast


def _seed_cost_files(world: World) -> tuple[int, dict[str, list[int]]]:
    """Seed AVIF band, JPEG/WebP band, page-drop, clean, and fail-fast files for cost/resource tests."""
    sid, _ = _create_series(world, PAGE_SERIES, layout="pages", page_aspect=[1.4], rules_key=PAGE_SERIES)
    story = [_png(_textured(7000 + i, 200, 280)) for i in range(4)]
    banded = _banded_page(7010, 7011, where="bottom")
    bot = page_units.find_band(banded, 1.4, "bottom")
    assert bot is not None
    _add_decision(world, PAGE_SERIES, "band", bot["sig"])
    credit = _textured(7020, 200, 280)
    credit_sig = images.junk_key(credit)
    assert credit_sig is not None
    _add_decision(world, PAGE_SERIES, "page", credit_sig)

    avif_ids = [
        _add_file(
            world,
            sid,
            PAGE_SERIES,
            _make_cbz([*_numbered(story), ("005.avif", _avif(banded))], series=PAGE_SERIES, number=str(i)),
            number=str(i),
        )
        for i in range(1, 4)
    ]
    pillow_ids = [
        _add_file(
            world,
            sid,
            PAGE_SERIES,
            _make_cbz(
                [*_numbered(story), ("005.jpg", _jpeg(banded)) if i == 4 else ("005.webp", _webp_lossy(banded))],
                series=PAGE_SERIES,
                number=str(i),
            ),
            number=str(i),
        )
        for i in range(4, 6)
    ]
    drop_ids = [
        _add_file(
            world,
            sid,
            PAGE_SERIES,
            _make_cbz([("001.png", _png(credit)), *_numbered(story, start=2)], series=PAGE_SERIES, number=str(i)),
            number=str(i),
        )
        for i in range(6, 8)
    ]
    clean_id = _add_file(
        world, sid, PAGE_SERIES, _make_cbz(_numbered(story), series=PAGE_SERIES, number="8"), number="8"
    )
    ff_ids = [
        _add_file(
            world,
            sid,
            PAGE_SERIES,
            _make_cbz([("001.png", _png(credit)), *_numbered(story, start=2)], series=PAGE_SERIES, number=str(i)),
            number=str(i),
        )
        for i in range(10, 13)
    ]
    return sid, {"avif": avif_ids, "pillow": pillow_ids, "drop": drop_ids, "clean": [clean_id], "ff": ff_ids}


@budget(load="db", seconds=45)
def test_cost_one_kavita_listing_one_lazy_encoder_zero_when_unneeded_and_fail_fast_unreachable(world, monkeypatch):
    """1 Kavita listing & 1 lazy Encoder for 3 AVIF crops; 0 Encoder on drops/JPEG/WebP; 0 Kavita on cap/clean."""
    sid, groups = _seed_cost_files(world)

    counts = {"kavita": 0, "enter": 0, "exit": 0}
    real_series_files = world.kavita.series_files

    def spy_series_files(kid):
        counts["kavita"] += 1
        return real_series_files(kid)

    monkeypatch.setattr(world.kavita, "series_files", spy_series_files)
    real_encoder = convert.encoder

    @contextmanager
    def spy_encoder(cfg):
        counts["enter"] += 1
        with real_encoder(cfg) as enc:
            try:
                yield enc
            finally:
                counts["exit"] += 1

    monkeypatch.setattr(convert, "encoder", spy_encoder)

    # 1. 0 files with junk -> 0 Kavita calls, 0 Encoder
    lines_clean = _run_sweep(world, sid, groups["clean"])
    assert len(lines_clean) == 1
    assert "queued 0" in lines_clean[0]
    assert (counts["kavita"], counts["enter"]) == (0, 0)

    # 2. Cap already full (rewrites_open = 0) -> 0 Kavita calls, 0 Encoder
    world.cfg["export"]["rewrites_open"] = 0
    lines_cap = _run_sweep(world, sid, groups["avif"])
    assert "capped 3" in lines_cap[-1]
    assert (counts["kavita"], counts["enter"]) == (0, 0)
    world.cfg["export"]["rewrites_open"] = 20

    # 3. 2 page-drop files -> 1 Kavita call, 0 Encoder
    lines_drop = _run_sweep(world, sid, groups["drop"])
    assert "queued 2" in lines_drop[-1]
    assert (counts["kavita"], counts["enter"]) == (1, 0)

    # 4. 2 JPEG/WebP band files -> 1 Kavita call, 0 Encoder
    counts["kavita"] = 0
    lines_pillow = _run_sweep(world, sid, groups["pillow"])
    assert "queued 2" in lines_pillow[-1]
    assert (counts["kavita"], counts["enter"]) == (1, 0)

    # 5. 3 AVIF band files -> 1 Kavita call, 1 Encoder entered AND cleanly exited
    counts["kavita"] = 0
    lines_avif = _run_sweep(world, sid, groups["avif"])
    assert "queued 3" in lines_avif[-1]
    assert counts["kavita"] == 1, f"expected 1 Kavita listing for 3 files, got {counts['kavita']}"
    assert (counts["enter"], counts["exit"]) == (1, 1), f"expected 1 lazy Encoder, got {counts}"


@budget(load="db", seconds=20)
def test_fail_fast_on_kavita_unreachable_skips_remaining_files_and_cleans_scratch(world, monkeypatch):
    """When Kavita is Unreachable on file #1, rewrite sweep stops without scanning files #2/#3 and cleans scratch."""
    sid, groups = _seed_cost_files(world)
    ff_ids = groups["ff"]
    ff_paths = {config.to_local(world.cfg, file_row(world, fid)["library_path"]): fid for fid in ff_ids}
    touched: list[int] = []
    real_exists = errors.exists

    def spy_exists(path):
        if path in ff_paths:
            touched.append(ff_paths[path])
        return real_exists(path)

    monkeypatch.setattr(errors, "exists", spy_exists)

    def boom_kavita(_kid):
        svc, msg = "kavita", "connection refused"
        raise errors.Unreachable(svc, msg)

    monkeypatch.setattr(world.kavita, "series_files", boom_kavita)
    with pytest.raises(errors.Unreachable):
        _run_sweep(world, sid, ff_ids)
    assert set(touched) == {ff_ids[0]}, f"must fail fast on file #1 without scanning remaining files, touched {touched}"
    sweep_scratch = config.abs_path(world.cfg["paths"]["scratch"]) / junk_sweep.FOLDER
    assert not sweep_scratch.exists() or not any(sweep_scratch.iterdir()), "scratch dir must be cleaned on Unreachable"


# ---------------------------------------------------------------- per-file refusals, unreadable, problems, HttpError


@budget(load="db", seconds=45)
def test_per_file_refusals_unreadable_and_problems_print_all_lines_and_total_then_exit_1(
    world, tmp_path, monkeypatch, capsys
):
    """Per-file refusals, unreadable, and problems print all lines + total before exit 1; valid files still queue."""
    sid, _ = _create_series(world, PAGE_SERIES, layout="pages", page_aspect=[1.4], rules_key=PAGE_SERIES)
    story = [_png(_textured(8000 + i, 200, 280)) for i in range(3)]
    credit = _textured(8010, 200, 280)
    credit_sig = images.junk_key(credit)
    assert credit_sig is not None
    _add_decision(world, PAGE_SERIES, "page", credit_sig)
    banded = _banded_page(8020, 8021, where="bottom")
    bot = page_units.find_band(banded, 1.4, "bottom")
    assert bot is not None
    _add_decision(world, PAGE_SERIES, "band", bot["sig"])

    # 1. Valid eligible file -> queues cleanly
    f_ok = _add_file(
        world,
        sid,
        PAGE_SERIES,
        _make_cbz([("001.png", _png(credit)), *_numbered(story, start=2)], series=PAGE_SERIES, number="1"),
        number="1",
    )
    # 2. Disallowed format (GIF banded page) -> refused (CommandError)
    f_gif = _add_file(
        world,
        sid,
        PAGE_SERIES,
        _make_cbz([*_numbered(story), ("004.gif", _gif(banded))], series=PAGE_SERIES, number="2"),
        number="2",
    )
    # 3. Kavita page-count mismatch -> refused (CommandError)
    f_mismatch = _add_file(
        world,
        sid,
        PAGE_SERIES,
        _make_cbz([("001.png", _png(credit)), *_numbered(story, start=2)], series=PAGE_SERIES, number="3"),
        number="3",
    )
    # 4. Corrupt unreadable CBZ -> unreadable
    f_corrupt = _add_file(world, sid, PAGE_SERIES, b"not a zip", number="4", scan_kavita=False)
    # 5. DROPS_EVERY_PAGE -> problem
    f_problem = _add_file(
        world,
        sid,
        PAGE_SERIES,
        _make_cbz([("001.png", _png(credit))], series=PAGE_SERIES, number="5"),
        number="5",
    )

    real_series_files = world.kavita.series_files
    mismatch_path = config.to_local(world.cfg, file_row(world, f_mismatch)["library_path"])

    def skewed_listing(kid):
        files = real_series_files(kid)
        return [{**f, "pages": f["pages"] + 5} if f["path"] == mismatch_path else f for f in files]

    monkeypatch.setattr(world.kavita, "series_files", skewed_listing)

    code, out, _err = _run_cli(world, tmp_path, monkeypatch, capsys, str(sid))
    assert code == 1, f"expected exit 1 on refused/unreadable/problem, got {code}\nout={out}"
    lines = out.strip().splitlines()
    by_id = {int(ln.split()[1]): ln for ln in lines[:-1]}
    assert set(by_id) == {f_ok, f_gif, f_mismatch, f_corrupt, f_problem}, lines
    assert by_id[f_ok].endswith("-> queued"), by_id[f_ok]
    assert "-> not queued:" in by_id[f_gif], by_id[f_gif]
    assert "GIF" in by_id[f_gif], by_id[f_gif]
    assert "-> not queued:" in by_id[f_mismatch], by_id[f_mismatch]
    assert "Kavita lists" in by_id[f_mismatch], by_id[f_mismatch]
    assert "unreadable:" in by_id[f_corrupt], by_id[f_corrupt]
    assert "problem:" in by_id[f_problem], by_id[f_problem]
    assert lines[-1] == (
        f"files 5, queued 1, capped 0, refused 2, busy 0, adopted 0, unreadable 1, problems 1; {TOTAL_SUFFIX}"
    )
    assert file_row(world, f_ok)["pending_path"] is not None, "valid file must still be queued"

    # Strip missing ComicInfo.xml is also listed refused and exits 1
    sid_s, _ = _create_series(world, STRIP_SERIES, layout="strip", rules_key=STRIP_SERIES)
    im_s = _strip_image(200, [("block", 200, 8050), ("gap", 30, 0), ("block", 1500, 8051)])
    f_no_ci = _add_file(
        world,
        sid_s,
        STRIP_SERIES,
        _make_cbz([("001.png", _png(im_s))], series=STRIP_SERIES, number="1", with_comicinfo=False),
        number="1",
    )
    no_ci_path = config.to_local(world.cfg, file_row(world, f_no_ci)["library_path"])
    sc_s = strip_cut.scan_edges(no_ci_path, strip_cut.read_strip(no_ci_path, require_comicinfo=False))
    _add_decision(world, STRIP_SERIES, "block", sc_s["blocks"][0]["sig"])
    code_s, out_s, _ = _run_cli(world, tmp_path, monkeypatch, capsys, str(sid_s))
    assert code_s == 1
    assert "-> not queued:" in out_s, out_s
    assert "ComicInfo.xml" in out_s, out_s
    assert "refused 1" in out_s, out_s


@budget(load="db", seconds=30)
def test_kavita_http_error_cached_once_and_share_unreachable_leaves_earlier_queued_intact(
    world, tmp_path, monkeypatch, capsys
):
    """Kavita HttpError caches once for the series (exit 1); share Unreachable stops leaving file #1 queued."""
    sid, _ = _create_series(world, PAGE_SERIES, layout="pages", page_aspect=[1.4], rules_key=PAGE_SERIES)
    story = [_png(_textured(8500 + i, 200, 280)) for i in range(3)]
    credit = _textured(8510, 200, 280)
    sig = images.junk_key(credit)
    assert sig is not None
    _add_decision(world, PAGE_SERIES, "page", sig)
    junk_cbz = _make_cbz([("001.png", _png(credit)), *_numbered(story, start=2)], series=PAGE_SERIES)
    f1 = _add_file(world, sid, PAGE_SERIES, junk_cbz, number="1")
    f2 = _add_file(world, sid, PAGE_SERIES, junk_cbz, number="2")

    calls = 0

    def refuse_series(_kid):
        nonlocal calls
        calls += 1
        raise http.HttpError(500, "http://kavita/api", b"server error")

    monkeypatch.setattr(world.kavita, "series_files", refuse_series)
    code, out, _ = _run_cli(world, tmp_path, monkeypatch, capsys, str(sid))
    assert code == 1
    assert calls == 1, f"Kavita HttpError must be cached once per series, got {calls} calls"
    lines = out.strip().splitlines()
    assert len(lines) == 3, lines
    assert "not queued: Kavita refused" in lines[0], lines
    assert "not queued: Kavita refused" in lines[1], lines
    assert "refused 2" in lines[-1], lines[-1]

    # Now let file #1 queue cleanly, then drop the share on file #2
    monkeypatch.undo()
    real_exists = errors.exists
    f2_local = config.to_local(world.cfg, file_row(world, f2)["library_path"])

    def drop_on_f2(path):
        if path == f2_local:
            raise OSError(errno.ESTALE, "stale NFS handle")
        return real_exists(path)

    monkeypatch.setattr(errors, "exists", drop_on_f2)
    with pytest.raises(errors.Unreachable):
        _run_sweep(world, sid)
    assert file_row(world, f1)["pending_path"] is not None, "earlier queued file #1 must stay queued on Unreachable"
    assert file_row(world, f2)["pending_path"] is None


# ---------------------------------------------------------------- upfront exit-2 refusals


@budget(load="db", seconds=30)
def test_upfront_exit_2_refusals(world, tmp_path, monkeypatch, capsys):
    """Upfront refusals (retention_days=0, non-Kavita/bad series, override mismatch, bad --file) exit 2."""
    sid_ok, _ = _create_series(world, PAGE_SERIES, layout="pages", page_aspect=[1.4], rules_key=PAGE_SERIES)
    sid_other, _ = _create_series(world, "OtherSeries", layout="pages", page_aspect=[1.4], rules_key="OtherSeries")
    sid_no_kav, _ = _create_series(world, "NoKavita", layout="pages", rules_key="NoKavita", in_kavita=False)
    sid_oob, _ = _create_series(
        world, "OtherLib", layout="pages", rules_key="OtherLib", library_id=LIBRARY_ID + 99, in_kavita=False
    )
    with closing(db.connect(world.cfg)) as conn, db.transaction(conn):
        conn.execute("UPDATE series SET kavita_series_id = 999 WHERE id = %s", (sid_oob,))
    sid_held, _ = _create_series(world, "HeldSeries", layout="pages", rules_key="HeldSeries", status="needs_human")
    sid_nolay, _ = _create_series(world, "NoLayout", layout=None, rules_key="NoLayout")
    sid_nokey, _ = _create_series(world, "NoKey", layout="pages", rules_key=None)

    story = [_png(_textured(9000 + i, 200, 280)) for i in range(2)]
    cbz = _make_cbz(_numbered(story), series=PAGE_SERIES)
    f_ok = _add_file(world, sid_ok, PAGE_SERIES, cbz, number="1")
    f_unconf = _add_file(world, sid_ok, PAGE_SERIES, cbz, number="2", state="unconfirmed")
    f_other = _add_file(world, sid_other, "OtherSeries", cbz, number="1")

    # Override layout mismatch on sid_other
    ov_dir = config.abs_path(world.cfg["paths"]["naming_overrides"])
    ov_dir.mkdir(parents=True, exist_ok=True)
    (ov_dir / "OtherSeries.yaml").write_text("layout: strip\n", encoding="utf-8")

    # Guard: none of these exit-2 refusals should scan any CBZ!
    def fail_if_scanned(*_a, **_kw):
        msg = "upfront refusal must not scan any CBZ"
        raise AssertionError(msg)

    monkeypatch.setattr(junk_sweep, "_sweep_file", fail_if_scanned)

    cases = [
        ([str(sid_no_kav)], "not in Kavita"),
        (["999999"], "no series"),
        ([str(sid_oob)], "out of scope"),
        ([str(sid_held)], "needs_human"),
        ([str(sid_nolay)], "no layout"),
        ([str(sid_nokey)], "no rules key"),
        ([str(sid_other)], "override layout"),
        ([str(sid_ok), "--file", str(f_ok), str(f_ok)], "named twice"),
        ([str(sid_ok), "--file", "999999"], "no published file"),
        ([str(sid_ok), "--file", str(f_other)], "is in series"),
        ([str(sid_ok), "--file", str(f_unconf)], "not confirmed"),
    ]
    for argv, want in cases:
        code, _out, err = _run_cli(world, tmp_path, monkeypatch, capsys, *argv)
        assert code == 2, f"expected exit 2 for {argv}, got {code} (err={err})"
        assert want in err, f"expected {want!r} in stderr for {argv}, got {err!r}"

    # retention_days == 0 exits 2 upfront
    world.cfg["export"]["retention_days"] = 0
    code, _out, err = _run_cli(world, tmp_path, monkeypatch, capsys, str(sid_ok))
    assert code == 2, f"expected exit 2 at retention_days=0, got {code}"
    assert "retention_days" in err, err


@budget(load="db", seconds=90)
@pytest.mark.parametrize("layout", ["pages", "strip"])
def test_a_badge_decision_blanks_each_match_in_a_published_file(world, layout):
    """Each badge match the file keeps is listed by `junk sweep`; `rewrite sweep` paints it, nothing else.

    Page 1's mark sits on art (skipped, listed, left), page 2's on a plain black ground (its mark painted flat).
    """
    name = f"SweepBadge{layout.title()}"
    sid, _ = _create_series(world, name, layout=layout, rules_key=name)
    arrays = [inked(10 + i) if i in {1, 2} else np.asarray(manga_page(seed=10 + i)) for i in range(4)]
    x, y = INK_AT
    arrays[2] = np.asarray(manga_page(seed=12)).copy()
    arrays[2][y - 20 : y + INK.shape[0] + 20, x : x + INK.shape[1] + 20] = 0  # a plain ground around the mark
    arrays[2][y : y + INK.shape[0], x : x + INK.shape[1]] = INK
    members = _numbered([_png(Image.fromarray(a)) for a in arrays])
    fid = _add_file(world, sid, name, _make_cbz(members, series=name), number="1")
    named = (x + INK_BOX[0], y + INK_BOX[1], x + INK_BOX[2], y + INK_BOX[3])
    badge = badges.make(arrays[1], named, arrays[1].shape[1], None)
    _add_decision(world, name, "badge", badge.key_text())

    (listed, _total) = _junk_sweep(world, sid)
    *parts, sheet = listed.split(": ", 1)[1].split("; ")
    blanked = [part.split()[1] for part in parts if " badge blank " in part]
    skipped = [part.split()[1] for part in parts if " box skipped on art" in part]
    assert Path(sheet.removeprefix("matches sheet ")).is_file(), f"junk sweep keeps the file's matches sheet: {listed}"
    assert (blanked, skipped) == (["2"], ["1"]), f"each marked page's match is listed: {listed}"
    lines = _run_sweep(world, sid)
    assert lines[0].endswith("-> queued"), lines
    _settle(world)
    with zipfile.ZipFile(config.to_local(world.cfg, file_row(world, fid)["library_path"])) as z:
        after = [np.asarray(images.open_image(z.read(n))[0].convert("RGB")) for n, _ in members]
    (m,) = badges.find(arrays[2], [badge], arrays[2].shape[1]).matches
    want = images.paint_blank(arrays[2], m.box, m.fill, m.mask, flat=m.flat)
    assert (after[2] == want).all(), "page 2: the match is painted as paint_blank paints it, nothing else"
    assert (after[1] == arrays[1]).all(), "page 1's match, on art, is left"
    assert (after[0] == arrays[0]).all(), "an unmarked page stays as it was"
    assert (after[3] == arrays[3]).all(), "an unmarked page stays as it was"
    again, _total = _junk_sweep(world, sid)
    assert " badge blank " not in again, f"a blanked box holds no match: {again}"
    assert " box skipped on art" in again, f"a 2nd sweep lists the skipped one again: {again}"
