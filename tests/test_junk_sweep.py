"""`junk sweep` (SPEC "Junk decisions", decision commands): read-only sweep of a series' published files."""

import errno
import io
import json
import zipfile
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from manga_pipeline import archive, cli, comicinfo, config, db, names, workflow
from manga_pipeline.junk import badges, decision_store, groups, segment
from manga_pipeline.junk import sweep as junk_sweep

from tests import pages as fx
from tests.builders import add_series, config_file, present
from tests.timing import budget
from tests.world import LIBRARY_ID, World

PAGE_SERIES = "SweepPages"
STRIP_SERIES = "SweepStrip"
DECIDED_AT = "2026-12-01T00:00:00+00:00"


@pytest.fixture
def world(tmp_path):
    return World(tmp_path)


def _png(im: Image.Image) -> bytes:
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


def _textured(seed: int, w: int, h: int, *, low: int = 30, high: int = 220) -> Image.Image:
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(low, high, (h, w, 3), dtype=np.uint8), "RGB")


def _make_cbz(members: list[tuple[str, bytes]], *, series: str, number: str = "1") -> bytes:
    page_names = archive.archive_pages([n for n, _ in members])
    xml = comicinfo.build(
        {"Series": series, "Number": number, "Title": f"Chapter {number}", "PageCount": len(page_names)}
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:
        for n, d in [*members, (archive.COMICINFO, xml)]:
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
                comicinfo_series, comicinfo_number, comicinfo_title, origin, source, source_name, kind, cover_state,
                pending_error)
            VALUES (%s, %s, %s, %s, %s, 4, %s, %s, %s, %s, 'Src', %s, 'main', 'none', %s)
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
                file_name,
                pending_error,
            ),
        )[0]
    return int(fid)


def _add_sig_junk(world: World, series_key: str, sig: str) -> int:
    with closing(db.connect(world.cfg)) as conn, db.transaction(conn):
        res = decision_store.upsert(
            conn,
            decision_store.DecisionWrite(
                series_key=series_key,
                nature="junk",
                determiner="human",
                decided_at=DECIDED_AT,
                keys=(decision_store.KeySpec("signature", sig),),
                command="test",
            ),
        )
    return present(res.decision_id)


def _add_search_paint(world: World, series_key: str, arr: np.ndarray, box: tuple[int, int, int, int]) -> int:
    tpl = badges.make(arr, box, arr.shape[1], None)
    with closing(db.connect(world.cfg)) as conn, db.transaction(conn):
        res = decision_store.upsert(
            conn,
            decision_store.DecisionWrite(
                series_key=series_key,
                nature="junk",
                determiner="human",
                decided_at=DECIDED_AT,
                keys=(decision_store.KeySpec("template", badges.search_key(tpl)),),
                command="junk blank",
                found_by="search",
                geometry=json.dumps({"kind": "paint", "fill": None, "shape": False, "infill": False}),
            ),
        )
    return present(res.decision_id)


def _add_search_cut(world: World, series_key: str, arr: np.ndarray, y0: int, y1: int) -> int:
    tpl, pad_top, pad_bottom = badges.make_cut_template(arr, y0, y1, arr.shape[1])
    with closing(db.connect(world.cfg)) as conn, db.transaction(conn):
        res = decision_store.upsert(
            conn,
            decision_store.DecisionWrite(
                series_key=series_key,
                nature="junk",
                determiner="human",
                decided_at=DECIDED_AT,
                keys=(decision_store.KeySpec("template", badges.search_key(tpl)),),
                command="junk cut",
                found_by="search",
                geometry=json.dumps({"kind": "cut", "pad_top": pad_top, "pad_bottom": pad_bottom}),
            ),
        )
    return present(res.decision_id)


def _strip_banner_arr(*, seed: int = 91) -> np.ndarray:
    arr = np.full((2400, 400, 3), 255, dtype=np.uint8)
    rng = np.random.default_rng(seed)
    arr[500:2350, 20:380] = rng.integers(30, 200, (1850, 360, 3), dtype=np.uint8)
    arr[110:124, 100:300] = 20
    arr[156:170, 120:280] = 55
    arr[110:170, 100:114] = 10
    arr[110:170, 286:300] = 25
    arr[110:170, 185:203] = 70
    return arr


@budget(load="db", seconds=10)
def test_sweep_refusals_and_override_layout_check(world):
    sid_bad_status = _create_series(world, "Paused", status="needs_human")
    sid_no_key = _create_series(world, "NoKey", rules_key=None)
    sid_no_layout = _create_series(world, "NoLayout", layout=None)
    sid_out_scope = _create_series(world, "OutScope", library_id=999)
    sid_ok = _create_series(world, PAGE_SERIES, page_aspect=[1.4])
    sid_other = _create_series(world, "OtherPages", page_aspect=[1.4])
    fid_other = _add_file(
        world, sid_other, "OtherPages", _make_cbz([("001.png", _png(_textured(1, 100, 140)))], series="OtherPages")
    )
    fid_unconf = _add_file(world, sid_ok, PAGE_SERIES, None, number="2", state="unconfirmed")

    with closing(db.read_only(world.cfg)) as conn:
        for bad_sid, bad_files, match in (
            (99999, None, "no series"),
            (sid_bad_status, None, "needs_human"),
            (sid_no_key, None, "no rules key"),
            (sid_no_layout, None, "no layout"),
            (sid_out_scope, None, "out of scope"),
            (sid_ok, [1, 1], "twice"),
            (sid_ok, [99999], "no published file"),
            (sid_ok, [fid_other], "in series"),
            (sid_ok, [fid_unconf], "not confirmed"),
        ):
            with pytest.raises(workflow.Refused, match=match):
                junk_sweep.run(world.cfg, conn, bad_sid, bad_files)

    overrides = config.abs_path(world.cfg["paths"]["naming_overrides"])
    overrides.mkdir(parents=True, exist_ok=True)
    (overrides / f"{PAGE_SERIES}.yaml").write_text("layout: strip\n", encoding="utf-8")
    with closing(db.read_only(world.cfg)) as conn, pytest.raises(workflow.Refused, match="override layout"):
        junk_sweep.run(world.cfg, conn, sid_ok)


@budget(load="db", seconds=10)
def test_sweep_empty_series_skips_index_read(world, monkeypatch):
    sid = _create_series(world, PAGE_SERIES, page_aspect=[1.4])
    monkeypatch.setattr(decision_store, "index", lambda _conn: pytest.fail("empty series must skip index read"))
    with closing(db.read_only(world.cfg)) as conn:
        lines = junk_sweep.run(world.cfg, conn, sid)
    assert lines == ["files 0, with junk 0, busy 0, adopted 0, unreadable 0"]


@budget(load="db", seconds=15)
def test_sweep_pages_reports_junk_drop_and_ignores_clean_and_structural_ops(world, tmp_path):
    sid = _create_series(world, PAGE_SERIES, page_aspect=[1.4])
    credit = _textured(5, 200, 280)
    story = [_textured(10 + i, 200, 280) for i in range(4)]
    cbz_junk = _make_cbz(
        [*((f"{i + 1:03d}.png", _png(im)) for i, im in enumerate(story)), ("005.png", _png(credit))],
        series=PAGE_SERIES,
    )
    cbz_clean = _make_cbz([(f"{i + 1:03d}.png", _png(im)) for i, im in enumerate(story)], series=PAGE_SERIES)
    # 2x height stitched-like clean file ensures structural divide/merge ops never inflate `with junk`.
    stitched = [_textured(30 + i, 200, 560) for i in range(4)]
    cbz_stitched = _make_cbz([(f"{i + 1:03d}.png", _png(im)) for i, im in enumerate(stitched)], series=PAGE_SERIES)

    # Extract actual signature produced by segment_chapter so the decision matches identically.
    p = tmp_path / "credit.png"
    p.write_bytes(_png(credit))
    seg = segment.segment_chapter([p], ["005.png"], [credit.size], layout="pages", aspects=[1.4])
    leaf_sig = seg.units[0]["signature"]
    dec_id = _add_sig_junk(world, PAGE_SERIES, leaf_sig)

    fid_junk = _add_file(world, sid, PAGE_SERIES, cbz_junk, number="1", origin="library", pending_error="held")
    _add_file(world, sid, PAGE_SERIES, cbz_clean, number="2")
    _add_file(world, sid, PAGE_SERIES, cbz_stitched, number="3")

    with closing(db.read_only(world.cfg)) as conn:
        lines = junk_sweep.run(world.cfg, conn, sid)
    assert len(lines) == 2, lines
    assert f"file {fid_junk} library/{PAGE_SERIES}/Ch.1.cbz [busy, adopted]:" in lines[0], lines[0]
    assert f"page 4 removed (junk #{dec_id}, human)" in lines[0], lines[0]
    assert lines[1] == "files 3, with junk 1, busy 1, adopted 1, unreadable 0", lines[1]


@budget(load="db", seconds=15)
def test_sweep_search_paint_plain_and_skipped_on_art_plus_matches_sheet(world):
    sid = _create_series(world, PAGE_SERIES, page_aspect=[1.4])
    ink = np.asarray(Image.open(fx.PAGE_FIX / "badge_likemanga_ink.png").convert("RGB"))
    plain = np.full((600, 900, 3), 0, dtype=np.uint8)
    plain[100 : 100 + ink.shape[0], 100 : 100 + ink.shape[1]] = ink
    box = (155, 100, 398, 150)
    art = np.asarray(fx.manga_page((900, 600), seed=5)).copy()
    art[100 : 100 + ink.shape[0], 100 : 100 + ink.shape[1]] = ink

    dec_id = _add_search_paint(world, PAGE_SERIES, plain, box)
    fid_plain = _add_file(
        world, sid, PAGE_SERIES, _make_cbz([("001.png", _png(Image.fromarray(plain)))], series=PAGE_SERIES), number="1"
    )
    fid_art = _add_file(
        world, sid, PAGE_SERIES, _make_cbz([("001.png", _png(Image.fromarray(art)))], series=PAGE_SERIES), number="2"
    )

    with closing(db.read_only(world.cfg)) as conn:
        lines = junk_sweep.run(world.cfg, conn, sid)
    assert len(lines) == 3, lines
    assert f"file {fid_plain} " in lines[0], lines[0]
    assert "blank box" in lines[0], lines[0]
    assert f"#{dec_id}" in lines[0], lines[0]
    assert "matches sheet " in lines[0], lines[0]
    assert f"file {fid_art} " in lines[1], lines[1]
    assert "skipped on art" in lines[1], lines[1]
    assert lines[2] == "files 2, with junk 1, busy 0, adopted 0, unreadable 0", lines[2]
    sheets = list((config.abs_path(world.cfg["paths"]["scratch"]) / junk_sweep.SHEETS).rglob("*.png"))
    assert len(sheets) == 2, sheets


@budget(load="db", seconds=15)
def test_sweep_strip_cut_template_reports_removed_rows_without_paint_sheet(world):
    sid = _create_series(world, STRIP_SERIES, layout="strip")
    arr = _strip_banner_arr()
    dec_id = _add_search_cut(world, STRIP_SERIES, arr, 100, 180)
    fid = _add_file(
        world,
        sid,
        STRIP_SERIES,
        _make_cbz([("001.png", _png(Image.fromarray(arr)))], series=STRIP_SERIES),
        number="1",
    )
    with closing(db.read_only(world.cfg)) as conn:
        lines = junk_sweep.run(world.cfg, conn, sid)
    assert len(lines) == 2, lines
    assert f"file {fid} " in lines[0], lines[0]
    assert f"rows 100:180 removed (junk #{dec_id}, human)" in lines[0], lines[0]
    assert "matches sheet" not in lines[0], "cut templates must not emit paint matches sheets"
    assert lines[1] == "files 1, with junk 1, busy 0, adopted 0, unreadable 0", lines[1]


@budget(load="db", seconds=10)
def test_sweep_unusable_missing_unreadable_empty_and_cli(world, tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(workflow, "_is_windows", lambda: True)
    sid = _create_series(world, PAGE_SERIES, page_aspect=[1.4])
    fid_unusable = _add_file(world, sid, PAGE_SERIES, None, number="1", library_path="library/SweepPages/Ch:1.cbz")
    fid_missing = _add_file(world, sid, PAGE_SERIES, None, number="2")
    fid_bad = _add_file(world, sid, PAGE_SERIES, b"not a zip", number="3")
    fid_empty = _add_file(world, sid, PAGE_SERIES, _make_cbz([], series=PAGE_SERIES), number="4")

    with closing(db.read_only(world.cfg)) as conn:
        lines = junk_sweep.run(world.cfg, conn, sid)
    assert f"file {fid_unusable} library/SweepPages/Ch:1.cbz [unusable]: cannot be opened on this machine" in lines[0]
    assert f"file {fid_missing} " in lines[1]
    assert "unreadable: missing" in lines[1]
    assert f"file {fid_bad} " in lines[2]
    assert "unreadable:" in lines[2]
    assert f"file {fid_empty} " in lines[3]
    assert "unreadable: no pages" in lines[3]
    assert lines[4] == "files 4, with junk 0, busy 0, adopted 0, unreadable 3", lines[4]

    cfg_path = str(config_file(tmp_path, world.cfg))
    assert cli.main(["--config", cfg_path, "junk", "sweep", str(sid), "--file", str(fid_empty)]) == 0
    out = capsys.readouterr().out
    assert "unreadable: no pages" in out
    assert "files 1, with junk 0, busy 0, adopted 0, unreadable 1" in out


@budget(load="db", seconds=15)
def test_sweep_local_scratch_error_propagates_and_share_eio_raises_unreachable(world, monkeypatch):
    sid = _create_series(world, PAGE_SERIES, page_aspect=[1.4])
    _add_file(world, sid, PAGE_SERIES, _make_cbz([("001.png", _png(_textured(1, 100, 140)))], series=PAGE_SERIES))
    scratch = config.abs_path(world.cfg["paths"]["scratch"])
    real_write_bytes = Path.write_bytes

    def fail_scratch(self: Path, data: bytes) -> int:
        if self.is_relative_to(scratch):
            msg = "scratch denied"
            raise PermissionError(errno.EACCES, msg)
        return real_write_bytes(self, data)

    monkeypatch.setattr(Path, "write_bytes", fail_scratch)
    with closing(db.read_only(world.cfg)) as conn, pytest.raises(PermissionError, match="scratch denied"):
        junk_sweep.run(world.cfg, conn, sid)

    def fail_share(_cbz):
        raise OSError(errno.EIO, "share dropped")

    monkeypatch.setattr(Path, "write_bytes", real_write_bytes)
    monkeypatch.setattr(junk_sweep.zipfile, "ZipFile", fail_share)
    with closing(db.read_only(world.cfg)) as conn, pytest.raises(workflow.Unreachable, match="share dropped"):
        junk_sweep.run(world.cfg, conn, sid)


@budget(load="db", seconds=15)
def test_sweep_closes_snapshot_before_reads_reports_kept_problem_and_cover_only_and_blank_end(
    world, tmp_path, monkeypatch
):
    sid = _create_series(world, PAGE_SERIES, page_aspect=[1.4])
    story = [_textured(10 + i, 200, 280) for i in range(4)]
    white = Image.new("RGB", (200, 280), (255, 255, 255))
    # Standalone blank_end page with 0 decided junk -> clean (with junk 0).
    _add_file(
        world,
        sid,
        PAGE_SERIES,
        _make_cbz(
            [*((f"{i + 1:03d}.png", _png(im)) for i, im in enumerate(story)), ("005.png", _png(white))],
            series=PAGE_SERIES,
        ),
        number="1",
    )
    # Cover-only CBZ -> unreadable: no content pages.
    fid_cover = _add_file(
        world,
        sid,
        PAGE_SERIES,
        _make_cbz([("000_cover.png", _png(_textured(9, 200, 280)))], series=PAGE_SERIES),
        number="2",
    )
    # Waiting file with decided junk that drops its only content page -> problem (kept_problem), not clean!
    sole = _textured(42, 200, 280)
    p = tmp_path / "sole.png"
    p.write_bytes(_png(sole))
    seg = segment.segment_chapter([p], ["001.png"], [sole.size], layout="pages", aspects=[1.4])
    _add_sig_junk(world, PAGE_SERIES, seg.units[0]["signature"])
    fid_problem = _add_file(
        world,
        sid,
        PAGE_SERIES,
        _make_cbz([("001.png", _png(sole))], series=PAGE_SERIES),
        number="3",
    )
    # Dropped page carrying a skipped-on-art paint badge -> omitted from skipped/matches sheet,
    # and decision still attributed via row_by_id when run_chapter returns status="waiting" (dossier=None).
    ink = np.asarray(Image.open(fx.PAGE_FIX / "badge_likemanga_ink.png").convert("RGB"))
    plain = np.full((600, 900, 3), 0, dtype=np.uint8)
    plain[100 : 100 + ink.shape[0], 100 : 100 + ink.shape[1]] = ink
    _add_search_paint(world, PAGE_SERIES, plain, (155, 100, 398, 150))
    bad_page = np.asarray(fx.manga_page((900, 600), seed=5)).copy()
    bad_page[100 : 100 + ink.shape[0], 100 : 100 + ink.shape[1]] = ink
    bp = tmp_path / "bad_page.png"
    bp.write_bytes(_png(Image.fromarray(bad_page)))
    seg_bp = segment.segment_chapter([bp], ["002.png"], [(900, 600)], layout="pages", aspects=[1.4])
    bp_dec_id = _add_sig_junk(world, PAGE_SERIES, seg_bp.units[0]["signature"])
    fid_dropped_art = _add_file(
        world,
        sid,
        PAGE_SERIES,
        _make_cbz(
            [
                ("001.png", _png(Image.fromarray(np.asarray(fx.manga_page((900, 600), seed=1))))),
                ("002.png", _png(Image.fromarray(bad_page))),
            ],
            series=PAGE_SERIES,
        ),
        number="4",
    )

    seen_tx: list[bool] = []
    real_archive_pages = archive.archive_pages
    with closing(db.read_only(world.cfg)) as conn:

        def spy_pages(names):
            seen_tx.append(db.in_transaction(conn))
            return real_archive_pages(names)

        monkeypatch.setattr(archive, "archive_pages", spy_pages)
        lines = junk_sweep.run(world.cfg, conn, sid)

    assert seen_tx, "archive_pages spy must run"
    assert not any(seen_tx), f"snapshot must be closed before CBZ reads: {seen_tx}"
    assert any(f"file {fid_cover} " in line and "unreadable: no content pages" in line for line in lines), lines
    assert any(f"file {fid_problem} " in line and "problem:" in line for line in lines), lines
    art_lines = [line for line in lines if f"file {fid_dropped_art} " in line]
    assert len(art_lines) == 1, art_lines
    assert f"page 1 removed (junk #{bp_dec_id}, human)" in art_lines[0], art_lines[0]
    assert "skipped on art" not in art_lines[0], art_lines[0]
    assert "matches sheet" not in art_lines[0], art_lines[0]
    assert lines[-1] == "files 4, with junk 1, busy 0, adopted 0, unreadable 1", lines


@budget(load="db", seconds=15)
def test_sweep_paginates_paint_matches_sheets_within_caps(world):
    """Many paint hits in `junk sweep` split into >= 2 capped PNGs listed on `SweepEntry.sheets` and stdout."""
    sid = _create_series(world, PAGE_SERIES, page_aspect=[1.4])
    ink = np.asarray(Image.open(fx.PAGE_FIX / "badge_likemanga_ink.png").convert("RGB"))
    plain = np.full((600, 900, 3), 0, dtype=np.uint8)
    plain[100 : 100 + ink.shape[0], 100 : 100 + ink.shape[1]] = ink
    box = (155, 100, 398, 150)
    _add_search_paint(world, PAGE_SERIES, plain, box)
    members = [(f"{i + 1:03d}.png", _png(Image.fromarray(plain))) for i in range(36)]
    fid = _add_file(world, sid, PAGE_SERIES, _make_cbz(members, series=PAGE_SERIES), number="1")
    sheets_dir = config.abs_path(world.cfg["paths"]["scratch"]) / junk_sweep.SHEETS / "paginated"
    sheets_dir.mkdir(parents=True, exist_ok=True)
    with closing(db.read_only(world.cfg)) as conn:
        _, entries = junk_sweep.open_sweep(world.cfg, conn, sid, [fid], sheets=sheets_dir)
        entry = next(entries)
    assert len(entry.sheets) >= 2, entry.sheets
    assert entry.sheets[0].name == f"file-{fid}-matches.png"
    assert entry.sheets[1].name == f"file-{fid}-matches-2.png"
    line = junk_sweep.format_entry(entry)
    assert line is not None
    for p in entry.sheets:
        assert f"matches sheet {p}" in line
        with Image.open(p) as im:
            assert max(im.size) <= groups.SHEET_LONG_EDGE
            assert im.width * im.height <= groups.SHEET_PIXELS
