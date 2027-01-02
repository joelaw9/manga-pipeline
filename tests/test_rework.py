"""Tests for `manga_pipeline/rework.py`, `rewrite.py` rework support, `layout_changed`, and an empty rework."""

import dataclasses
import errno
import io
import json
import threading
import zipfile
from contextlib import closing
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
from PIL import Image

from manga_pipeline import (
    archive,
    comicinfo,
    config,
    db,
    edit,
    errors,
    export,
    handled,
    images,
    inpaint,
    restore,
    rework,
    rewrite,
    workflow,
)
from manga_pipeline.convert import image
from manga_pipeline.junk import dossier_store, reach, runner
from manga_pipeline.junk import offer as offer_mod
from manga_pipeline.stages import junk

from tests import infill_audits as audits
from tests.builders import WinFileNotFoundError, add_series
from tests.fakes import convert as fake_convert
from tests.test_junk_stage import Site
from tests.timing import budget

if TYPE_CHECKING:
    from manga_pipeline.replies import Json


def _img_bytes(arr: np.ndarray, fmt: str = "PNG") -> bytes:
    buf = io.BytesIO()
    im = Image.fromarray(arr)
    if fmt == "WEBP_LOSSLESS":
        im.save(buf, "WEBP", lossless=True)
    elif fmt == "WEBP_LOSSY":
        im.save(buf, "WEBP", quality=90, method=6)
    elif fmt == "JPEG":
        im.save(buf, "JPEG", quality=92)
    elif fmt == "GIF":
        im.save(buf, "GIF")
    else:
        im.save(buf, fmt)
    return buf.getvalue()


def _make_cbz(
    path: Path,
    pages: list[tuple[str, bytes]],
    *,
    with_comicinfo: bool = True,
) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    entries = list(pages)
    if with_comicinfo:
        fields: dict[str, str | int | None] = {
            "Series": "Alpha",
            "Volume": "1",
            "Number": "1",
            "Title": "Chapter 1",
            "PageCount": len(pages),
        }
        page_els: list[dict[str, str]] = []
        for idx, (_name, raw) in enumerate(pages):
            w, h = Image.open(io.BytesIO(raw)).size
            page_els.append(
                {
                    "Image": str(idx),
                    "ImageSize": str(len(raw)),
                    "ImageWidth": str(w),
                    "ImageHeight": str(h),
                }
            )
        entries.append((archive.COMICINFO, comicinfo.build(fields, page_els)))
    archive.write(path, entries)
    digest = archive.pages_digest(path)
    assert digest is not None
    return digest


def _noise_page(seed: int, w: int = 80, h: int = 120) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 255, (h, w, 3), dtype=np.uint8)


def _edit_doc(ed: edit.Edit) -> dict[str, "Json"]:
    return {"edit": cast("Json", ed)}


def _seed_series_and_file(
    site: Site,
    pages: list[tuple[str, bytes]],
    *,
    layout: str = "pages",
    opts: dict[str, object] | None = None,
) -> tuple[int, int, Path, str]:
    opt = opts or {}
    junk_val = cast("float | None", opt.get("junk_val", 1.0))
    joined_parts = cast("int | None", opt.get("joined_parts"))
    unedited = cast("dict[str, str] | None", opt.get("unedited"))
    with closing(db.connect(site.cfg)) as conn:
        sid = add_series(conn, "Alpha")
        with db.transaction(conn):
            conn.execute(
                "UPDATE series SET folder = 'library/Alpha', kavita_series_id = 10,"
                " rules_key = 'alpha', comicinfo_series = 'Alpha' WHERE id = %s",
                (sid,),
            )
            conn.execute(
                "INSERT INTO series_conversion (series_id, layout, origin) VALUES (%s, %s, 'computed')",
                (sid, layout),
            )
            lib_path = config.abs_path(site.cfg["paths"]["library"]) / "Alpha" / "Vol.01 Ch.001 - Chapter 1.cbz"
            digest = _make_cbz(lib_path, pages)
            stored_lib = config.to_stored(site.cfg, lib_path)
            old_dossier = dossier_store.save_dossier(
                conn,
                dossier_store.DossierDraft(
                    series_key="alpha",
                    chapter_id=None,
                    content_digest="old-digest",
                    decided_at=db.now(conn),
                    rounds=1,
                    units=1,
                    proposals=0,
                    natures={},
                    resolutions={},
                    segment_version=1,
                    ocr_version="v1",
                    document=_edit_doc(edit.empty_edit()),
                ),
            )
            pf_id = int(
                db.one_row(
                    conn,
                    """INSERT INTO published_file (
                        series_id, library_path, identity, state, origin, comicinfo_series,
                        comicinfo_volume, comicinfo_number, comicinfo_title, kind, volume_source,
                        size, pages_in, pages_out, junk, joined_parts, unedited,
                        cover_state, junk_dossier
                    ) VALUES (
                        %s, %s, %s, 'confirmed', 'pipeline', 'Alpha',
                        '1', '1', 'Chapter 1', 'main', 'metadata',
                        %s, %s, %s, %s, %s, %s,
                        'none', %s
                    ) RETURNING id""",
                    (
                        sid,
                        stored_lib,
                        json.dumps(["", None, "", "1", ""]),
                        lib_path.stat().st_size,
                        len(pages),
                        len(pages),
                        junk_val,
                        joined_parts,
                        None if unedited is None else json.dumps(unedited),
                        old_dossier,
                    ),
                )[0]
            )
    return sid, pf_id, lib_path, digest


def _save_rework_dossier(conn: db.Connection, ch_id: int, digest: str, ed: edit.Edit) -> int:
    return dossier_store.save_dossier(
        conn,
        dossier_store.DossierDraft(
            series_key="alpha",
            chapter_id=ch_id,
            content_digest=digest,
            decided_at=db.now(conn),
            rounds=1,
            units=1,
            proposals=1,
            natures={},
            resolutions={},
            segment_version=1,
            ocr_version="v1",
            document=_edit_doc(ed),
        ),
    )


def _claim_ch(conn: db.Connection, ch_id: int, stage: str) -> db.Row:
    with db.transaction(conn):
        conn.execute(
            "UPDATE chapter SET stage = %s, status = 'claimed', claimed_by = 'test', claim_count = claim_count + 1"
            " WHERE id = %s",
            (stage, ch_id),
        )
    return db.one_row(conn, "SELECT * FROM chapter WHERE id = %s", (ch_id,))


def _test_ctx(cfg: config.Config, conn: db.Connection, part: str) -> workflow.Context:
    return dataclasses.replace(workflow.context(cfg, conn, part), owner="test")


def _convert_and_comicinfo_renamed(
    conn: db.Connection,
    site: Site,
    monkeypatch,
    args: tuple[workflow.Context, int, int, Path, list[tuple[str, bytes]]],
) -> tuple[Path, int, int]:
    ctx, pf_id, ch_id, lib_path, pages = args
    cause: edit.UnitCause = {"kind": "unit", "unit": 1, "decision": 1, "rule": None}
    ed: edit.Edit = {
        "version": 1,
        "ops": [
            {"op": "remove_page", "page": 3, "cause": cause},
            {"op": "remove_rows", "page": 0, "rows": [0, 20], "cause": cause},
            {"op": "blank", "page": 1, "box": [0, 0, 20, 20], "fill": [255, 255, 255], "cause": cause},
        ],
    }
    ch = db.one_row(conn, "SELECT * FROM chapter WHERE id = %s", (ch_id,))
    with db.transaction(conn):
        new_dossier = _save_rework_dossier(conn, ch_id, ch["content_digest"], ed)
    ch = _claim_ch(conn, ch_id, "convert")
    out = rework.convert_run(ctx, ch)
    assert isinstance(out, workflow.Done)
    with db.transaction(conn):
        assert out.record is not None
        out.record(conn)
    ch = _claim_ch(conn, ch_id, "comicinfo")
    res = rework.read_result(ch["convert_result"])
    assert (res["pages_in"], res["pages_out"], res["dropped"], res["page0_changed"]) == (4, 3, [3], True)
    assert res["junk"] == 1.0
    staged = config.to_local(site.cfg, ch["staged_path"])
    with zipfile.ZipFile(staged) as z:
        assert z.read("003.webp") == pages[2][1]
        assert images.detect(z.read("001.jpg")) == images.JPEG
        assert images.detect(z.read("002.webp")) == images.WEBP_LOSSY
        assert Image.open(io.BytesIO(z.read("001.jpg"))).size == (80, 100)
    renamed_path = lib_path.with_name("Vol.01 Ch.001 - Renamed.cbz")
    lib_path.rename(renamed_path)
    stored_renamed = config.to_stored(site.cfg, renamed_path)
    with db.transaction(conn):
        conn.execute("UPDATE published_file SET library_path = %s WHERE id = %s", (stored_renamed, pf_id))
    ci_out = rework.comicinfo_run(ctx, ch)
    assert isinstance(ci_out, workflow.Done)
    with db.transaction(conn):
        assert ci_out.record is not None
        ci_out.record(conn)
    ch = _claim_ch(conn, ch_id, "publish")
    assert ch["library_path"] == stored_renamed
    with zipfile.ZipFile(staged) as z:
        ci_xml = z.read(archive.COMICINFO)
        assert comicinfo.read_all(ci_xml)["PageCount"] == "3"
        assert len(comicinfo.read_pages(ci_xml)) == 3
    monkeypatch.setattr(
        ctx.kavita,
        "series_files",
        lambda _kid: [
            {
                "path": renamed_path,
                "pages": 4,
                "pages_read": 2,
                "modified": "2026-01-01T00:00:00",
                "size": renamed_path.stat().st_size,
                "format": 1,
            }
        ],
    )
    pub_out = rework.publish_run(ctx, ch)
    assert isinstance(pub_out, workflow.Done)
    with db.transaction(conn):
        assert pub_out.record is not None
        pub_out.record(conn)
    return renamed_path, new_dossier, ch_id


@budget(load="pool", seconds=30)
def test_rework_byte_for_byte_format_preserving_and_settle_restore(tmp_path: Path, monkeypatch):
    site = Site(tmp_path, monkeypatch)
    pages = [
        ("001.jpg", _img_bytes(_noise_page(1), "JPEG")),
        ("002.webp", _img_bytes(_noise_page(2), "WEBP_LOSSY")),
        ("003.webp", _img_bytes(_noise_page(3), "WEBP_LOSSLESS")),
        ("004.jpg", _img_bytes(_noise_page(4), "JPEG")),
    ]
    _sid, pf_id, lib_path, digest = _seed_series_and_file(
        site, pages, opts={"joined_parts": 2, "unedited": {"volume": "0"}, "junk_val": None}
    )
    old_dossier = int(site.rows("SELECT junk_dossier FROM published_file WHERE id = %s", pf_id)[0][0])
    with closing(db.connect(site.cfg)) as conn:
        conn.execute("UPDATE published_file SET replaced = true WHERE id = %s", (pf_id,))
        (ch_id,) = rework.queue(site.cfg, conn, [pf_id])
        ch = db.one_row(conn, "SELECT * FROM chapter WHERE id = %s", (ch_id,))
        assert rework.is_rework(ch)
        assert ch["stage"] == "junk"
        assert ch["download_path"] is None
        assert ch["content_digest"] == digest
        ctx = _test_ctx(site.cfg, conn, "process")
        renamed_path, new_dossier, _ = _convert_and_comicinfo_renamed(
            conn, site, monkeypatch, (ctx, pf_id, ch_id, lib_path, pages)
        )
        export.clean_dossiers(ctx)
        latest = dossier_store.latest_for_chapter(conn, ch_id)
        assert latest is not None
        assert latest.id == new_dossier
        pf_row = db.one_row(conn, "SELECT * FROM published_file WHERE id = %s", (pf_id,))
        assert pf_row["carry_cover"] is True
        exp_ctx = _test_ctx(site.cfg, conn, "export")
        rewrite.finish(exp_ctx, pf_row)
        settled = db.one_row(conn, "SELECT * FROM published_file WHERE id = %s", (pf_id,))
        assert settled["junk_dossier"] == new_dossier
        assert settled["junk"] == 1.0
        assert settled["pages_out"] == 3
        assert settled["joined_parts"] == 2
        assert settled["replaced"], "a rework is the same copy"
        assert settled["unedited"] == {"volume": "0"}
        assert settled["cover_state"] == "none"
        assert settled["previous"] is not None
        assert settled["previous_values"]["before"]["junk_dossier"] == old_dossier
        with db.transaction(conn):
            conn.execute("UPDATE chapter SET status = 'done', claimed_by = NULL WHERE id = %s", (ch_id,))
            conn.execute("UPDATE published_file SET indexed_since = NULL, carry_cover = FALSE WHERE id = %s", (pf_id,))
        monkeypatch.setattr(
            exp_ctx.kavita,
            "series_files",
            lambda _kid: [
                {
                    "path": renamed_path,
                    "pages": 3,
                    "pages_read": 1,
                    "modified": "2026-01-02T00:00:00",
                    "size": renamed_path.stat().st_size,
                    "format": 1,
                }
            ],
        )
        queued, listed = restore.run(exp_ctx, [pf_id])
        assert listed == []
        assert queued == 1
        restoring = db.one_row(conn, "SELECT * FROM published_file WHERE id = %s", (pf_id,))
        rewrite.finish(exp_ctx, restoring)
        restored = db.one_row(conn, "SELECT * FROM published_file WHERE id = %s", (pf_id,))
        assert restored["junk_dossier"] == old_dossier


@budget(load="pool", seconds=30)
def test_rework_convert_strip_full_height_remove_rows_drops_page(tmp_path: Path, monkeypatch):
    site = Site(tmp_path, monkeypatch)
    pages = [
        ("001.jpg", _img_bytes(_noise_page(1, 80, 100), "JPEG")),
        ("002.jpg", _img_bytes(_noise_page(2, 80, 100), "JPEG")),
    ]
    _sid, pf_id, _lib_path, digest = _seed_series_and_file(site, pages, layout="strip")
    with closing(db.connect(site.cfg)) as conn:
        (ch_id,) = rework.queue(site.cfg, conn, [pf_id])
        cause: edit.UnitCause = {"kind": "unit", "unit": 1, "decision": 1, "rule": None}
        ed: edit.Edit = {"version": 1, "ops": [{"op": "remove_rows", "page": 1, "rows": [0, 100], "cause": cause}]}
        with db.transaction(conn):
            _save_rework_dossier(conn, ch_id, digest, ed)
        ch = _claim_ch(conn, ch_id, "convert")
        ctx = _test_ctx(site.cfg, conn, "process")
        out = rework.convert_run(ctx, ch)
        assert isinstance(out, workflow.Done)
        with db.transaction(conn):
            assert out.record is not None
            out.record(conn)
        ch = db.one_row(conn, "SELECT * FROM chapter WHERE id = %s", (ch_id,))
        res = rework.read_result(ch["convert_result"])
        assert (res["dropped"], res["pages_out"], res["page0_changed"]) == ([1], 1, False)
        with zipfile.ZipFile(config.to_local(site.cfg, ch["staged_path"])) as z:
            assert archive.archive_pages(z.namelist()) == ["001.jpg"]
            assert z.read("001.jpg") == pages[0][1]


@budget(load="pool", seconds=30)
def test_rework_convert_error_cases_return_needs_human(tmp_path: Path, monkeypatch):
    site = Site(tmp_path, monkeypatch)
    gif_pages = [("001.gif", _img_bytes(_noise_page(1), "GIF")), ("002.jpg", _img_bytes(_noise_page(2), "JPEG"))]
    _sid, pf_id, lib_path, digest = _seed_series_and_file(site, gif_pages)
    with closing(db.connect(site.cfg)) as conn:
        (ch_id,) = rework.queue(site.cfg, conn, [pf_id])
        cause: edit.UnitCause = {"kind": "unit", "unit": 1, "decision": 1, "rule": None}
        ed: edit.Edit = {
            "version": 1,
            "ops": [{"op": "blank", "page": 0, "box": [0, 0, 10, 10], "fill": [0, 0, 0], "cause": cause}],
        }
        with db.transaction(conn):
            _save_rework_dossier(conn, ch_id, digest, ed)
        ch = _claim_ch(conn, ch_id, "convert")
        ctx = _test_ctx(site.cfg, conn, "process")
        out = rework.convert_run(ctx, ch)
        assert isinstance(out, workflow.NeedsHuman)
        assert "format" in out.reason.lower()
        _make_cbz(lib_path, [("001.jpg", _img_bytes(_noise_page(9), "JPEG"))])
        out2 = rework.convert_run(ctx, ch)
        assert isinstance(out2, workflow.NeedsHuman)
        assert "digest mismatch" in out2.reason
        new_digest = _make_cbz(lib_path, gif_pages, with_comicinfo=False)
        with db.transaction(conn):
            conn.execute("UPDATE chapter SET content_digest = %s WHERE id = %s", (new_digest, ch_id))
        ch = db.one_row(conn, "SELECT * FROM chapter WHERE id = %s", (ch_id,))
        out3 = rework.convert_run(ctx, ch)
        assert isinstance(out3, workflow.NeedsHuman)
        assert "ComicInfo.xml" in out3.reason


@budget(load="pool", seconds=30)
def test_rework_rewrite_drop_leaves_handled_chapter_untouched(tmp_path: Path, monkeypatch):
    site = Site(tmp_path, monkeypatch)
    pages = [("001.jpg", _img_bytes(_noise_page(1), "JPEG"))]
    sid, pf_id, _lib_path, digest = _seed_series_and_file(site, pages)
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        handled.record(conn, sid, json.dumps(["", None, "", "1", ""]), "published", digest)
        conn.execute(
            """UPDATE published_file SET pending_path = library_path, pending_staged = 'staging/rw.cbz',
                pending_size = 10, pending_step = 0, pending_attempts = 5,
                pending_copy = %s WHERE id = %s""",
            (
                json.dumps({"rework": True, "values": {"junk_dossier": 1, "junk": 1.0, "pages_out": 1}, "digest": "x"}),
                pf_id,
            ),
        )
    with closing(db.connect(site.cfg)) as conn:
        rewrite.drop(conn, pf_id, 5)
        assert site.rows("SELECT outcome FROM handled_chapter")[0][0] == "published"


@budget(load="pool", seconds=30)
def test_empty_rework_finishes_at_junk_preserving_notes_and_running_after_commit(tmp_path: Path, monkeypatch):
    site = Site(tmp_path, monkeypatch)
    pages = [("001.jpg", _img_bytes(_noise_page(1), "JPEG"))]
    _sid, pf_id, _lib_path, _digest = _seed_series_and_file(site, pages)
    called: list[str] = []
    with closing(db.connect(site.cfg)) as conn:
        (ch_id,) = rework.queue(site.cfg, conn, [pf_id])
        with db.transaction(conn):
            conn.execute(
                "UPDATE chapter SET last_error = 'old err', notes = '[\"junk:kept note\"]' WHERE id = %s",
                (ch_id,),
            )
            ch = db.one_row(conn, "SELECT * FROM chapter WHERE id = %s", (ch_id,))
        ch = _claim_ch(conn, ch_id, "junk")
        ctx = _test_ctx(site.cfg, conn, "process")
        done = workflow.Done(finish=True, after_commit=lambda: called.append("ran"))
        workflow.work(ctx, ch, lambda _c, _r: done)
        after = db.one_row(conn, "SELECT stage, status, last_error, notes FROM chapter WHERE id = %s", (ch_id,))
        assert (after["stage"], after["status"], after["last_error"]) == ("junk", "done", None)
        assert after["notes"] == '["junk:kept note"]'
        assert called == ["ran"]
        # Drive stages/junk.run through Pass 1 (scan) then Pass 2 (empty rework edit -> finish=True)
        monkeypatch.setattr(
            runner,
            "run_chapter",
            lambda _seg, _dec, _opts, **_kw: runner.RunResult(
                status="done",
                rounds=1,
                edit=edit.empty_edit(),
                dossier=dossier_store.DossierDraft(
                    series_key="alpha",
                    chapter_id=ch_id,
                    content_digest=ch["content_digest"],
                    decided_at=db.now(conn),
                    rounds=1,
                    units=0,
                    proposals=0,
                    natures={},
                    resolutions={},
                    segment_version=1,
                    ocr_version="v1",
                    document=_edit_doc(edit.empty_edit()),
                ),
                kept_notes=("junk:kept unit 0",),
            ),
        )
        ch_scan = _claim_ch(conn, ch_id, "junk")
        scan_out = junk.run(ctx, ch_scan)
        assert isinstance(scan_out, workflow.Ready)
        with db.transaction(conn):
            assert scan_out.record is not None
            scan_out.record(conn)
        ch_dec = _claim_ch(conn, ch_id, "junk")
        fin = junk.run(ctx, ch_dec)
        assert isinstance(fin, junk.Finished)
        assert fin.done.finish is True
        with db.transaction(conn):
            assert fin.done.record is not None
            fin.done.record(conn)
        pf = db.one_row(
            conn, "SELECT junk_dossier, previous, previous_values FROM published_file WHERE id = %s", (pf_id,)
        )
        assert pf["previous"] is None
        assert pf["previous_values"] is None
        assert pf["junk_dossier"] is not None


@budget(load="pool", seconds=30)
def test_layout_changed_rewinds_rework_only_not_cover_rewrite_or_join(tmp_path: Path, monkeypatch):
    site = Site(tmp_path, monkeypatch)
    pages = [("001.jpg", _img_bytes(_noise_page(1), "JPEG"))]
    sid, pf_id, _lib_path, _digest = _seed_series_and_file(site, pages)
    with closing(db.connect(site.cfg)) as conn:
        (rw_id,) = rework.queue(site.cfg, conn, [pf_id])
        with db.transaction(conn):
            conn.execute("UPDATE chapter SET stage = 'convert', status = 'ready' WHERE id = %s", (rw_id,))
            cover_id = int(
                db.one_row(
                    conn,
                    """INSERT INTO chapter (series_id, kind, identity, stage, status, discovered_at, updated_at)
                    VALUES (%s, 'rewrite', %s, 'convert', 'ready', %s, %s) RETURNING id""",
                    (sid, json.dumps(["", None, "", "2", ""]), db.now(conn), db.now(conn)),
                )[0]
            )
            join_id = int(
                db.one_row(
                    conn,
                    """INSERT INTO chapter (series_id, kind, identity, stage, status, join_parts,
                        content_digest, discovered_at, updated_at)
                    VALUES (%s, 'rewrite', %s, 'convert', 'ready', ARRAY[999], 'd-join', %s, %s) RETURNING id""",
                    (sid, json.dumps(["", None, "", "3", ""]), db.now(conn), db.now(conn)),
                )[0]
            )
            workflow.layout_changed(conn, sid)
        assert db.one_row(conn, "SELECT stage, status FROM chapter WHERE id = %s", (rw_id,))[:] == ("junk", "ready")
        assert db.one_row(conn, "SELECT stage, status, content_digest FROM chapter WHERE id = %s", (cover_id,))[:] == (
            "convert",
            "ready",
            None,
        )
        assert db.one_row(conn, "SELECT stage, status FROM chapter WHERE id = %s", (join_id,))[:] == (
            "convert",
            "ready",
        )


@budget(load="pool", seconds=30)
def test_joined_preserves_reach_and_clears_invalidated_offers(tmp_path: Path, monkeypatch):
    site = Site(tmp_path, monkeypatch)
    pages = [("001.jpg", _img_bytes(_noise_page(1), "JPEG"))]
    sid, pf1, lib_path, digest = _seed_series_and_file(site, pages)
    p2_path = lib_path.with_name("p2.cbz")
    _make_cbz(p2_path, pages)
    staged = config.abs_path(site.cfg["paths"]["staging"]) / "joined.cbz"
    _make_cbz(staged, [("001.jpg", pages[0][1]), ("002.jpg", pages[0][1])])
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        conn.execute(
            "UPDATE published_file SET identity = %s, comicinfo_number = '1.1' WHERE id = %s",
            (json.dumps(["", None, "", "1.1", ""]), pf1),
        )
        pf2 = int(
            db.one_row(
                conn,
                """INSERT INTO published_file (series_id, library_path, identity, state, origin, comicinfo_number)
                VALUES (%s, %s, %s, 'confirmed', 'pipeline', '1.2') RETURNING id""",
                (sid, config.to_stored(site.cfg, p2_path), json.dumps(["", None, "", "1.2", ""])),
            )[0]
        )
        conn.execute(
            """UPDATE published_file SET pending_path = library_path, pending_staged = %s,
                pending_size = %s, pending_step = 0, pending_parts = ARRAY[%s]::bigint[]
            WHERE id = %s""",
            (config.to_stored(site.cfg, staged), staged.stat().st_size, pf2, pf1),
        )
        conn.execute(
            "INSERT INTO reach (published_file_id, decision_id, listed_at) VALUES (%s, 1, %s)",
            (pf1, db.now(conn)),
        )
        conn.execute(
            "INSERT INTO offer (published_file_id, content_digest, page, region, offered_at)"
            ' VALUES (%s, %s, 0, \'{"kind":"page"}\', %s)',
            (pf1, digest, db.now(conn)),
        )
    with closing(db.connect(site.cfg)) as conn:
        row = db.one_row(conn, "SELECT * FROM published_file WHERE id = %s", (pf1,))
        rewrite.finish(_test_ctx(site.cfg, conn, "export"), row)
        open_reach = reach.list_open(conn)
        assert open_reach
        assert open_reach[0].published_file_id == pf1
        offer_row = conn.execute("SELECT count(*) FROM offer WHERE published_file_id = %s", (pf1,)).fetchone()
        assert offer_row is not None
        assert offer_row[0] == 0


@budget(load="pool", seconds=30)
def test_rework_comicinfo_sparse_pages_and_exact_progress_shift(tmp_path: Path, monkeypatch):
    """Sparse/unsorted `<Pages>` keep exact indices; progress shift counts only dropped pages < read."""
    site = Site(tmp_path, monkeypatch)
    pages = [
        ("001.jpg", _img_bytes(_noise_page(1), "JPEG")),
        ("002.jpg", _img_bytes(_noise_page(2), "JPEG")),
        ("003.jpg", _img_bytes(_noise_page(3), "JPEG")),
        ("004.jpg", _img_bytes(_noise_page(4), "JPEG")),
    ]
    _sid, pf_id, lib_path, digest = _seed_series_and_file(site, pages)
    # Overwrite ComicInfo.xml with sparse & unsorted <Pages> (Image=3 before Image=0; Image=2 dropped)
    sparse_xml = comicinfo.build(
        {"Series": "Alpha", "Volume": "1", "Number": "1", "Title": "Chapter 1", "PageCount": 4},
        [
            {"Image": "3", "DoublePage": "true"},
            {"Image": "0", "Type": "FrontCover"},
        ],
    )
    archive.write(lib_path, [*pages, (archive.COMICINFO, sparse_xml)])
    digest = archive.pages_digest(lib_path) or ""
    with closing(db.connect(site.cfg)) as conn:
        (ch_id,) = rework.queue(site.cfg, conn, [pf_id])
        cause: edit.UnitCause = {"kind": "unit", "unit": 1, "decision": 1, "rule": None}
        ed: edit.Edit = {"version": 1, "ops": [{"op": "remove_page", "page": 2, "cause": cause}]}
        with db.transaction(conn):
            _save_rework_dossier(conn, ch_id, digest, ed)
        ctx = _test_ctx(site.cfg, conn, "process")
        ch = _claim_ch(conn, ch_id, "convert")
        out = rework.convert_run(ctx, ch)
        assert isinstance(out, workflow.Done)
        with db.transaction(conn):
            assert out.record is not None
            out.record(conn)
        ch = _claim_ch(conn, ch_id, "comicinfo")
        ci_out = rework.comicinfo_run(ctx, ch)
        assert isinstance(ci_out, workflow.Done)
        with db.transaction(conn):
            assert ci_out.record is not None
            ci_out.record(conn)
        staged = config.to_local(site.cfg, ch["staged_path"])
        with zipfile.ZipFile(staged) as z:
            entries = comicinfo.read_pages(z.read(archive.COMICINFO))
        by_img = {e["Image"]: e for e in entries}
        assert set(by_img) == {"0", "2"}
        assert by_img["0"]["Type"] == "FrontCover"
        assert by_img["2"]["DoublePage"] == "true"
        # Progress shift: read=1, dropped=[2] (after read) -> shift MUST be 0 (not proportional)
        ch = _claim_ch(conn, ch_id, "publish")
        monkeypatch.setattr(
            ctx.kavita,
            "series_files",
            lambda _kid: [
                {
                    "path": lib_path,
                    "pages": 4,
                    "pages_read": 1,
                    "modified": "2026-01-01T00:00:00",
                    "size": lib_path.stat().st_size,
                    "format": 1,
                }
            ],
        )
        pub_out = rework.publish_run(ctx, ch)
        assert isinstance(pub_out, workflow.Done)
        with db.transaction(conn):
            assert pub_out.record is not None
            pub_out.record(conn)
        shift = db.one_row(conn, "SELECT carry_page_shift FROM published_file WHERE id = %s", (pf_id,))[0]
        assert shift == 0


@budget(load="pool", seconds=30)
def test_ordinary_rework_exact_progress_shift_15_of_20(tmp_path: Path, monkeypatch):
    """Ordinary rework with 15/20 read and page 19 dropped keeps exact shift 0 (not proportional -1)."""
    site = Site(tmp_path, monkeypatch)
    pages = [(f"{i + 1:03d}.jpg", _img_bytes(_noise_page(10 + i, 40, 60), "JPEG")) for i in range(20)]
    _sid, pf_id, lib_path, digest = _seed_series_and_file(site, pages)
    with closing(db.connect(site.cfg)) as conn:
        (ch_id,) = rework.queue(site.cfg, conn, [pf_id])
        cause: edit.UnitCause = {"kind": "unit", "unit": 1, "decision": 1, "rule": None}
        ed: edit.Edit = {"version": 1, "ops": [{"op": "remove_page", "page": 19, "cause": cause}]}
        with db.transaction(conn):
            _save_rework_dossier(conn, ch_id, digest, ed)
        ctx = _test_ctx(site.cfg, conn, "process")
        ch = _claim_ch(conn, ch_id, "convert")
        out = rework.convert_run(ctx, ch)
        assert isinstance(out, workflow.Done)
        with db.transaction(conn):
            assert out.record is not None
            out.record(conn)
        ch = _claim_ch(conn, ch_id, "publish")
        monkeypatch.setattr(
            ctx.kavita,
            "series_files",
            lambda _kid: [
                {
                    "path": lib_path,
                    "pages": 20,
                    "pages_read": 15,
                    "modified": "2026-01-01T00:00:00",
                    "size": lib_path.stat().st_size,
                    "format": 1,
                }
            ],
        )
        pub_out = rework.publish_run(ctx, ch)
        assert isinstance(pub_out, workflow.Done)
        with db.transaction(conn):
            assert pub_out.record is not None
            pub_out.record(conn)
        row = db.one_row(conn, "SELECT carry_page_shift, pending_copy FROM published_file WHERE id = %s", (pf_id,))
        assert row["carry_page_shift"] == 0
        assert "reshaped" not in row["pending_copy"]["values"]


@budget(load="pool", seconds=30)
def test_legacy_rework_result_without_reshaped_keys(tmp_path: Path, monkeypatch):
    """Pre-deploy convert_result lacking reshaped/reshape_delta succeeds in comicinfo_run and publish_run."""
    site = Site(tmp_path, monkeypatch)
    pages = [(f"{i + 1:03d}.jpg", _img_bytes(_noise_page(30 + i, 40, 60), "JPEG")) for i in range(4)]
    _sid, pf_id, lib_path, digest = _seed_series_and_file(site, pages)
    with closing(db.connect(site.cfg)) as conn:
        (ch_id,) = rework.queue(site.cfg, conn, [pf_id])
        cause: edit.UnitCause = {"kind": "unit", "unit": 1, "decision": 1, "rule": None}
        ed: edit.Edit = {"version": 1, "ops": [{"op": "remove_page", "page": 3, "cause": cause}]}
        with db.transaction(conn):
            _save_rework_dossier(conn, ch_id, digest, ed)
        ctx = _test_ctx(site.cfg, conn, "process")
        ch = _claim_ch(conn, ch_id, "convert")
        out = rework.convert_run(ctx, ch)
        assert isinstance(out, workflow.Done)
        with db.transaction(conn):
            assert out.record is not None
            out.record(conn)
            raw_res = json.loads(db.one_row(conn, "SELECT convert_result FROM chapter WHERE id = %s", (ch_id,))[0])
            raw_res.pop("reshaped", None)
            raw_res.pop("reshape_delta", None)
            conn.execute("UPDATE chapter SET convert_result = %s WHERE id = %s", (json.dumps(raw_res), ch_id))
        ch = _claim_ch(conn, ch_id, "comicinfo")
        ci_out = rework.comicinfo_run(ctx, ch)
        assert isinstance(ci_out, workflow.Done)
        with db.transaction(conn):
            assert ci_out.record is not None
            ci_out.record(conn)
        ch = _claim_ch(conn, ch_id, "publish")
        monkeypatch.setattr(
            ctx.kavita,
            "series_files",
            lambda _kid: [
                {
                    "path": lib_path,
                    "pages": 4,
                    "pages_read": 2,
                    "modified": "2026-01-01T00:00:00",
                    "size": lib_path.stat().st_size,
                    "format": 1,
                }
            ],
        )
        pub_out = rework.publish_run(ctx, ch)
        assert isinstance(pub_out, workflow.Done)
        with db.transaction(conn):
            assert pub_out.record is not None
            pub_out.record(conn)
        row = db.one_row(conn, "SELECT carry_page_shift, pending_copy FROM published_file WHERE id = %s", (pf_id,))
        assert row["carry_page_shift"] == 0
        assert "reshaped" not in row["pending_copy"]["values"]


def _publish_restitch(monkeypatch, ctx, ids: tuple[int, int], lib_path: Path, progress: tuple[int, int]):
    ch_id, pf_id = ids
    old_pages, read = progress
    conn = ctx.conn
    ch = _claim_ch(conn, ch_id, "publish")
    monkeypatch.setattr(
        ctx.kavita,
        "series_files",
        lambda _kid: [
            {
                "path": lib_path,
                "pages": old_pages,
                "pages_read": read,
                "modified": "2026-01-01T00:00:00",
                "size": lib_path.stat().st_size,
                "format": 1,
            }
        ],
    )
    pub_out = rework.publish_run(ctx, ch)
    assert isinstance(pub_out, workflow.Done)
    with db.transaction(conn):
        assert pub_out.record is not None
        pub_out.record(conn)
    return db.one_row(conn, "SELECT * FROM published_file WHERE id = %s", (pf_id,))


def _run_convert_and_comicinfo(ctx, conn, ch_id):
    ch = _claim_ch(conn, ch_id, "convert")
    out = rework.convert_run(ctx, ch)
    assert isinstance(out, workflow.Done)
    with db.transaction(conn):
        assert out.record is not None
        out.record(conn)
    ch = _claim_ch(conn, ch_id, "comicinfo")
    ci_out = rework.comicinfo_run(ctx, ch)
    assert isinstance(ci_out, workflow.Done)
    with db.transaction(conn):
        assert ci_out.record is not None
        ci_out.record(conn)
    return ch


@budget(load="pool", seconds=30)
def test_restitched_rework_cover_nested_zip_blank_reshaped_and_restore(tmp_path: Path, monkeypatch):
    """Restitched rework keeps cover.jpg + FrontCover, handles nested zip & blank, updates reshaped & restores."""
    site = Site(tmp_path, monkeypatch)
    rng = np.random.default_rng(91)
    pages = [
        ("cover.jpg", _img_bytes(rng.integers(30, 220, (120, 80, 3), dtype=np.uint8), "JPEG")),
        ("sub/01.jpg", _img_bytes(rng.integers(20, 230, (100, 80, 3), dtype=np.uint8), "JPEG")),
        ("sub/02.jpg", _img_bytes(rng.integers(20, 230, (100, 80, 3), dtype=np.uint8), "JPEG")),
        ("sub/03.jpg", _img_bytes(rng.integers(20, 230, (100, 80, 3), dtype=np.uint8), "JPEG")),
    ]
    _sid, pf_id, lib_path, _ = _seed_series_and_file(site, pages)
    xml = comicinfo.build(
        {"Series": "Alpha", "Volume": "1", "Number": "1", "Title": "Chapter 1", "PageCount": 4},
        [{"Image": "0", "Type": "FrontCover"}],
    )
    archive.write(lib_path, [*pages, (archive.COMICINFO, xml)])
    digest = archive.pages_digest(lib_path) or ""
    with closing(db.connect(site.cfg)) as conn:
        with db.transaction(conn):
            conn.execute("UPDATE published_file SET reshaped = 1 WHERE id = %s", (pf_id,))
        (ch_id,) = rework.queue(site.cfg, conn, [pf_id])
        cause: edit.UnitCause = {"kind": "unit", "unit": 1, "decision": 1, "rule": None}
        ed: edit.Edit = {
            "version": 1,
            "ops": [
                {"op": "blank", "page": 1, "box": [0, 0, 20, 20], "fill": [255, 255, 255], "cause": cause},
                {
                    "op": "divide",
                    "pages": 2,
                    "cuts": [0, 150, 300],
                    "cause": {"kind": "cleanup", "reason": "restitched"},
                },
            ],
        }
        with db.transaction(conn):
            _save_rework_dossier(conn, ch_id, digest, ed)
        ctx = _test_ctx(site.cfg, conn, "process")
        ch = _run_convert_and_comicinfo(ctx, conn, ch_id)
        assert not (config.abs_path(site.cfg["paths"]["scratch"]) / workflow.claim_name(ch)).exists()
        staged = config.to_local(site.cfg, ch["staged_path"])
        with zipfile.ZipFile(staged) as z:
            assert archive.archive_pages(z.namelist()) == ["001.jpg", "002.jpg", "cover.jpg"]
            by_img = {int(e["Image"]): e for e in comicinfo.read_pages(z.read(archive.COMICINFO))}
            out_ims = [Image.open(io.BytesIO(z.read(n))) for n in ("001.jpg", "002.jpg")]
        assert by_img[2].get("Type") == "FrontCover"
        assert not rework.strip.is_restitched(lambda k: out_ims[k], [im.size for im in out_ims], [1.42])
        pf = _publish_restitch(monkeypatch, ctx, (ch_id, pf_id), lib_path, (4, 2))
        assert pf["pending_copy"]["values"]["reshaped"] == 2
        assert pf["carry_page_shift"] == rewrite.copy_shift(2, 4, 3)
        exp_ctx = _test_ctx(site.cfg, conn, "export")
        rewrite.finish(exp_ctx, pf)
        with db.transaction(conn):
            conn.execute("UPDATE chapter SET status = 'done', claimed_by = NULL WHERE id = %s", (ch_id,))
            conn.execute("UPDATE published_file SET indexed_since = NULL, carry_cover = FALSE WHERE id = %s", (pf_id,))
        monkeypatch.setattr(
            exp_ctx.kavita,
            "series_files",
            lambda _kid: [
                {
                    "path": lib_path,
                    "pages": 3,
                    "pages_read": 1,
                    "modified": "2026-01-02T00:00:00",
                    "size": lib_path.stat().st_size,
                    "format": 1,
                }
            ],
        )
        assert restore.run(exp_ctx, [pf_id]) == (1, [])
        rewrite.finish(
            exp_ctx,
            db.one_row(conn, "SELECT * FROM published_file WHERE id = %s", (pf_id,)),
        )
        reverted = db.one_row(conn, "SELECT reshaped, pages_out FROM published_file WHERE id = %s", (pf_id,))
        assert (reverted["reshaped"], reverted["pages_out"]) == (1, 4)


@budget(load="pool", seconds=30)
def test_restitched_rework_avif_400_chroma_and_missing_av1c(tmp_path: Path, monkeypatch):
    """Restitched AVIF rework accepts '400' chroma and holds NeedsHuman when no av1C is readable."""
    site = Site(tmp_path, monkeypatch)
    pages = [(f"{i + 1:03d}.avif", _img_bytes(_noise_page(70 + i, 40, 60), "PNG")) for i in range(2)]
    _sid, pf_id, _lib_path, digest = _seed_series_and_file(site, pages)
    with closing(db.connect(site.cfg)) as conn:
        (ch_id,) = rework.queue(site.cfg, conn, [pf_id])
        ed: edit.Edit = {
            "version": 1,
            "ops": [
                {"op": "divide", "pages": 2, "cuts": [0, 60, 120], "cause": {"kind": "cleanup", "reason": "restitched"}}
            ],
        }
        with db.transaction(conn):
            _save_rework_dossier(conn, ch_id, digest, ed)
        monkeypatch.setattr(rework.rebuild_encode, "detect_format", lambda _raw: images.AVIF)
        monkeypatch.setattr(rework.images, "avif_chroma", lambda _raw: None)
        ctx = _test_ctx(site.cfg, conn, "process")
        ch = _claim_ch(conn, ch_id, "convert")
        out_none = rework.convert_run(ctx, ch)
        assert isinstance(out_none, workflow.NeedsHuman)
        assert "av1C" in out_none.reason

        seen_raw: list[bytes] = []

        def fake_encode(_cfg, members, _cal_q, _opts):
            seen_raw.extend(m.raw_source for m in members)
            return (
                {m.name: _img_bytes(_noise_page(99, 40, 60), "PNG") for m in members},
                {m.archive_index: (100, 40, 60) for m in members},
            )

        monkeypatch.setattr(rework.images, "avif_chroma", lambda _raw: "400")
        monkeypatch.setattr(rework.rebuild_encode, "encode_rebuilt", fake_encode)
        out_400 = rework.convert_run(ctx, ch)
        assert isinstance(out_400, workflow.Done)
        assert seen_raw
        assert seen_raw[0] == pages[0][1]


@budget(load="pool", seconds=30)
def test_restitched_rework_volume_cover_frontcover_and_infill(tmp_path: Path, monkeypatch):
    """Restitched rework tags 000_cover FrontCover from cover_state and runs infill before rendering."""
    site = Site(tmp_path, monkeypatch)
    rng = np.random.default_rng(92)
    pages = [
        ("000_cover.jpg", _img_bytes(rng.integers(30, 220, (80, 60, 3), dtype=np.uint8), "JPEG")),
        ("001.jpg", _img_bytes(rng.integers(20, 230, (80, 60, 3), dtype=np.uint8), "JPEG")),
        ("002.jpg", _img_bytes(rng.integers(20, 230, (80, 60, 3), dtype=np.uint8), "JPEG")),
    ]
    _sid, pf_id, _lib_path, digest = _seed_series_and_file(site, pages)
    infill_calls: list[tuple[int, int]] = []

    def fake_inpaint(rgb, mask):
        infill_calls.append((rgb.shape[0], int(mask.sum())))
        return np.full_like(rgb, 240)

    monkeypatch.setattr(rework.inpaint, "for_config", lambda _cfg: fake_inpaint)
    with closing(db.connect(site.cfg)) as conn:
        with db.transaction(conn):
            conn.execute("UPDATE published_file SET cover_state = 'volume:1' WHERE id = %s", (pf_id,))
        (ch_id,) = rework.queue(site.cfg, conn, [pf_id])
        ops = [
            audits.infill(1, 1, (0, 0, 10, 10)),
            {
                "op": "divide",
                "pages": 2,
                "cuts": [0, 80, 160],
                "cause": {"kind": "cleanup", "reason": "restitched"},
            },
        ]
        audits.save_dossier(conn, ch_id, ops, digest=digest)
        ch = _run_convert_and_comicinfo(_test_ctx(site.cfg, conn, "process"), conn, ch_id)
        assert infill_calls
        staged = config.to_local(site.cfg, ch["staged_path"])
        with zipfile.ZipFile(staged) as z:
            by_img = {int(e["Image"]): e for e in comicinfo.read_pages(z.read(archive.COMICINFO))}
        assert by_img[0].get("Type") == "FrontCover"
    folder = audits.folder(site.cfg, ch_id)
    expected = np.asarray(Image.open(io.BytesIO(pages[1][1])).convert("RGB")).copy()
    assert np.array_equal(audits.picture(folder / "before.png")[1], expected)
    expected[:10, :10] = 240
    assert np.array_equal(audits.picture(folder / "after.png")[1], expected)


@budget(load="pool", seconds=30)
def test_restitched_rework_cleans_scratch_on_encode_error(tmp_path: Path, monkeypatch):
    site = Site(tmp_path, monkeypatch)
    pages = [(f"{i + 1:03d}.jpg", _img_bytes(_noise_page(80 + i, 40, 60), "JPEG")) for i in range(2)]
    _sid, pf_id, _lib_path, digest = _seed_series_and_file(site, pages)
    with closing(db.connect(site.cfg)) as conn:
        (ch_id,) = rework.queue(site.cfg, conn, [pf_id])
        ed: edit.Edit = {
            "version": 1,
            "ops": [
                {
                    "op": "divide",
                    "pages": 2,
                    "cuts": [0, 60, 120],
                    "cause": {"kind": "cleanup", "reason": "restitched"},
                }
            ],
        }
        with db.transaction(conn):
            _save_rework_dossier(conn, ch_id, digest, ed)
        ctx = _test_ctx(site.cfg, conn, "process")
        ch = _claim_ch(conn, ch_id, "convert")

        def boom(*_a, **_kw):
            msg = "forced encode failure"
            raise rework.errors.CommandError(msg)

        monkeypatch.setattr(rework.rebuild_encode, "encode_rebuilt", boom)
        out = rework.convert_run(ctx, ch)
        assert isinstance(out, workflow.NeedsHuman)
        scratch_dir = config.abs_path(site.cfg["paths"]["scratch"]) / workflow.claim_name(ch)
        assert not scratch_dir.exists()


@budget(load="pool", seconds=30)
def test_rework_transfer_offers_dedupes_and_subsumes_rows(tmp_path: Path, monkeypatch):
    """Queueing a rework deduplicates identical pending offers and subsumes row offers under whole-page."""
    site = Site(tmp_path, monkeypatch)
    pages = [("001.jpg", _img_bytes(_noise_page(1), "JPEG")), ("002.jpg", _img_bytes(_noise_page(2), "JPEG"))]
    _sid, pf_id, _lib_path, digest = _seed_series_and_file(site, pages)
    with closing(db.connect(site.cfg)) as conn:
        with db.transaction(conn):
            conn.execute(
                "INSERT INTO offer (published_file_id, content_digest, page, region, offered_at)"
                ' VALUES (%s, %s, 0, \'{"kind":"rows","start":0,"end":10}\', %s),'
                ' (%s, %s, 1, \'{"kind":"page"}\', %s),'
                " (%s, 'stale-digest', 0, '{\"kind\":\"page\"}', %s)",
                (pf_id, digest, db.now(conn), pf_id, digest, db.now(conn), pf_id, db.now(conn)),
            )
        (ch_id,) = rework.queue(
            site.cfg,
            conn,
            [pf_id],
            rework.QueueOptions(offers=((0, offer_mod.WHOLE_PAGE), (1, offer_mod.OfferRegion("rows", 0, 10)))),
        )
        rows = offer_mod.chapter_offers(conn, ch_id, digest)
        assert [(r.page, r.region.kind) for r in rows] == [(1, "page"), (0, "page")]
        leftover = conn.execute("SELECT count(*) FROM offer WHERE published_file_id = %s", (pf_id,)).fetchone()
        assert leftover is not None
        assert leftover[0] == 0


@budget(load="pure")
@pytest.mark.parametrize(
    "change",
    [
        {"pages_out": None},
        {"pages_in": True},
        {"dropped": [True]},
        {"dropped": ["1"]},
        {"dropped_names": [1]},
        {"format": {"AVIF": "2"}},
        {"rework": False},
        {"reshaped": "yes"},
        {"reshape_delta": True},
        {"unknown": 1},
    ],
)
def test_a_stored_result_of_another_shape_is_refused(change):
    result = {
        "rework": True,
        "pages_in": 3,
        "pages_out": 2,
        "dropped": [1],
        "dropped_names": ["001.jpg"],
        "format": {"AVIF": 2},
        "junk": 0,
        "page0_changed": False,
    }
    assert rework.read_result(json.dumps(result)) == result
    restitched = result | {"reshaped": True, "reshape_delta": -2}
    assert rework.read_result(json.dumps(restitched)) == restitched
    with pytest.raises(ValueError, match="not a rework result"):
        rework.read_result(json.dumps(result | change))


@budget(load="pool", seconds=30)
def test_restitched_rework_modal_format_chroma_and_unsupported(tmp_path: Path, monkeypatch):
    site = Site(tmp_path, monkeypatch)
    pages = [(f"{i + 1:03d}.png", _img_bytes(_noise_page(40 + i, 40, 60), "PNG")) for i in range(4)]
    _sid, pf_id, _lib_path, digest = _seed_series_and_file(site, pages)
    with closing(db.connect(site.cfg)) as conn:
        (ch_id,) = rework.queue(site.cfg, conn, [pf_id])
        ed: edit.Edit = {
            "version": 1,
            "ops": [
                {
                    "op": "divide",
                    "pages": 2,
                    "cuts": [0, 120, 240],
                    "cause": {"kind": "cleanup", "reason": "restitched"},
                }
            ],
        }
        with db.transaction(conn):
            _save_rework_dossier(conn, ch_id, digest, ed)
        ctx = _test_ctx(site.cfg, conn, "process")
        ch = _claim_ch(conn, ch_id, "convert")

        seen: list[tuple[str, bytes]] = []

        def fake_encode(_cfg, members, _cal_q, _opts):
            seen.extend((m.fmt, m.raw_source) for m in members)
            return (
                {m.name: _img_bytes(_noise_page(99, 40, 60), "PNG") for m in members},
                {m.archive_index: (100, 40, 60) for m in members},
            )

        monkeypatch.setattr(rework.rebuild_encode, "encode_rebuilt", fake_encode)

        # Modal selection picks JPEG over PNG.
        seq_modal = [images.PNG, images.JPEG, images.JPEG, images.PNG]
        idx = 0

        def next_fmt(_raw):
            nonlocal idx
            out = seq_modal[idx % len(seq_modal)]
            idx += 1
            return out

        monkeypatch.setattr(rework.rebuild_encode, "detect_format", next_fmt)
        seq_modal[:] = [images.PNG, images.JPEG, images.JPEG, images.JPEG]
        assert isinstance(rework.convert_run(ctx, ch), workflow.Done)
        assert seen[0][0] == images.JPEG

        # Tie-breaking follows FORMAT_ORDER.
        seen.clear()
        idx = 0
        seq_modal[:] = [images.JPEG, images.PNG, images.JPEG, images.PNG]
        expected_tie = min((images.JPEG, images.PNG), key=rework.rebuild_encode.FORMAT_ORDER.index)
        assert isinstance(rework.convert_run(ctx, ch), workflow.Done)
        assert seen[0][0] == expected_tie

        # AVIF picks highest chroma (444 > 422 > 420 > 400, ignoring None).
        seen.clear()
        chroma_seq = [None, "400", "420", "444"]
        c_idx = 0

        def next_chroma(_raw):
            nonlocal c_idx
            out = chroma_seq[c_idx % len(chroma_seq)]
            c_idx += 1
            return out

        monkeypatch.setattr(rework.rebuild_encode, "detect_format", lambda _raw: images.AVIF)
        monkeypatch.setattr(rework.images, "avif_chroma", next_chroma)
        assert isinstance(rework.convert_run(ctx, ch), workflow.Done)
        assert seen[0][0] == images.AVIF
        assert seen[0][1] == pages[3][1]

        # Unsupported format (GIF) returns NeedsHuman.
        monkeypatch.setattr(rework.rebuild_encode, "detect_format", lambda _raw: "GIF")
        out_bad = rework.convert_run(ctx, ch)
        assert isinstance(out_bad, workflow.NeedsHuman)


@budget(load="pool", seconds=30)
def test_restitched_rework_remove_page_rows_null_reshaped_and_decode_error(tmp_path: Path, monkeypatch):
    """Restitched rework applies remove_page/remove_rows, omits reshaped when NULL, and holds decode errors."""
    site = Site(tmp_path, monkeypatch)
    rng = np.random.default_rng(93)
    pages = [
        ("001.jpg", _img_bytes(rng.integers(20, 230, (100, 80, 3), dtype=np.uint8), "JPEG")),
        ("002.jpg", _img_bytes(rng.integers(20, 230, (100, 80, 3), dtype=np.uint8), "JPEG")),
        ("003.jpg", _img_bytes(rng.integers(20, 230, (100, 80, 3), dtype=np.uint8), "JPEG")),
        ("004.jpg", _img_bytes(rng.integers(20, 230, (100, 80, 3), dtype=np.uint8), "JPEG")),
    ]
    _sid, pf_id, lib_path, digest = _seed_series_and_file(site, pages)
    with closing(db.connect(site.cfg)) as conn:
        (ch_id,) = rework.queue(site.cfg, conn, [pf_id])
        cause: edit.UnitCause = {"kind": "unit", "unit": 1, "decision": 1, "rule": None}
        ed: edit.Edit = {
            "version": 1,
            "ops": [
                {"op": "remove_page", "page": 0, "cause": cause},
                {"op": "remove_rows", "page": 1, "rows": [0, 20], "cause": cause},
                {
                    "op": "divide",
                    "pages": 2,
                    "cuts": [0, 140, 280],
                    "cause": {"kind": "cleanup", "reason": "restitched"},
                },
            ],
        }
        with db.transaction(conn):
            _save_rework_dossier(conn, ch_id, digest, ed)
        ctx = _test_ctx(site.cfg, conn, "process")
        ch = _run_convert_and_comicinfo(ctx, conn, ch_id)
        res = rework.read_result(ch["convert_result"])
        assert res["dropped"] == [0]
        assert res.get("reshaped") is True
        assert res.get("reshape_delta") == 3 - 2
        assert res["junk"] > 0
        pf = _publish_restitch(monkeypatch, ctx, (ch_id, pf_id), lib_path, (4, 2))
        assert "reshaped" not in pf["pending_copy"]["values"]

        ch_retry = _claim_ch(conn, ch_id, "convert")

        def bad_render(*_a, **_kw):
            msg = "truncated JPEG body"
            raise OSError(msg)

        monkeypatch.setattr(rework.strip, "render", bad_render)
        out = rework.convert_run(ctx, ch_retry)
        assert isinstance(out, workflow.NeedsHuman)
        assert "decode failed" in out.reason


@budget(load="pool", seconds=30)
def test_read_live_cbz_opens_archive_once_and_handles_missing_and_corrupt(tmp_path: Path, monkeypatch):
    site = Site(tmp_path, monkeypatch)
    good_pages = [("001.jpg", _img_bytes(_noise_page(1), "JPEG"))]
    _sid, pf_id, lib_path, digest = _seed_series_and_file(site, good_pages)
    with closing(db.connect(site.cfg)) as conn:
        (ch_id,) = rework.queue(site.cfg, conn, [pf_id])
        with db.transaction(conn):
            _save_rework_dossier(conn, ch_id, digest, edit.empty_edit())
        ch = _claim_ch(conn, ch_id, "convert")
        ctx = _test_ctx(site.cfg, conn, "process")

        opens = 0
        real_zip = zipfile.ZipFile

        def counting_zip(file, *args, **kw):
            nonlocal opens
            if isinstance(file, (str, Path)) and Path(file) == lib_path:
                opens += 1
            return real_zip(file, *args, **kw)

        monkeypatch.setattr(zipfile, "ZipFile", counting_zip)
        out = rework.convert_run(ctx, ch)
        assert isinstance(out, workflow.Done)
        # 1 open in _read_live_cbz (pages + digest + ComicInfo.xml) + 1 in copy_replacing.
        assert opens == 2

        # Post-exists FileNotFoundError returns "is missing" (not raised).
        def vanish(*_a, **_kw):
            raise FileNotFoundError(lib_path)

        monkeypatch.setattr(zipfile, "ZipFile", vanish)
        out_missing = rework.convert_run(ctx, ch)
        assert isinstance(out_missing, workflow.NeedsHuman)
        assert "is missing" in out_missing.reason

        # Dropped share FileNotFoundError propagates.
        def dropped(*_a, **_kw):
            err = WinFileNotFoundError(2, "The network path was not found", str(lib_path))
            err.winerror = next(iter(errors.SHARE_WINERRORS))
            raise err

        monkeypatch.setattr(zipfile, "ZipFile", dropped)
        with pytest.raises(FileNotFoundError):
            rework.convert_run(ctx, ch)

        # Corrupt archive reports "cannot be read".
        monkeypatch.setattr(zipfile, "ZipFile", real_zip)
        lib_path.write_bytes(b"not a zip file")
        out_corrupt = rework.convert_run(ctx, ch)
        assert isinstance(out_corrupt, workflow.NeedsHuman)
        assert "cannot be read" in out_corrupt.reason

        # Modified valid CBZ still reports digest mismatch before missing ComicInfo.xml.
        _make_cbz(lib_path, [("001.jpg", _img_bytes(_noise_page(2), "JPEG"))], with_comicinfo=False)
        out_mismatch = rework.convert_run(ctx, ch)
        assert isinstance(out_mismatch, workflow.NeedsHuman)
        assert "digest mismatch" in out_mismatch.reason
        assert digest != archive.digest_or_none(lib_path)


@budget(load="pool", seconds=30)
def test_rework_staging_omits_comicinfo_and_comicinfo_appends_with_fallback(tmp_path: Path, monkeypatch):
    """In-place rework omits `ComicInfo.xml`; `comicinfo_run` appends, and falls back when one is already present."""
    site = Site(tmp_path, monkeypatch)
    pages = [
        ("001.jpg", _img_bytes(_noise_page(1, 80, 100), "JPEG")),
        ("002.jpg", _img_bytes(_noise_page(2, 80, 100), "JPEG")),
    ]
    _sid, pf_id, _lib_path, digest = _seed_series_and_file(site, pages, layout="strip")
    with closing(db.connect(site.cfg)) as conn:
        (ch_id,) = rework.queue(site.cfg, conn, [pf_id])
        cause: edit.UnitCause = {"kind": "unit", "unit": 1, "decision": 1, "rule": None}
        ed: edit.Edit = {"version": 1, "ops": [{"op": "remove_rows", "page": 1, "rows": [0, 100], "cause": cause}]}
        with db.transaction(conn):
            _save_rework_dossier(conn, ch_id, digest, ed)
        ch = _claim_ch(conn, ch_id, "convert")
        out = rework.convert_run(_test_ctx(site.cfg, conn, "process"), ch)
        assert isinstance(out, workflow.Done)
        with db.transaction(conn):
            assert out.record is not None
            out.record(conn)
        ch = _claim_ch(conn, ch_id, "comicinfo")
        staged = config.to_local(site.cfg, ch["staged_path"])
        with zipfile.ZipFile(staged) as z:
            assert not any(archive.is_comicinfo(n) for n in z.namelist())
        orig_bytes = staged.read_bytes()

        def fail_replace(*_a, **_kw):
            msg = "replace_member must not run when ComicInfo.xml is absent"
            raise AssertionError(msg)

        real_replace = archive.replace_member
        with monkeypatch.context() as mp:
            mp.setattr(archive, "replace_member", fail_replace)
            ci_out = rework.comicinfo_run(_test_ctx(site.cfg, conn, "export"), ch)
        assert isinstance(ci_out, workflow.Done)
        assert archive.read_comicinfo(staged) is not None

        # Pre-existing staged CBZ containing ComicInfo.xml still succeeds via append_member's fallback.
        staged.write_bytes(orig_bytes)
        archive.append_member(staged, archive.COMICINFO, b"<ComicInfo><Series>Old</Series></ComicInfo>")
        with monkeypatch.context() as mp:
            calls: list[str] = []

            def spy_replace(cbz, name, data):
                calls.append(name)
                return real_replace(cbz, name, data)

            mp.setattr(archive, "replace_member", spy_replace)
            ci_out2 = rework.comicinfo_run(_test_ctx(site.cfg, conn, "export"), ch)
        assert isinstance(ci_out2, workflow.Done)
        assert calls == [archive.COMICINFO]


@budget(load="pool", seconds=30)
def test_rework_publish_skips_pages_digest_and_rejects_lost_or_resized_staged(tmp_path: Path, monkeypatch):
    """`rework.publish_run` never hashes `staged` and raises `FileNotFoundError` if `staged` is missing or resized."""
    site = Site(tmp_path, monkeypatch)
    pages = [
        ("001.jpg", _img_bytes(_noise_page(1, 80, 100), "JPEG")),
        ("002.jpg", _img_bytes(_noise_page(2, 80, 100), "JPEG")),
    ]
    _sid, pf_id, _lib_path, digest = _seed_series_and_file(site, pages, layout="strip")
    with closing(db.connect(site.cfg)) as conn:
        (ch_id,) = rework.queue(site.cfg, conn, [pf_id])
        cause: edit.UnitCause = {"kind": "unit", "unit": 1, "decision": 1, "rule": None}
        ed: edit.Edit = {"version": 1, "ops": [{"op": "remove_rows", "page": 1, "rows": [0, 100], "cause": cause}]}
        with db.transaction(conn):
            _save_rework_dossier(conn, ch_id, digest, ed)
        ch = _claim_ch(conn, ch_id, "convert")
        out = rework.convert_run(_test_ctx(site.cfg, conn, "process"), ch)
        assert isinstance(out, workflow.Done)
        with db.transaction(conn):
            assert out.record is not None
            out.record(conn)
        ch = _claim_ch(conn, ch_id, "comicinfo")
        ci_out = rework.comicinfo_run(_test_ctx(site.cfg, conn, "export"), ch)
        assert isinstance(ci_out, workflow.Done)
        with db.transaction(conn):
            assert ci_out.record is not None
            ci_out.record(conn)
        ch = _claim_ch(conn, ch_id, "publish")
        staged = config.to_local(site.cfg, ch["staged_path"])
        saved = staged.read_bytes()

        def fail_digest(*_a, **_kw):
            msg = "rework.publish_run must not call archive.pages_digest"
            raise AssertionError(msg)

        monkeypatch.setattr(archive, "pages_digest", fail_digest)
        ctx = _test_ctx(site.cfg, conn, "export")
        monkeypatch.setattr(
            ctx.kavita,
            "series_files",
            lambda _kid: [
                {
                    "path": _lib_path,
                    "pages": 2,
                    "pages_read": 0,
                    "modified": "2026-01-01T00:00:00",
                    "size": _lib_path.stat().st_size,
                    "format": 1,
                }
            ],
        )
        staged.unlink()
        with pytest.raises(FileNotFoundError, match="missing"):
            rework.publish_run(ctx, ch)
        staged.write_bytes(saved + b"extra")
        with pytest.raises(FileNotFoundError, match="size"):
            rework.publish_run(ctx, ch)
        staged.write_bytes(saved)
        pub_out = rework.publish_run(ctx, ch)
        assert isinstance(pub_out, workflow.Done)
        with db.transaction(conn):
            assert pub_out.record is not None
            pub_out.record(conn)
        ((pending_copy,),) = site.rows("SELECT pending_copy FROM published_file WHERE id = %s", pf_id)
        assert "digest" not in pending_copy


@budget(load="pool", seconds=30)
def test_rework_restitch_staging_omits_comicinfo(tmp_path: Path, monkeypatch):
    """Restitched rework staging omits `ComicInfo.xml`."""
    site = Site(tmp_path, monkeypatch)
    pages = [
        ("001.png", _img_bytes(_noise_page(1, 120, 171), "PNG")),
        ("002.png", _img_bytes(_noise_page(2, 120, 171), "PNG")),
        ("003.png", _img_bytes(_noise_page(3, 120, 171), "PNG")),
    ]
    _sid, pf_id, _lib_path, digest = _seed_series_and_file(site, pages, layout="pages")
    with closing(db.connect(site.cfg)) as conn:
        (ch_id,) = rework.queue(site.cfg, conn, [pf_id])
        ed: edit.Edit = {
            "version": 1,
            "ops": [
                {
                    "op": "divide",
                    "pages": 3,
                    "cuts": [0, 171, 342, 513],
                    "cause": {"kind": "cleanup", "reason": "restitched"},
                }
            ],
        }
        with db.transaction(conn):
            _save_rework_dossier(conn, ch_id, digest, ed)
        ch = _claim_ch(conn, ch_id, "convert")
        out = rework.convert_run(_test_ctx(site.cfg, conn, "process"), ch)
        assert isinstance(out, workflow.Done)
        with db.transaction(conn):
            assert out.record is not None
            out.record(conn)
        ch = db.one_row(conn, "SELECT * FROM chapter WHERE id = %s", (ch_id,))
        with zipfile.ZipFile(config.to_local(site.cfg, ch["staged_path"])) as z:
            assert not any(archive.is_comicinfo(n) for n in z.namelist())


# ---------------------------------------------------------------- an infill's audit pictures


INFILL_BOX = (10, 40, 30, 60)


def _infill_rework(site: Site, conn: db.Connection, pages: list[tuple[str, bytes]], ops):
    """Queue a rework of a file of `pages`, its dossier the ops with an audit row per infill; claim it at convert."""
    _sid, pf_id, _lib_path, digest = _seed_series_and_file(site, pages)
    (ch_id,) = rework.queue(site.cfg, conn, [pf_id])
    dossier_id = audits.save_dossier(conn, ch_id, ops, digest=digest)
    return _test_ctx(site.cfg, conn, "process"), _claim_ch(conn, ch_id, "convert"), dossier_id


def _restitched(cuts: list[int]) -> edit.DivideOp:
    return {"op": "divide", "pages": len(cuts) - 1, "cuts": cuts, "cause": {"kind": "cleanup", "reason": "restitched"}}


_RESTITCH = _restitched([0, 120, 240])


@budget(load="pool", seconds=30)
@pytest.mark.parametrize("mode", ["RGBA", "L"])
@pytest.mark.parametrize("extra", [[], [_RESTITCH]], ids=["in place", "restitched"])
def test_a_reworks_audit_pictures_are_rgb_on_white(tmp_path: Path, monkeypatch, mode, extra):
    """Reworks a page with real alpha, and a gray one, holding an infill; checks both pictures' mode and pixels."""
    site = Site(tmp_path, monkeypatch)
    audits.paint_with(monkeypatch, 90)
    page = _noise_page(5)
    if mode == "RGBA":
        page = np.dstack([page, np.full((120, 80), 255, np.uint8)])
        page[:, 40:, 3] = 0
        expected = page[..., :3].copy()
        expected[:, 40:] = 255
    else:
        page = page[..., 0]
        expected = np.dstack([page] * 3)
    pages = [("001.png", _img_bytes(page)), ("002.png", _img_bytes(_noise_page(6)))]
    with closing(db.connect(site.cfg)) as conn:
        ctx, ch, _ = _infill_rework(site, conn, pages, [audits.infill(1, 0, INFILL_BOX), *extra])
        assert isinstance(rework.convert_run(ctx, ch), workflow.Done)
    folder = audits.folder(site.cfg, ch["id"])
    before_mode, before = audits.picture(folder / "before.png")
    after_mode, after = audits.picture(folder / "after.png")
    assert (before_mode, after_mode) == ("RGB", "RGB")
    assert np.array_equal(before, expected)
    expected[40:60, 10:30] = 90
    assert np.array_equal(after, expected)


@budget(load="pool", seconds=30)
@pytest.mark.parametrize("extra", [[], [_restitched([0, 100, 220])]], ids=["in place", "restitched"])
def test_a_reworks_audit_pictures_show_the_page_before_its_rows_go(tmp_path: Path, monkeypatch, extra):
    """Removes 20 rows above an infill; the pictures hold them, the staged pages do not."""
    site = Site(tmp_path, monkeypatch)
    audits.paint_with(monkeypatch, 90)
    pages = [("001.png", _img_bytes(_noise_page(5))), ("002.png", _img_bytes(_noise_page(6)))]
    cause = {"kind": "unit", "unit": 2, "decision": 1, "rule": None}
    ops = [
        {"op": "remove_rows", "page": 0, "rows": [0, 20], "cause": cause},
        audits.infill(1, 0, INFILL_BOX),
        *extra,
    ]
    with closing(db.connect(site.cfg)) as conn:
        ctx, ch, _ = _infill_rework(site, conn, pages, ops)
        out = rework.convert_run(ctx, ch)
        assert isinstance(out, workflow.Done)
        assert out.record is not None
        with db.transaction(conn):
            out.record(conn)
        heights = [p["height"] for p in json.loads(_claim_ch(conn, ch["id"], "comicinfo")["output_pages"])]
    assert sum(heights) == 220, "the staged pages lost the 20 rows"
    expected = _noise_page(5)
    folder = audits.folder(site.cfg, ch["id"])
    assert np.array_equal(audits.picture(folder / "before.png")[1], expected)
    expected[40:60, 10:30] = 90
    assert np.array_equal(audits.picture(folder / "after.png")[1], expected)


@budget(load="pool", seconds=30)
@pytest.mark.parametrize("extra", [[], [_restitched([0, 120, 240, 360])]], ids=["in place", "restitched"])
def test_a_reworks_pages_are_painted_as_1_after_another(tmp_path: Path, monkeypatch, extra):
    """Page 1 has 2 overlapping infills and ends last; the staged pages and the pictures are the serial painting's."""
    site = Site(tmp_path, monkeypatch)
    expected = [_noise_page(seed) for seed in (5, 6, 7)]
    first, last = expected[0].copy(), expected[2].copy()
    pages = [(f"{i:03d}.png", _img_bytes(page)) for i, page in enumerate(expected, start=1)]
    last_painted = threading.Event()

    def fill(patch, _mask):
        return np.full_like(patch, int(patch.sum()) % 251)  # the 2nd box's fill depends on the 1st's

    def fake_inpaint(patch, mask):
        if np.array_equal(patch, first):
            assert last_painted.wait(5), "page 3 is painted while page 1 is"
        elif np.array_equal(patch, last):
            last_painted.set()
        return fill(patch, mask)

    monkeypatch.setattr(inpaint, "for_config", lambda _cfg: fake_inpaint)
    infills = [
        audits.infill(unit, page, box)
        for unit, (page, box) in enumerate([(0, INFILL_BOX), (0, (20, 50, 50, 80)), (1, INFILL_BOX), (2, INFILL_BOX)])
    ]
    for op in infills:
        expected[op["page"]] = images.inpaint_blank(expected[op["page"]], op["box"], op["mask"], fill)
    with closing(db.connect(site.cfg)) as conn:
        ctx, ch, _ = _infill_rework(site, conn, pages, [*infills, *extra])
        out = rework.convert_run(ctx, ch)
        assert isinstance(out, workflow.Done)
        assert out.record is not None
        with db.transaction(conn):
            out.record(conn)
        ch = _claim_ch(conn, ch["id"], "comicinfo")
    with zipfile.ZipFile(config.to_local(site.cfg, ch["staged_path"])) as z:
        staged = [np.asarray(Image.open(io.BytesIO(z.read(n)))) for n in archive.archive_pages(z.namelist())]
    assert len(staged) == 3
    for got, page in zip(staged, expected, strict=True):
        assert np.array_equal(got, page)
    for k, op in enumerate(infills):
        after = audits.picture(audits.folder(site.cfg, ch["id"], k) / "after.png")[1]
        assert np.array_equal(after, expected[op["page"]]), "each infill's picture is its own page's"


@budget(load="pool", seconds=30)
@pytest.mark.parametrize("bad", [0, 1], ids=["first page", "last page"])
@pytest.mark.parametrize("extra", [[], [_RESTITCH]], ids=["in place", "restitched"])
def test_a_rework_with_a_bad_format_paints_nothing(tmp_path: Path, monkeypatch, extra, bad):
    """Blanks a GIF page beside an infilled one: the format is refused before any infill runs."""
    site = Site(tmp_path, monkeypatch)
    used = audits.paint_with(monkeypatch, 90)
    pages = [("001.png", _img_bytes(_noise_page(5))), ("002.png", _img_bytes(_noise_page(6)))]
    pages[bad] = (f"00{bad + 1}.gif", _img_bytes(_noise_page(6), "GIF"))
    cause = {"kind": "unit", "unit": 2, "decision": 1, "rule": None}
    blank = {"op": "blank", "page": bad, "box": [0, 0, 20, 20], "fill": [255, 255, 255], "cause": cause}
    with closing(db.connect(site.cfg)) as conn:
        ctx, ch, _ = _infill_rework(site, conn, pages, [audits.infill(1, 1 - bad, INFILL_BOX), blank, *extra])
        out = rework.convert_run(ctx, ch)
    assert isinstance(out, workflow.NeedsHuman)
    assert out.reason == (
        f"page {bad} (00{bad + 1}.gif) has format GIF: "
        "only AVIF, PNG, JPEG, WEBP_LOSSY, WEBP_LOSSLESS can be re-encoded"
    )
    assert used == []
    assert audits.written(site.cfg) == []


@budget(load="pool", seconds=30)
@pytest.mark.parametrize("extra", [[], [_RESTITCH]], ids=["in place", "restitched"])
def test_a_rework_with_an_undecodable_page_writes_no_picture(tmp_path: Path, monkeypatch, extra):
    """Blanks a page cut short after an infilled one: a person is told which page cannot be decoded, and why."""
    site = Site(tmp_path, monkeypatch)
    audits.paint_with(monkeypatch, 90)
    whole = _img_bytes(_noise_page(6))
    broken = whole[: len(whole) // 2]
    with pytest.raises(images.DECODE_ERRORS) as why:
        images.open_image(broken)
    cause = {"kind": "unit", "unit": 2, "decision": 1, "rule": None}
    blank = {"op": "blank", "page": 1, "box": [0, 0, 20, 20], "fill": [255, 255, 255], "cause": cause}
    pages = [("001.png", _img_bytes(_noise_page(5))), ("002.png", broken)]
    with closing(db.connect(site.cfg)) as conn:
        ctx, ch, _ = _infill_rework(site, conn, pages, [audits.infill(1, 0, INFILL_BOX), blank, *extra])
        out = rework.convert_run(ctx, ch)
    assert isinstance(out, workflow.NeedsHuman)
    assert out.reason == f"page 1 (002.png) cannot be decoded: {why.value}"
    assert audits.written(site.cfg) == []


@budget(load="pool", seconds=30)
@pytest.mark.parametrize("failing", ["decode", "inpaint"])
@pytest.mark.parametrize("extra", [[], [_RESTITCH]], ids=["in place", "restitched"])
def test_a_share_error_while_a_rework_paints_is_raised(tmp_path: Path, monkeypatch, extra, failing):
    """A dropped share while a page is decoded, or the model read, is no fault of the page: never `needs_human`."""
    site = Site(tmp_path, monkeypatch)
    error = OSError(errno.EIO, "share gone") if failing == "decode" else FileNotFoundError("inpaint model missing")

    def fails(*_args):
        raise error

    pages = [("001.png", _img_bytes(_noise_page(5))), ("002.png", _img_bytes(_noise_page(6)))]
    with closing(db.connect(site.cfg)) as conn:
        ctx, ch, _ = _infill_rework(site, conn, pages, [audits.infill(1, 1, INFILL_BOX), *extra])
        if failing == "decode":
            monkeypatch.setattr(images, "open_image", fails)
        else:
            monkeypatch.setattr(inpaint, "for_config", lambda _cfg: fails)
        with pytest.raises(type(error)) as raised:
            rework.convert_run(ctx, ch)
    assert raised.value is error


@budget(load="pool", seconds=30)
@pytest.mark.parametrize("extra", [[], [_RESTITCH]], ids=["in place", "restitched"])
def test_a_rework_whose_encode_fails_writes_no_picture(tmp_path: Path, monkeypatch, extra):
    """Fails the encode after the infill is painted."""
    site = Site(tmp_path, monkeypatch)
    pages = [("001.png", _img_bytes(_noise_page(5))), ("002.png", _img_bytes(_noise_page(6)))]

    def boom(*_a, **_kw):
        msg = "forced encode failure"
        raise errors.CommandError(msg)

    monkeypatch.setattr(rework.rebuild_encode, "encode_rebuilt", boom)
    with closing(db.connect(site.cfg)) as conn:
        ctx, ch, _ = _infill_rework(site, conn, pages, [audits.infill(1, 0, INFILL_BOX), *extra])
        out = rework.convert_run(ctx, ch)
    assert isinstance(out, workflow.NeedsHuman)
    assert out.reason == "forced encode failure"
    assert audits.written(site.cfg) == []


@budget(load="pool", seconds=30)
@pytest.mark.parametrize("extra", [[], [_RESTITCH]], ids=["in place", "restitched"])
def test_a_rework_whose_page_worker_dies_fails_1_attempt_and_then_converts(tmp_path: Path, monkeypatch, extra):
    site = Site(tmp_path, monkeypatch)
    monkeypatch.setattr(image, "pool", fake_convert.spawned_pool)
    pages = [("001.png", _img_bytes(_noise_page(5))), ("002.png", _img_bytes(_noise_page(6)))]
    with closing(db.connect(site.cfg)) as conn:
        ctx, ch, _ = _infill_rework(site, conn, pages, [audits.infill(1, 0, INFILL_BOX), *extra])
        with monkeypatch.context() as m:
            m.setattr(image, "lossless_page", fake_convert.die)
            assert isinstance(workflow.work(ctx, ch, rework.convert_run), workflow.Failed)
        row = db.one_row(conn, "SELECT * FROM chapter WHERE id = %s", (ch["id"],))
        assert (row["status"], row["attempts"]) == ("ready", 1)
        assert row["last_error"].startswith("BrokenProcessPool")
        assert isinstance(workflow.work(ctx, _claim_ch(conn, ch["id"], "convert"), rework.convert_run), workflow.Done)


@budget(load="pool", seconds=30)
@pytest.mark.parametrize("extra", [[], [_RESTITCH]], ids=["in place", "restitched"])
def test_a_rework_whose_claim_is_lost_while_it_paints_writes_no_picture(tmp_path: Path, monkeypatch, extra):
    """Another run takes the chapter during the inpainting."""
    site = Site(tmp_path, monkeypatch)
    pages = [("001.png", _img_bytes(_noise_page(5))), ("002.png", _img_bytes(_noise_page(6)))]
    with closing(db.connect(site.cfg)) as conn:
        ctx, ch, _ = _infill_rework(site, conn, pages, [audits.infill(1, 0, INFILL_BOX), *extra])

        def taken():
            with db.transaction(conn):
                conn.execute("UPDATE chapter SET claim_count = claim_count + 1 WHERE id = %s", (ch["id"],))

        audits.paint_with(monkeypatch, 90, during=taken)
        with pytest.raises(workflow.ClaimLost):
            rework.convert_run(ctx, ch)
    assert audits.written(site.cfg) == []


@budget(load="pool", seconds=30)
def test_a_row_answered_while_a_rework_paints_gets_no_pictures(tmp_path: Path, monkeypatch):
    """Answers the only row during the inpainting."""
    site = Site(tmp_path, monkeypatch)
    pages = [("001.png", _img_bytes(_noise_page(5)))]
    with closing(db.connect(site.cfg)) as conn:
        ctx, ch, dossier_id = _infill_rework(site, conn, pages, [audits.infill(1, 0, INFILL_BOX)])
        audits.paint_with(monkeypatch, 90, during=lambda: audits.answer(conn, dossier_id, 0))
        assert isinstance(rework.convert_run(ctx, ch), workflow.Done)
    assert audits.written(site.cfg) == []
