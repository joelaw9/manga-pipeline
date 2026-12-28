"""Tests for `manga_pipeline/rework.py`, `rewrite.py` rework support, `layout_changed`, and an empty rework."""

import dataclasses
import io
import json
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
    export,
    handled,
    images,
    restore,
    rework,
    rewrite,
    workflow,
)
from manga_pipeline.junk import dossier_store, reach, runner
from manga_pipeline.junk import offer as offer_mod
from manga_pipeline.stages import junk

from tests.builders import add_series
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
    with pytest.raises(ValueError, match="not a rework result"):
        rework.read_result(json.dumps(result | change))
