"""The convert stage (stages/convert.py; SPEC "Conversion", "Calibration").

Its staged file and record, the program errors that need a human, scratch life, the post-check, and the calibration
of a series arriving a few chapters at a time. Tools and scorer are the fakes; each test inserts its own dossier
row.
"""

import errno
import hashlib
import io
import json
import os
import pathlib
import time
import zipfile
from concurrent.futures import BrokenExecutor
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from manga_pipeline import (
    archive,
    calibration_spread,
    config,
    db,
    errors,
    images,
    page_store,
    process,
    status,
    strip,
    workflow,
)
from manga_pipeline.convert import calibrate, check, covers, image, plan, record_reader, site_marks, vship
from manga_pipeline.convert import pages as convert_pages
from manga_pipeline.stages import convert

from tests import base_cfg
from tests import infill_audits as audits
from tests import pages as fx
from tests import site_marks_pages as sp
from tests.builders import (
    WinFileNotFoundError,
    add_chapter,
    add_series,
    adopted,
    chapter,
    claimed,
    db_row,
    download,
    present,
)
from tests.convert_pages import NO_EDIT, colour, encoded, gray, jpeg, png, webp
from tests.fakes import convert as fake
from tests.timing import budget


@pytest.fixture
def site(tmp_path):
    cfg = adopted(tmp_path)
    with closing(db.connect(cfg)) as conn:
        yield Site(cfg, conn)


class Site:
    """An adopted site's connection and process Context, with builders of series and convert-stage chapters."""

    def __init__(self, cfg: config.Config, conn: db.Connection):
        """Store the site's config and connection and build its process Context."""
        self.cfg, self.conn = cfg, conn
        self.ctx = workflow.context(cfg, conn, "process")
        self.n = 0

    def series(self, name="S", layout="pages", aspect=None):
        """Add series `name` with its computed series_conversion row (layout, page aspect); return its id."""
        series_id = add_series(self.conn, name)
        with db.transaction(self.conn):
            self.conn.execute(
                "INSERT INTO series_conversion (series_id, layout, page_aspect, origin) VALUES (%s,"
                " %s, %s, 'computed')",
                (series_id, layout, None if aspect is None else json.dumps(aspect)),
            )
        return series_id

    def chapter(self, series_id, members, edit=NO_EDIT):
        """Add a convert-stage chapter of the series whose download holds `members`; return its id.

        Its dossier row holds `edit`; edit=None adds none.
        """
        self.n += 1
        path = download(self.cfg, "S", f"Ch {self.n}")
        archive.write(path, members)
        chapter_id = add_chapter(
            self.conn,
            series_id,
            f'["", null, "", "{self.n}", ""]',
            stage="convert",
            download_path=config.to_stored(self.cfg, path),
        )
        if edit is not None:
            doc = edit if isinstance(edit, str) else json.dumps({"edit": edit})
            with db.transaction(self.conn):
                self.conn.execute(
                    """INSERT INTO dossier (series_key, chapter_id, content_digest, decided_at, rounds, units,
                        proposals, natures, resolutions, segment_version, ocr_version, document)
                    VALUES ('s', %s, 'd', '2026-01-01T00:00:00Z', 1, 0, 0, '{}', '{}', 1, 'v', %s)""",
                    (chapter_id, doc),
                )
        return chapter_id

    def run(self, chapter_id):
        """Run the convert stage on the chapter, claimed as workflow.claim claims it."""
        return convert.run(self.ctx, claimed(self.conn, self.ctx, chapter_id))

    def record(self, outcome):
        """Record a stage outcome in its own transaction."""
        with db.transaction(self.conn):
            outcome.record(self.conn)

    def scratch(self, chapter_id):
        """Return the scratch folder of the chapter's last claim."""
        return config.abs_path(self.cfg["paths"]["scratch"]) / workflow.claim_name(chapter(self.conn, chapter_id))


def pages(n, seed=0, page=colour):
    return [(f"{i:03d}.jpg", jpeg(page(seed=seed * 100 + i))) for i in range(1, n + 1)]


# ---------------------------------------------------------------- the staged file and the record


@budget(load="pool")
def test_a_converted_chapter_is_staged_and_recorded_and_its_scratch_is_gone(site):
    chapter_id = site.chapter(site.series(), pages(2))
    library = config.abs_path(site.cfg["paths"]["library"])
    (library / "S").mkdir()
    (library / "S" / ".optimizer.json").write_text("{}", encoding="utf-8")
    before = sorted(p.relative_to(library) for p in library.rglob("*"))
    outcome = site.run(chapter_id)
    assert isinstance(outcome, workflow.Done)
    site.record(outcome)
    row = chapter(site.conn, chapter_id)
    name = f"{db.database_id(site.conn)[:8]}-{workflow.claim_name(chapter(site.conn, chapter_id))}.cbz"
    staged = config.abs_path(site.cfg["paths"]["staging"]) / name
    assert name.endswith(f"-{chapter_id}-1.cbz"), "the staged name carries the chapter id and its claim count"
    assert row["staged_path"] == config.to_stored(site.cfg, staged)
    assert row["staged_size"] == staged.stat().st_size
    with zipfile.ZipFile(staged) as z:
        assert [i.filename for i in z.infolist()] == ["001.avif", "002.avif"]
        assert all(i.compress_type == zipfile.ZIP_STORED for i in z.infolist()), "store mode"
    result = json.loads(row["convert_result"])
    assert (result["route"], result["outcome"], result["pages_in"], result["pages_out"]) == ("avif", "avif", 2, 2)
    assert result["quality"] == {"gray": 80, "colour": 80}, "an open group encodes at q80"
    out = json.loads(row["output_pages"])
    assert [(p["index"], p["name"], p["width"], p["height"]) for p in out] == [
        (0, "001.avif", 96, 128),
        (1, "002.avif", 96, 128),
    ]
    assert not site.scratch(chapter_id).exists(), "the scratch folder is removed"
    assert sorted(p.relative_to(library) for p in library.rglob("*")) == before, "nothing is written in the library"


# ---------------------------------------------------------------- program errors and failures


@budget(load="pool")
def test_a_chapter_with_no_edit_row_needs_a_human(site):
    chapter_id = site.chapter(site.series(), pages(1), edit=None)
    outcome = site.run(chapter_id)
    assert isinstance(outcome, workflow.NeedsHuman)
    assert "no dossier for chapter" in outcome.reason


@budget(load="pool")
def test_a_malformed_edit_needs_a_human_naming_the_key(site):
    chapter_id = site.chapter(site.series(), pages(1), edit='{"edit": {"version": 99, "ops": []}}')
    outcome = site.run(chapter_id)
    assert isinstance(outcome, workflow.NeedsHuman)
    assert "version" in outcome.reason


@budget(load="pool")
def test_a_series_without_a_layout_fails(site):
    chapter_id = site.chapter(add_series(site.conn, "No layout"), pages(1))
    with pytest.raises(RuntimeError, match="has no layout"):
        site.run(chapter_id)


@budget(load="pool")
def test_an_exif_rotated_page_needs_a_human_and_leaves_no_scratch(site):
    exif = Image.Exif()
    exif[0x0112] = 6

    buf = io.BytesIO()
    colour().save(buf, "JPEG", exif=exif.tobytes())
    chapter_id = site.chapter(site.series(), [("001.jpg", buf.getvalue())])
    outcome = site.run(chapter_id)
    assert isinstance(outcome, workflow.NeedsHuman)
    assert "EXIF orientation 6" in outcome.reason
    assert not site.scratch(chapter_id).exists()


@budget(load="pool")
def test_a_stale_stored_measurement_fails_the_chapter(site):
    chapter_id = site.chapter(site.series(), pages(1))

    stale = images.measure_pages(config.to_local(site.cfg, chapter(site.conn, chapter_id)["download_path"]))
    stale[0]["sha1"] = "0" * 40
    with db.transaction(site.conn):
        page_store.save(site.conn, chapter_id, stale)
    with pytest.raises(ValueError, match="known sha1"):
        site.run(chapter_id)


@budget(load="pool")
def test_a_failed_post_check_deletes_the_staged_file_and_fails(site, monkeypatch):
    monkeypatch.setattr(check, "check", lambda *_a, **_kw: ["page-count: 1 != expected 2"])
    chapter_id = site.chapter(site.series(), pages(1))
    with pytest.raises(RuntimeError, match="post-check failed: page-count"):
        site.run(chapter_id)
    assert list(config.abs_path(site.cfg["paths"]["staging"]).glob("*.cbz")) == []
    assert not site.scratch(chapter_id).exists()


@budget(load="pool")
def test_a_share_error_while_staging_reaches_the_workflow_as_an_oserror(site, monkeypatch):
    def eio(*_a):
        raise OSError(errno.EIO, "Input/output error")

    chapter_id = site.chapter(site.series(), pages(1))
    monkeypatch.setattr(archive, "stream_copy", eio)
    with pytest.raises(OSError, match="Input/output error") as e:
        site.run(chapter_id)
    assert e.value.errno == errno.EIO, "workflow.share_errors turns it into Unreachable('share')"
    assert not site.scratch(chapter_id).exists()


# ---------------------------------------------------------------- the post-check


def staged(tmp_path, members):
    path = tmp_path / "s.cbz"
    archive.write(path, members)
    return path


@budget(load="pool")
def test_the_post_check_names_what_is_wrong(tmp_path):
    a, b = jpeg(colour()), jpeg(gray().convert("RGB"))
    rec: check.Staged = {
        "outcome": "untouched",
        "gate": None,
        "edits": "drops",
        "cover": None,
        "lossless": {},
        "scores": {},
        "output": [{"name": "001.jpg", "sha1": archive.sha1(a)}, {"name": "002.jpg", "sha1": archive.sha1(b)}],
    }
    kept: list[check.SourceBytes] = [{"bytes": len(a)}, {"bytes": len(b)}]
    assert check.check(staged(tmp_path, [("001.jpg", a), ("002.jpg", b)]), rec, kept) == []
    assert any("page-count" in f for f in check.check(staged(tmp_path, [("001.jpg", a)]), rec, kept))
    swapped = check.check(staged(tmp_path, [("001.jpg", b), ("002.jpg", a)]), rec, kept)
    assert "page-content-mismatch" in swapped
    extra = check.check(staged(tmp_path, [("001.jpg", a), ("002.jpg", b), ("notes.txt", b"x")]), rec, kept)
    assert any(f.startswith("unexpected-files") for f in extra)
    wrong_ext = check.check(staged(tmp_path, [("001.png", a), ("002.jpg", b)]), rec, kept)
    assert any("extension-mismatch: 001.png" in f for f in wrong_ext)
    broken = check.check(staged(tmp_path, [("001.jpg", a[:40]), ("002.jpg", b)]), rec, kept)
    assert any("undecodable-page: 001.jpg" in f for f in broken)
    x = fx.jxl(colour())
    rec_x: check.Staged = {**rec, "output": [{"name": "001.jxl", "sha1": archive.sha1(x)}]}
    jxl_page = check.check(staged(tmp_path, [("001.jxl", x)]), rec_x, [{"bytes": len(x)}])
    assert jxl_page == ["unreadable-format: 001.jxl is JXL"], "Kavita shows no JPEG XL page: none goes out"


@budget(load="pool")
def test_the_post_check_holds_avif_scores_lossless_pixels_and_size(tmp_path):
    a = jpeg(colour())
    avif: check.Staged = {
        "outcome": "avif",
        "gate": "floor+size",
        "edits": "drops",
        "lossless": {},
        "scores": {},
        "cover": None,
        "output": [{"name": "001.jpg", "sha1": archive.sha1(a)}],
    }
    fails = check.check(staged(tmp_path, [("001.jpg", a)]), avif, [{"bytes": 1}])
    assert "score-missing: 001.jpg" in fails
    assert "mixed-formats: JPEG" in fails
    assert any(f.startswith("output-larger-than-input") for f in fails), "page bytes above the source pages'"
    (tmp_path / "001.jpg").write_bytes(jpeg(gray().convert("RGB")))
    lossless: check.Staged = {
        "outcome": "lossless",
        "gate": None,
        "edits": "drops",
        "lossless": {"001.jpg": {"source": str(tmp_path / "001.jpg"), "mode": "exact"}},
        "scores": {},
        "cover": None,
        "output": [{"name": "001.jpg", "sha1": archive.sha1(a)}],
    }
    fails = check.check(staged(tmp_path, [("001.jpg", a)]), lossless, [{"bytes": 10**6}])
    assert fails == ["lossless-mismatch (exact): 001.jpg"]


@budget(load="pool")
def test_the_post_check_compares_a_rendered_lossless_page_with_its_render_and_skips_the_size_rule(tmp_path):
    render = tmp_path / "render"
    render.mkdir()
    (render / "001.png").write_bytes(png(colour()))
    altered = colour()
    altered.putpixel((0, 0), (0, 0, 0))
    data = png(altered)
    rec: check.Staged = {
        "outcome": "lossless",
        "gate": None,
        "edits": "all",
        "lossless": {"001.png": {"source": str(render / "001.png"), "mode": "exact"}},
        "scores": {},
        "cover": None,
        "output": [{"name": "001.png", "sha1": archive.sha1(data)}],
    }
    fails = check.check(staged(tmp_path, [("001.png", data)]), rec, [{"bytes": 1}])
    assert fails == ["lossless-mismatch (exact): 001.png"], "checked against the render; no size rule on rendered pages"


@budget(load="pool")
def test_the_post_check_refuses_a_deflated_archive(tmp_path):
    a = jpeg(colour())
    path = tmp_path / "d.cbz"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("001.jpg", a)
    rec: check.Staged = {
        "outcome": "untouched",
        "gate": None,
        "edits": "drops",
        "lossless": {},
        "scores": {},
        "cover": None,
        "output": [{"name": "001.jpg", "sha1": archive.sha1(a)}],
    }
    assert check.check(path, rec, [{"bytes": len(a)}]) == ["not-store-mode"]


# ---------------------------------------------------------------- calibration


def q_scores(by_q):
    """Fake scores from the encode quality in the decode's name: by_q(q)."""

    def f(_ref, dec):
        return by_q(fake.quality_of(dec))

    return f


def calibration(site, series_id):
    return calibrate.rows(site.conn, series_id)


@budget(load="pool", seconds=15)
def test_a_new_series_arriving_3_chapters_at_a_time_is_calibrated_by_the_third(site):
    fake.SCORE[0] = q_scores(lambda q: 95 - (80 - q) * 0.5)  # q75 92.5 ... q60 85, q55 82.5 (mean < 85)
    series_id = site.series()
    results = []
    for n in range(3):
        chapter_id = site.chapter(series_id, pages(7, seed=n))
        site.record(site.run(chapter_id))
        results.append(json.loads(chapter(site.conn, chapter_id)["convert_result"])["quality"]["colour"])
    rows = calibration(site, series_id)
    assert results == [80, 80, 60], "open groups encode at q80; the chapter that fixes the group uses the fixed q"
    assert (rows["colour"]["fixed"], rows["colour"]["q"], len(rows["colour"]["samples"])) == (1, 60, 21)
    assert rows["colour"]["why"].startswith("q55 fails: mean 82.5 < 85")
    assert "gray" not in rows, "a group no page encodes gathers nothing"


@budget(load="pool", seconds=10)
def test_a_series_of_2_full_chapters_fixes_the_group_at_the_second(site):
    fake.SCORE[0] = q_scores(lambda q: 95 - (80 - q) * 0.5)
    series_id = site.series()
    results = []
    for n in range(2):
        chapter_id = site.chapter(series_id, pages(calibrate.PER_CHAPTER, seed=n))
        site.record(site.run(chapter_id))
        results.append(json.loads(chapter(site.conn, chapter_id)["convert_result"])["quality"]["colour"])
    row = calibration(site, series_id)["colour"]
    assert results == [80, 60], "D3 (f): 14 + 14 samples reach 20, so the second chapter fixes the group and uses it"
    assert (row["fixed"], row["q"], len(row["samples"])) == (1, 60, 2 * calibrate.PER_CHAPTER)


@budget(load="pool")
def test_a_retried_chapter_adds_no_samples_twice(site):
    series_id = site.series()
    chapter_id = site.chapter(series_id, pages(3))
    site.run(chapter_id)
    site.run(chapter_id)
    assert len(calibration(site, series_id)["colour"]["samples"]) == 3


@budget(load="pool", seconds=15)
def test_20_samples_with_fewer_than_20_counted_fix_the_group_at_q80(site):
    low = {"001", "002", "003"}
    fake.SCORE[0] = lambda _ref, dec: 70.0 if dec.stem in low else 95 - (80 - fake.quality_of(dec)) * 0.5
    series_id = site.series()
    for n in range(3):
        site.record(site.run(site.chapter(series_id, pages(7, seed=n))))
    row = calibration(site, series_id)["colour"]
    assert len(row["samples"]) == 21
    assert (row["fixed"], row["q"]) == (1, 80), "the bulk converter's rule: 20 samples fix it; 18 counted fail q75"
    assert row["why"] == "q75 fails: 12 counted < 20 (21 samples)", "3 low pages in each of 3 chapters"


def calibrated_record(calibration: record_reader.RecordCalibration) -> record_reader.Record:
    """Return a bulk record holding this series.calibration, its other keys minimal."""
    return {
        "schema": record_reader.SCHEMA,
        "stages": list(record_reader.STAGES),
        "kavita": {},
        "folders": [],
        "runs": [],
        "errors": [],
        "flags": [],
        "series": {
            "layout": {"layout": "pages"},
            "naming": {"series_name": "S", "restart": False},
            "calibration": calibration,
            "covers": {"volumes": {}},
            "decisions": {},
        },
        "sources": [],
        "chapters": [],
    }


@budget(load="pure")
def test_a_record_fixes_only_the_groups_it_probed():
    record = calibrated_record(
        {
            "groups": {
                "gray": {"q": 80, "why": "too few sample pages (0)", "probes": []},
                "colour": {"q": 70, "why": "q65 fails", "probes": [{"q": 75}, {"q": 70}, {"q": 65}]},
            }
        }
    )
    assert calibrate.from_record(record) == {"colour": (70, "record: q65 fails")}
    assert calibrate.from_record(calibrated_record({})) == {}, "a record without calibration fixes nothing"


@budget(load="pure")
def test_choose_follows_the_bulk_converters_rule():
    def sample(chapter, by_q) -> calibrate.Sample:
        scores = {str(q): [by_q(q), 1] for q in (80, *calibrate.LADDER)}
        return {"sha1": "", "rendered": False, "bytes_in": 1, "scores": scores, "chapter_id": chapter}

    passing = [sample(c % 3, lambda _q: 90.0) for c in range(20)]
    assert calibrate.choose(passing) == (50, "ladder floor q50 passes (20 samples)")
    assert calibrate.choose(passing[:19]) is None, "fewer than 20 samples leave the group open"
    one_chapter = [sample(0, lambda _q: 90.0) for _ in range(20)]
    assert calibrate.choose(one_chapter) == (50, "ladder floor q50 passes (20 samples)"), "no chapter minimum"
    one_under = [*passing[:-1], sample(2, lambda _q: 79.0)]
    assert calibrate.choose(one_under) == (80, "q75 fails: 19 counted < 20 (20 samples)"), (
        "20 samples fix the group; with fewer than 20 counted it stays at q80"
    )
    one_low = [*passing[:-1], sample(0, lambda q: 90.0 if q >= 70 else 79.0)]
    assert present(calibrate.choose(one_low))[0] == 70, "a sample under the floor at q65 fails that probe"


# ---------------------------------------------------------------- strip and page repairs through the stage


_U = {"kind": "unit", "unit": 1, "decision": 1, "rule": None}
_STITCH = {"version": 1, "ops": [{"op": "divide", "pages": None, "cause": {"kind": "cleanup", "reason": "stitched"}}]}


@budget(load="pool")
def test_a_strip_chapter_is_restitched_with_its_removed_rows_cut_out(site):
    tall = [(f"{i:03d}.jpg", jpeg(colour((200, 1400), seed=i))) for i in range(1, 4)]
    members = [("000_cover.jpg", jpeg(colour((200, 300), seed=9))), *tall]
    edit = {"version": 1, "ops": [{"op": "remove_rows", "page": 3, "rows": [1100, 1400], "cause": _U}]}
    chapter_id = site.chapter(site.series(layout="strip"), members, edit=edit)
    site.record(site.run(chapter_id))
    result = json.loads(chapter(site.conn, chapter_id)["convert_result"])
    out = json.loads(chapter(site.conn, chapter_id)["output_pages"])
    assert result["route"] == "rendered-avif"
    assert result["reshape"]["kind"] == "restitch"
    assert out[0]["name"] == "000_cover.avif", "the cover page stays a page of its own"
    assert out[0]["height"] == 300, "the cover page stays a page of its own"
    assert sum(p["height"] for p in out[1:]) == 3900, "the strip without its removed 300 rows"


@budget(load="pool")
def test_a_split_chapter_is_split_at_its_series_page_aspect(site):
    split_id = site.chapter(site.series("T", aspect=[1.4]), [("001.jpg", jpeg(colour((100, 280))))], edit=_STITCH)
    site.record(site.run(split_id))
    assert json.loads(chapter(site.conn, split_id)["convert_result"])["pages_out"] == 2


@budget(load="pool")
def test_a_re_sliced_chapter_is_cut_into_its_recorded_pages_whatever_the_aspect_at_convert(site):
    edit = {"version": 1, "ops": [{"op": "divide", "pages": 4, "cause": {"kind": "cleanup", "reason": "resliced"}}]}
    members = [(f"00{k}.jpg", jpeg(colour((100, 186), seed=k))) for k in (1, 2, 3)]  # 3 x 186 = 4 pages of 139.5
    chapter_id = site.chapter(site.series("R", aspect=[1.0]), members, edit=edit)  # the aspect changed since junk
    (line,) = converted(site, chapter_id)
    result = json.loads(chapter(site.conn, chapter_id)["convert_result"])
    assert result["pages_out"] == 4, "the recorded count, not the aspect's"
    assert "split: re-sliced into 4 pages" in line, "the chapter is noted"


@budget(load="pool")
def test_a_jxl_page_chapter_is_published_as_avif(site):
    members = [(f"00{i}.jxl", fx.jxl_of_jpeg(jpeg(colour(seed=i)))) for i in (1, 2)]
    result, out = staged_result(site, site.chapter(site.series(), members))
    assert (result["outcome"], result["reshape"]["kind"]) == ("avif", "decode")
    assert [p["name"] for p in out] == ["001.avif", "002.avif"], "every page AVIF, in order"


@budget(load="pool")
def test_a_jxl_page_chapter_whose_avif_fails_is_published_as_png(site):
    fake.SCORE[0] = lambda _ref, _dec: 50.0
    members = [("001.jxl", fx.jxl(colour(seed=1))), ("002.webp", webp(colour(seed=2)))]
    result, out = staged_result(site, site.chapter(site.series(), members))
    assert result["outcome"] == "lossless"
    assert [p["name"] for p in out] == ["001.png", "002.png"], "decoded, never the JPEG XL page Kavita cannot show"


@budget(load="pool")
def test_a_strip_chapter_of_jxl_pages_is_published_restitched(site):
    tall = [(f"00{i}.jxl", fx.jxl(colour((200, 1400), seed=i))) for i in (1, 2, 3)]
    result, out = staged_result(site, site.chapter(site.series(layout="strip"), tall))
    assert (result["outcome"], result["reshape"]["kind"]) == ("avif", "restitch")
    assert sum(p["height"] for p in out) == 4200, "the whole strip, cut into pages"


@budget(load="pool")
def test_a_strip_chapter_whose_avif_fails_is_published_restitched_and_lossless(site):
    fake.SCORE[0] = lambda _ref, _dec: 50.0
    tall = [(f"{i:03d}.jpg", jpeg(colour((200, 1400), seed=i))) for i in range(1, 4)]
    members = [("000_cover.jpg", jpeg(colour((200, 300), seed=9))), *tall]
    edit = {"version": 1, "ops": [{"op": "remove_rows", "page": 3, "rows": [1100, 1400], "cause": _U}]}
    chapter_id = site.chapter(site.series(layout="strip"), members, edit=edit)
    result, out = staged_result(site, chapter_id)
    assert result["outcome"] == "lossless", "A4: never the original slices with their junk"
    assert result["reshape"]["kind"] == "restitch"
    assert result["avif_rejected"], "why the AVIF was rejected"
    assert out[0]["name"] == "000_cover.png"
    assert sum(p["height"] for p in out[1:]) == 3900, "the strip without its removed 300 rows"


def unit(sha1) -> calibrate.Unit:
    """Return a calibration unit of this sha1; its other fields are placeholders."""
    return {
        "path": Path(f"{sha1}.png"),
        "sha1": sha1,
        "class": images.COLOUR,
        "yuv": "444",
        "fmt": images.PNG,
        "jpeg_feed": False,
        "rendered": False,
    }


@budget(load="pool")
def test_2_pages_whose_names_share_a_stem_need_a_human_through_the_stage(site):
    chapter_id = site.chapter(site.series(), [("cover.jpg", jpeg(colour())), ("cover.png", jpeg(gray()))])
    outcome = site.run(chapter_id)
    assert isinstance(outcome, workflow.NeedsHuman)
    assert "share a name stem" in outcome.reason
    assert not site.scratch(chapter_id).exists()


@budget(load="fs")
def test_the_post_check_names_a_low_score_folders_and_an_ambiguous_order(tmp_path):
    buf = io.BytesIO()
    colour().save(buf, "AVIF", quality=80, speed=10)
    avif = buf.getvalue()
    rec: check.Staged = {
        "outcome": "avif",
        "gate": "floor",
        "edits": "drops",
        "cover": None,
        "lossless": {},
        "scores": {"001.avif": 79.5},
        "output": [{"name": "001.avif", "sha1": archive.sha1(avif)}],
    }
    assert check.check(staged(tmp_path, [("001.avif", avif)]), rec, []) == ["score-below-min: 001.avif 79.50"]
    nested = check.check(staged(tmp_path, [("a/001.avif", avif)]), {**rec, "scores": {"a/001.avif": 90.0}}, [])
    assert "nested-entries" in nested
    a, b, c = (jpeg(colour(seed=s)) for s in (1, 2, 3))
    names = [("1.jpg", a), ("2.jpg", b), ("10.jpg", c)]
    rec = {
        "outcome": "untouched",
        "gate": None,
        "edits": "drops",
        "cover": None,
        "lossless": {},
        "scores": {},
        "output": [{"name": n, "sha1": archive.sha1(d)} for n, d in names],
    }
    fails = check.check(staged(tmp_path, names), rec, [])
    assert fails == ["page-order-ambiguous: natural and lexical order differ"]


@budget(load="pure")
def test_a_repeated_page_is_sampled_once():
    units = [unit(sha1) for sha1 in "abac"]
    assert [u["sha1"] for u in calibrate.pick(units, set())] == ["a", "b", "c"]


@budget(load="pool")
def test_lossless_and_untouched_chapters_through_the_stage(site):
    fake.SCORE[0] = lambda _ref, _dec: 50.0
    series_id = site.series()
    lossless = site.chapter(series_id, pages(2))
    untouched = site.chapter(series_id, [("001.webp", webp(colour()))])
    for chapter_id, want in ((lossless, ("avif", "lossless")), (untouched, ("untouched", "untouched"))):
        site.record(site.run(chapter_id))
        result = json.loads(chapter(site.conn, chapter_id)["convert_result"])
        assert (result["route"], result["outcome"]) == want
        assert result["mean_score"] is None


@budget(load="fs")
def test_a_luma_check_on_a_colour_page_is_done_exactly(tmp_path):
    a = jpeg(colour())
    (tmp_path / "001.jpg").write_bytes(a)
    rec: check.Staged = {
        "outcome": "lossless",
        "gate": None,
        "edits": "drops",
        "lossless": {"001.jpg": {"source": str(tmp_path / "001.jpg"), "mode": "luma"}},
        "scores": {},
        "cover": None,
        "output": [{"name": "001.jpg", "sha1": archive.sha1(a)}],
    }
    fails = check.check(staged(tmp_path, [("001.jpg", a)]), rec, [{"bytes": len(a)}])
    assert fails == ["luma-check-on-colour-page: 001.jpg"], "a colour page may not be compared in luma only"


# ---------------------------------------------------------------- edge outcomes and sampling rules


@budget(load="pool")
def test_an_edit_dropping_every_page_needs_a_human(site):
    edit = {
        "version": 1,
        "ops": [{"op": "remove_page", "page": 0, "cause": _U}, {"op": "remove_page", "page": 1, "cause": _U}],
    }
    chapter_id = site.chapter(site.series(), pages(2), edit=edit)
    outcome = site.run(chapter_id)
    assert isinstance(outcome, workflow.NeedsHuman)
    assert "drops every page" in outcome.reason


@budget(load="pool")
def test_a_strip_edit_removing_every_row_needs_a_human(site):
    members = [(f"{i:03d}.jpg", jpeg(colour((200, 1400), seed=i))) for i in range(1, 4)]
    edit = {
        "version": 1,
        "ops": [{"op": "remove_page", "page": i, "cause": _U} for i in range(3)],
    }
    chapter_id = site.chapter(site.series(layout="strip"), members, edit=edit)
    outcome = site.run(chapter_id)
    assert isinstance(outcome, workflow.NeedsHuman), (
        "removed rows covering the whole strip leave no page: needs_human at once, no attempt spent"
    )
    assert outcome.reason == "the chapter edit drops every page", (
        "removed rows covering the whole strip leave no page: needs_human at once, no attempt spent"
    )
    assert not site.scratch(chapter_id).exists()


@budget(load="pool")
def test_a_post_check_that_raises_still_removes_the_staged_file(site, monkeypatch):
    def broken(*_a, **_kw):
        msg = "source page unreadable"
        raise OSError(msg)

    monkeypatch.setattr(check, "check", broken)
    chapter_id = site.chapter(site.series(), pages(1))
    with pytest.raises(OSError, match="unreadable"):
        site.run(chapter_id)
    assert list(config.abs_path(site.cfg["paths"]["staging"]).glob("*.cbz")) == []


@budget(load="pool")
def test_cover_pages_are_never_samples(site):
    series_id = site.series()
    site.run(site.chapter(series_id, [("000_cover.jpg", jpeg(colour(seed=50))), *pages(2)]))
    assert len(calibration(site, series_id)["colour"]["samples"]) == 2, "the cover page is left out"


@budget(load="pool")
def test_a_chapter_whose_first_outcome_is_not_avif_adds_no_samples(site):
    series_id = site.series()
    site.run(site.chapter(series_id, [("001.webp", webp(colour()))]))
    assert calibration(site, series_id) == {}


@budget(load="pool")
def test_a_fixed_group_is_not_probed(site):
    series_id = site.series()
    with db.transaction(site.conn):
        site.conn.execute(
            "INSERT INTO series_calibration (series_id, grp, q, fixed, origin, why) "
            "VALUES (%s, 'colour', 70, 1, 'record', 'r')",
            (series_id,),
        )
    chapter_id = site.chapter(series_id, pages(2))
    site.record(site.run(chapter_id))
    qs = {a[a.index("-q") + 1] for name, a in fake.CALLS if name == "avifenc"}
    assert qs == {"70"}, "only the chapter's own encodes, at the fixed q: no probe"


@budget(load="pool")
def test_a_chapter_feeds_both_groups_and_a_rendered_chapter_samples_its_rendered_pages(site):
    series_id = site.series()
    site.run(site.chapter(series_id, [*pages(2), ("003.jpg", jpeg(gray().convert("RGB")))]))
    rows = calibration(site, series_id)
    assert (len(rows["colour"]["samples"]), len(rows["gray"]["samples"])) == (2, 1)
    strip_series = site.series("Strip", layout="strip")
    site.run(
        site.chapter(strip_series, [(f"{i:03d}.jpg", jpeg(colour((200, 1400), seed=60 + i))) for i in range(1, 4)])
    )
    samples = calibration(site, strip_series)["colour"]["samples"]
    assert samples, "a rendered chapter samples its rendered pages"
    assert all(s["rendered"] for s in samples), "a rendered chapter samples its rendered pages"


@budget(load="pool")
def test_1_scorer_serves_every_chapter_of_the_process(site):
    convert.loaded_scorer.cache_clear()
    fake.FakeScorer.made.clear()
    series_id = site.series()
    for n in range(2):
        site.run(site.chapter(series_id, pages(1, seed=n)))
    assert len(fake.FakeScorer.made) == 1, "the library and its GPU context are loaded once, not per chapter"


@budget(load="pool")
def test_a_process_start_removes_chapter_scratch_folders_and_nothing_else(site: Site):
    root = config.abs_path(site.cfg["paths"]["scratch"])
    for name in ("7-1", "7-2", "junk-review", "notes"):
        (root / name).mkdir(parents=True)
    process.clean_scratch(site.cfg)
    assert sorted(p.name for p in root.iterdir()) == ["junk-review", "notes"], (
        "chapter folders (<id>-<count>) go; junk review's folder and anything else stay"
    )


@budget(load="db")
def test_a_process_start_deletes_day_old_staged_files_no_chapter_names(site):
    root = config.abs_path(site.cfg["paths"]["staging"])
    chapter_id = site.chapter(site.series(), pages(1))
    named, orphan, fresh, other = (root / n for n in ("named.cbz", "orphan.cbz", "fresh.cbz", "notes.txt"))
    for path in (named, orphan, fresh, other):
        path.write_bytes(b"x")
    old = 2 * 86400
    for path in (named, orphan, other):
        os.utime(path, (path.stat().st_atime - old, path.stat().st_mtime - old))
    with db.transaction(site.conn):
        site.conn.execute(
            "UPDATE chapter SET staged_path = %s WHERE id = %s", (config.to_stored(site.cfg, named), chapter_id)
        )
    process.clean_staging(site.ctx)
    assert sorted(p.name for p in root.iterdir() if p.name != ".pipeline-owner") == [
        "fresh.cbz",
        "named.cbz",
        "notes.txt",
    ], "only a day-old .cbz no chapter names goes; the owner file, a named file and a fresh one stay"
    assert (root / ".pipeline-owner").exists()


@budget(load="db")
def test_a_process_start_deletes_a_day_old_part_file(site):
    root = config.abs_path(site.cfg["paths"]["staging"])
    old, fresh = root / "old.cbz.part", root / "fresh.cbz.part"
    for path in (old, fresh):
        path.write_bytes(b"x")
    os.utime(old, (old.stat().st_atime - 2 * 86400, old.stat().st_mtime - 2 * 86400))
    process.clean_staging(site.ctx)
    assert not old.exists(), "a killed archive write's .part goes once a day old, as a .cbz does"
    assert fresh.exists(), "a killed archive write's .part goes once a day old, as a .cbz does"


def _vanishing_staged_file(site, monkeypatch, winerror):
    root = config.abs_path(site.cfg["paths"]["staging"])
    gone = root / "gone.cbz"
    gone.write_bytes(b"x")
    stale = root / "z_stale.cbz"
    stale.write_bytes(b"y")
    old = time.time() - 48 * 3600
    os.utime(stale, (old, old))
    real_stat = pathlib.Path.stat
    real_iterdir = pathlib.Path.iterdir
    error = WinFileNotFoundError(2, "No such file or directory")
    error.winerror = winerror

    def stat(self, **kwargs):
        if self.name == "gone.cbz":  # another machine's process start removed it after this one listed it
            raise error
        return real_stat(self, **kwargs)

    def iterdir(self):
        if self == root:
            return iter([gone, stale])  # deterministic order across NTFS and Linux ext4/tmpfs
        return real_iterdir(self)

    monkeypatch.setattr(pathlib.Path, "stat", stat)
    monkeypatch.setattr(pathlib.Path, "iterdir", iterdir)
    return stale, error


@budget(load="db")
def test_a_staged_file_that_vanishes_during_the_clean_up_is_skipped(site, monkeypatch):
    stale, _ = _vanishing_staged_file(site, monkeypatch, winerror=None)
    process.clean_staging(site.ctx)
    assert not stale.exists(), "a vanished file is skipped and later aged files are still unlinked"


@budget(load="db")
def test_a_dropped_share_during_the_clean_up_is_reraised(site, monkeypatch):
    _, error = _vanishing_staged_file(site, monkeypatch, winerror=53)
    with pytest.raises(FileNotFoundError) as exc:
        process.clean_staging(site.ctx)
    assert exc.value is error, "a dropped share is not a vanished file: share_errors reports it"
    assert errors.dropped_share(exc.value)


@budget(load="pool")
def test_output_pages_not_as_many_as_the_outcome_writes_fail(site):
    chapter_id = site.chapter(site.series(), [("001.webp", webp(colour()))])
    row = chapter(site.conn, chapter_id)
    claim = workflow.claim_name(db_row(id=chapter_id, claim_count=row["claim_count"] + 1))  # the claim site.run takes
    out_dir = config.abs_path(site.cfg["paths"]["scratch"]) / claim / convert.OUTPUT
    out_dir.mkdir(parents=True)
    (out_dir / "999.webp").write_bytes(b"stray")  # an output page the outcome did not write
    with pytest.raises(RuntimeError, match="2 output pages, the outcome writes 1"):
        site.run(chapter_id)


@budget(load="pool")
def test_a_blanked_rendered_chapter_samples_its_unblanked_render_and_records_the_blank(site, monkeypatch):
    seen = []
    real = calibrate.units

    def units(chapter_plan, x_dir, rendered):
        seen.extend(p.parent.name for p in rendered)
        return real(chapter_plan, x_dir, rendered)

    monkeypatch.setattr(calibrate, "units", units)
    edit = {
        "version": 1,
        "ops": [
            {"op": "remove_rows", "page": 0, "rows": [100, 128], "cause": _U},
            {"op": "blank", "page": 1, "box": [10, 10, 40, 30], "fill": [200, 30, 30], "cause": _U},
        ],
    }
    chapter_id = site.chapter(site.series(), pages(2), edit=edit)
    outcome = site.run(chapter_id)
    site.record(outcome)
    assert seen, "calibration samples come from the unblanked render"
    assert set(seen) == {"render"}, "calibration samples come from the unblanked render"
    result = json.loads(chapter(site.conn, chapter_id)["convert_result"])
    assert (result["outcome"], result["blanked"]) == ("avif", ["002.jpg"])


# ---------------------------------------------------------------- site marks

SEARCHED: list[str] = []


def _records_search(path):
    SEARCHED.append(path.name)
    return []


@budget(30.0, load="pool")
def test_site_marks_are_lifted_recorded_and_noted(site):
    found = [(f"{i:03d}.png", png(Image.fromarray(one.page))) for i, one in enumerate(sp.stamped(8), 1)]
    under = {
        "op": "blank",
        "page": 0,
        "box": [sp.AT[0] + 20, sp.AT[1], sp.AT[0] + 60, sp.AT[1] + 20],
        "fill": [255, 0, 0],
        "cause": _U,
    }
    chapter_id = site.chapter(site.series(), found, edit={"version": 1, "ops": [under]})
    result, out = staged_result(site, chapter_id)
    assert result["lifted"] == {f"{i:03d}.png": 1 for i in range(1, 9)}
    assert (result["marks_left"], result["blanked"], result["reshape"]["kind"]) == ({}, [], "lift")
    assert len(out) == 8
    notes = json.loads(chapter(site.conn, chapter_id)["notes"])
    assert "convert: site marks lifted: " + ", ".join(f"{i:03d}.png" for i in range(1, 9)) in notes
    assert "convert: blanks not painted over a lifted site mark: 001.png" in notes


@budget(20.0, load="pool")
def test_too_few_site_marks_are_left_and_the_chapter_is_not_rendered_for_them(site):
    found = [(f"{i:03d}.png", png(Image.fromarray(one.page))) for i, one in enumerate(sp.stamped(2), 1)]
    chapter_id = site.chapter(site.series(), found)
    result, _ = staged_result(site, chapter_id)
    assert (result["lifted"], result["marks_left"], result["reshape"]) == ({}, {"001.png": 1, "002.png": 1}, None)
    assert "convert: site marks left: 001.png, 002.png" in json.loads(chapter(site.conn, chapter_id)["notes"])


@budget(load="pool")
@pytest.mark.parametrize(("layout", "searched"), [("pages", ["002.jpg"]), ("strip", [])])
def test_only_a_page_series_kept_content_pages_are_searched_for_site_marks(site, monkeypatch, layout, searched):
    SEARCHED.clear()
    monkeypatch.setattr(site_marks, "find", _records_search)
    members = [("000_cover.jpg", jpeg(colour(seed=5))), *pages(2)]
    edit = {"version": 1, "ops": [{"op": "remove_page", "page": 1, "cause": _U}]}
    staged_result(site, site.chapter(site.series(layout=layout), members, edit=edit))
    assert searched == SEARCHED


# ---------------------------------------------------------------- volume covers


def add_cover(site, chapter_id, data, rel="vol/1.jpg", sha256=None):
    """Hand chapter_id a volume cover as intake does: the file under paths.covers and its volume_cover row."""
    path = config.abs_path(site.cfg["paths"]["covers"]) / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    with db.transaction(site.conn):
        site.conn.execute(
            "INSERT INTO volume_cover (chapter_id, path, sha256, volume) VALUES (%s, %s, %s, %s)",
            (chapter_id, rel, sha256 or hashlib.sha256(data).hexdigest(), "1"),
        )


def staged_result(site, chapter_id):
    outcome = site.run(chapter_id)
    assert isinstance(outcome, workflow.Done), outcome
    site.record(outcome)
    row = chapter(site.conn, chapter_id)
    return json.loads(row["convert_result"]), json.loads(row["output_pages"])


COVER = jpeg(colour((200, 300), seed=77))  # wider than the 96 px test pages: scaled down to them


@budget(load="pool")
def test_a_volume_cover_goes_in_first_as_avif_at_the_page_width_and_bw_ignores_it(site):
    chapter_id = site.chapter(site.series(), pages(2, page=lambda seed: gray(seed=seed).convert("RGB")))
    add_cover(site, chapter_id, COVER)
    result, out = staged_result(site, chapter_id)
    assert [p["name"] for p in out] == ["000_cover.avif", "001.avif", "002.avif"]
    assert (out[0]["width"], out[0]["height"]) == (96, 144), "scaled down to the pages' width, aspect kept"
    assert result["cover"]["format"] == "AVIF"
    assert result["cover"]["volume"] == "1"
    assert result["cover_skipped"] is None
    assert result["pages_out"] == 3, "a colour cover leaves a gray chapter gray"
    assert result["gray"] is True, "a colour cover leaves a gray chapter gray"


@budget(load="pool")
def test_a_cover_page_already_there_is_replaced(site):
    members = [("000_cover.jpg", jpeg(colour(seed=5))), *pages(2)]
    chapter_id = site.chapter(site.series(), members)
    add_cover(site, chapter_id, COVER)
    result, out = staged_result(site, chapter_id)
    assert [p["name"] for p in out] == ["000_cover.avif", "001.avif", "002.avif"]
    assert result["pages_out"] == 3
    assert (out[0]["width"], out[0]["height"]) == (96, 144), "the inserted cover, not the chapter's own"


@budget(load="pool")
def test_a_rendered_chapter_whose_avif_fails_takes_the_cover_as_png_in_place_of_its_cover_page(site):
    fake.SCORE[0] = lambda _ref, _dec: 50.0  # every AVIF fails: the cover's too
    members = [("000_cover.jpg", jpeg(colour(seed=5))), *pages(2)]
    edit = {"version": 1, "ops": [{"op": "remove_rows", "page": 1, "rows": [64, 128], "cause": _U}]}
    chapter_id = site.chapter(site.series(), members, edit=edit)
    add_cover(site, chapter_id, COVER)
    result, out = staged_result(site, chapter_id)
    assert result["outcome"] == "lossless"
    assert [p["name"] for p in out] == ["000_cover.png", "001.png", "002.png"], "the cover replaces the cover page"
    assert result["cover"]["format"] == "PNG", "the rendered pages' format"
    assert result["pages_out"] == 3
    assert result["cover_skipped"] is None


@budget(load="pool")
def test_a_lossless_chapter_takes_the_cover_as_jpeg(site):
    fake.SCORE[0] = lambda _ref, _dec: 50.0  # every AVIF fails: the cover's too
    chapter_id = site.chapter(site.series(), pages(2))
    add_cover(site, chapter_id, COVER)
    result, out = staged_result(site, chapter_id)
    assert result["outcome"] == "lossless"
    assert [p["name"] for p in out] == ["000_cover.jpg", "001.jpg", "002.jpg"]
    assert result["cover"]["format"] == "JPEG"
    assert result["cover"]["score"] is None


@budget(load="pool")
def test_pages_of_2_formats_convert_to_avif_for_the_cover_without_the_size_gate(site, monkeypatch):
    monkeypatch.setattr(image, "MAX_SIZE_RATIO", 0.0)  # the size gate would reject any AVIF
    members = [("001.jpg", jpeg(colour(seed=1))), ("002.png", png(colour(seed=2)))]
    chapter_id = site.chapter(site.series(), members)
    add_cover(site, chapter_id, COVER)
    result, out = staged_result(site, chapter_id)
    assert (result["route"], result["outcome"]) == ("avif", "avif"), "force_avif: the floor gate only"
    assert [p["name"] for p in out] == ["000_cover.avif", "001.avif", "002.avif"]


@budget(load="pool")
def test_an_untouched_chapter_takes_the_cover_in_its_own_format(site):
    chapter_id = site.chapter(site.series(), [("001.webp", webp(colour(seed=1))), ("002.webp", webp(colour(seed=2)))])
    add_cover(site, chapter_id, COVER)
    result, out = staged_result(site, chapter_id)
    assert result["outcome"] == "untouched"
    assert [p["name"] for p in out] == ["000_cover.webp", "001.webp", "002.webp"]


@budget(load="pool")
def test_a_cover_whose_avif_fails_is_left_out_with_the_reason(site, caplog):
    fake.SCORE[0] = lambda _ref, dec: 50.0 if dec.name.startswith("000_cover") else 90.0
    chapter_id = site.chapter(site.series(), pages(2))
    add_cover(site, chapter_id, COVER)
    result, out = staged_result(site, chapter_id)
    assert result["outcome"] == "avif"
    assert [p["name"] for p in out] == ["001.avif", "002.avif"]
    assert result["cover"] is None
    assert "below the floor" in result["cover_skipped"]
    assert "cover not inserted" in caplog.text


@budget(load="pool")
def test_pages_sharing_no_cover_format_go_out_without_it(site):
    fake.SCORE[0] = lambda _ref, _dec: 50.0
    chapter_id = site.chapter(site.series(), [("001.jpg", jpeg(colour(seed=1))), ("002.webp", webp(colour(seed=2)))])
    add_cover(site, chapter_id, COVER)
    result, out = staged_result(site, chapter_id)
    assert result["outcome"] == "untouched"
    assert len(out) == 2
    assert result["cover_skipped"] == "its untouched pages (JPEG, WEBP_LOSSY) share no cover format"


def fails_the_attempt(site, chapter_id, match):
    """Check that the cover fails the attempt with an error matching match, and the scratch folder is gone."""
    with pytest.raises(covers.CoverError, match=match):
        site.run(chapter_id)
    assert not site.scratch(chapter_id).exists()


@budget(load="pool")
def test_a_cover_outside_paths_covers_fails_the_attempt_naming_its_path(site):
    chapter_id = site.chapter(site.series(), pages(1))
    add_cover(site, chapter_id, COVER, rel="../outside.jpg")
    fails_the_attempt(site, chapter_id, "not inside paths.covers")


@budget(load="pool")
def test_an_absolute_cover_path_fails_the_attempt_naming_its_path(site, tmp_path):
    chapter_id = site.chapter(site.series(), pages(1))
    rel = str(tmp_path / "abs.jpg")
    add_cover(site, chapter_id, COVER, rel=rel)
    (config.abs_path(site.cfg["paths"]["covers"]) / rel).unlink()
    fails_the_attempt(site, chapter_id, "not inside paths.covers")


@budget(load="pool")
def test_a_cover_of_another_sha256_fails_the_attempt_naming_its_path(site):
    chapter_id = site.chapter(site.series(), pages(1))
    add_cover(site, chapter_id, COVER, sha256="0" * 64)
    fails_the_attempt(site, chapter_id, "another sha256")


@budget(load="pool")
def test_a_missing_cover_fails_the_attempt_naming_its_path(site):
    chapter_id = site.chapter(site.series(), pages(1))
    add_cover(site, chapter_id, COVER)
    (config.abs_path(site.cfg["paths"]["covers"]) / "vol/1.jpg").unlink()
    fails_the_attempt(site, chapter_id, "is missing")


@budget(load="pool")
def test_an_avif_only_chapter_whose_avif_cover_fails_names_the_floor(site):
    fake.SCORE[0] = lambda _ref, _dec: 50.0

    chapter_id = site.chapter(site.series(), [("001.avif", encoded(colour(seed=1), "AVIF"))])
    add_cover(site, chapter_id, COVER)
    result, _ = staged_result(site, chapter_id)
    assert result["outcome"] == "untouched"
    assert "below the floor" in result["cover_skipped"]


@budget(load="pool")
def test_a_lossless_png_chapter_replaces_its_cover_page_with_a_png_cover(site):
    fake.SCORE[0] = lambda _ref, _dec: 50.0
    members = [("000_cover.png", png(colour(seed=5))), ("001.png", png(colour(seed=1))), ("002.png", png(gray()))]
    chapter_id = site.chapter(site.series(), members)
    add_cover(site, chapter_id, COVER)
    result, out = staged_result(site, chapter_id)
    assert result["outcome"] == "lossless"
    assert [p["name"] for p in out] == ["000_cover.png", "001.png", "002.png"]
    assert result["cover"]["format"] == "PNG"
    assert (out[0]["width"], out[0]["height"]) == (96, 144)


@budget(load="pool")
def test_a_blanked_rendered_chapter_of_a_fixed_series_is_rendered_once(site, monkeypatch):
    series_id = site.series()
    with db.transaction(site.conn):
        site.conn.execute(
            "INSERT INTO series_calibration (series_id, grp, q, fixed, origin, why) "
            "VALUES (%s, 'colour', 70, 1, 'record', 'r')",
            (series_id,),
        )
    renders = []
    real = image.render
    monkeypatch.setattr(image, "render", lambda p, src, out, **kw: renders.append(out.name) or real(p, src, out, **kw))
    edit = {
        "version": 1,
        "ops": [
            {"op": "remove_rows", "page": 0, "rows": [100, 128], "cause": _U},
            {"op": "blank", "page": 1, "box": [10, 10, 40, 30], "fill": [200, 30, 30], "cause": _U},
        ],
    }
    result, _ = staged_result(site, site.chapter(series_id, pages(2), edit=edit))
    assert renders == ["render-painted"], "no group wants samples: 1 render"
    assert result["blanked"] == ["002.jpg"], "no group wants samples: 1 render"


BLANKED_RENDER_EDIT = {
    "version": 1,
    "ops": [
        {"op": "remove_rows", "page": 0, "rows": [100, 128], "cause": _U},
        {"op": "blank", "page": 1, "box": [10, 10, 40, 30], "fill": [200, 30, 30], "cause": _U},
    ],
}


@budget(load="pool")
def test_a_blanked_rendered_chapter_rendered_twice_stages_the_blanked_render(site, monkeypatch):
    encoded = []
    real = image.process_chapter

    def spy(pages, *rest, **named):
        encoded.extend(p.parent.name for p in pages.rendered)
        return real(pages, *rest, **named)

    monkeypatch.setattr(image, "process_chapter", spy)
    renders = []
    real_render = image.render
    monkeypatch.setattr(
        image, "render", lambda p, src, out, **kw: renders.append(out.name) or real_render(p, src, out, **kw)
    )
    result, _ = staged_result(site, site.chapter(site.series(), pages(2), edit=BLANKED_RENDER_EDIT))
    assert renders == ["render", "render-painted"], "an open group wants samples: the unblanked render is made too"
    assert encoded, "the staged pages are encoded from the blanked render"
    assert set(encoded) == {"render-painted"}, "the staged pages are encoded from the blanked render"
    assert result["blanked"] == ["002.jpg"]


def _cover_read_error(site, monkeypatch, winerror):
    path = config.abs_path(site.cfg["paths"]["covers"]) / "vol" / "1.jpg"
    path.parent.mkdir(parents=True)
    path.write_bytes(COVER)
    error = WinFileNotFoundError(errno.ENOENT, "The network path was not found", str(path))
    error.winerror = winerror

    def gone(_self):
        raise error

    monkeypatch.setattr(Path, "read_bytes", gone)
    return error, db_row(path="vol/1.jpg", sha256=hashlib.sha256(COVER).hexdigest())


@budget(load="pool")
def test_a_missing_cover_file_is_a_cover_error(site, monkeypatch):
    _, row = _cover_read_error(site, monkeypatch, winerror=None)
    with pytest.raises(covers.CoverError, match="is missing"):
        covers.load(site.cfg, row)


@budget(load="pool")
def test_a_dropped_share_while_reading_a_cover_reaches_the_caller(site, monkeypatch):
    error, row = _cover_read_error(site, monkeypatch, winerror=53)
    with pytest.raises(FileNotFoundError) as e:
        covers.load(site.cfg, row)
    assert e.value is error, "a dropped share reaches workflow.share_errors as it is, to become Unreachable('share')"
    assert errors.dropped_share(e.value), (
        "a dropped share reaches workflow.share_errors as it is, to become Unreachable('share')"
    )


@budget(load="pool")
def test_a_gray_chapter_whose_colour_cover_page_is_replaced_stays_gray(site):
    members = [("000_cover.jpg", jpeg(colour(seed=5))), *pages(2, page=lambda seed: gray(seed=seed).convert("RGB"))]
    chapter_id = site.chapter(site.series(), members)
    add_cover(site, chapter_id, COVER)
    result, _ = staged_result(site, chapter_id)
    assert result["cover"], "neither the cover nor the page it replaces counts"
    assert result["gray"] is True, "neither the cover nor the page it replaces counts"


@budget(load="pool")
def test_a_strip_chapter_takes_the_cover_in_place_of_its_own(site):
    members = [("000_cover.jpg", jpeg(colour((200, 300), seed=9)))] + [
        (f"{i:03d}.jpg", jpeg(colour((200, 1400), seed=70 + i))) for i in range(1, 4)
    ]
    chapter_id = site.chapter(site.series("Strip", layout="strip"), members)
    add_cover(site, chapter_id, COVER)
    result, out = staged_result(site, chapter_id)
    names = [p["name"] for p in out]
    assert result["route"] == "rendered-avif"
    assert names[0] == "000_cover.avif"
    assert names.count("000_cover.avif") == 1
    assert out[0]["width"] == 200, "the cover at the strip's page width"
    assert result["pages_out"] == len(names), "the cover at the strip's page width"


@budget(load="pool")
def test_a_forced_avif_that_fails_goes_out_untouched_without_the_cover(site):
    fake.SCORE[0] = lambda _ref, dec: 90.0 if dec.name.startswith("000_cover") else 50.0
    members = [("001.jpg", jpeg(colour(seed=1))), ("002.png", png(colour(seed=2)))]
    chapter_id = site.chapter(site.series(), members)
    add_cover(site, chapter_id, COVER)
    result, out = staged_result(site, chapter_id)
    assert (result["route"], result["outcome"]) == ("avif", "untouched")
    assert len(out) == 2
    assert result["cover_skipped"] == "its untouched pages (JPEG, PNG) share no cover format"


# ---------------------------------------------------------------- convert notes and how long status lists them


def listed(site, chapter_id):
    """Return the notes status lists for the chapter ([] when it lists none)."""
    head = f"  chapter {chapter_id} ("
    return [
        line.split("): ", 1)[1]
        for line in status.report(site.conn, base_cfg()["workflow"]["attempt_limit"])
        if line.startswith(head)
    ]


def converted(site, chapter_id):
    """Run convert on the chapter, record its outcome and return the notes status lists for it."""
    outcome = site.run(chapter_id)
    assert isinstance(outcome, workflow.Done), outcome
    site.record(outcome)
    return listed(site, chapter_id)


@budget(load="pool")
def test_a_rejected_avif_is_noted_with_what_was_published(site):
    fake.SCORE[0] = lambda _ref, _dec: 50.0
    chapter_id = site.chapter(site.series(), [("001.jpg", jpeg(colour())), ("002.png", png(colour(seed=3)))])
    (line,) = converted(site, chapter_id)
    assert "convert: AVIF rejected (page " in line, "why the AVIF was rejected"
    assert "published lossless" in line
    assert "convert: lossless chapter stays mixed-format: JPEG+PNG" in line, "R15: mixed-format lossless"


@budget(load="pool")
def test_a4_is_noted_with_its_rendered_pages(site):
    fake.SCORE[0] = lambda _ref, _dec: 50.0
    edit = {"version": 1, "ops": [{"op": "remove_rows", "page": 0, "rows": [64, 128], "cause": _U}]}
    chapter_id = site.chapter(site.series(), [("001.jpg", jpeg(colour())), ("002.png", png(colour(seed=3)))], edit)
    (line,) = converted(site, chapter_id)
    assert "published its rendered pages lossless" in line
    assert "mixed-format" not in line, "rendered pages are all PNGs"


@budget(load="pool")
def test_a_group_scoring_low_at_its_calibrated_quality_is_noted_as_drift(site):
    fake.SCORE[0] = lambda _ref, _dec: 82.0  # passes the floor, under the mean 85 - 2
    series_id = site.series()
    with db.transaction(site.conn):
        site.conn.execute(
            "INSERT INTO series_calibration (series_id, grp, q, fixed, origin, why, samples)"
            " VALUES (%s, 'colour', 75, 1, 'computed', 'test', '[]')",
            (series_id,),
        )
    (line,) = converted(site, site.chapter(series_id, pages(2)))
    assert "convert: quality-drift: colour AVIF mean score 82.0 < 83 at q75" in line


@budget(load="pool")
def test_an_irregular_split_image_is_noted(site):
    chapter_id = site.chapter(site.series("T", aspect=[1.4]), [("001.jpg", jpeg(colour((100, 330))))], edit=_STITCH)
    (line,) = converted(site, chapter_id)
    assert "convert: split: 1 irregular image(s): 001.jpg" in line, "2.36 pages tall: off the snap window"


@budget(load="pool")
def test_a_staged_file_under_10_percent_of_its_download_is_noted(site):
    noise = Image.fromarray(np.random.default_rng(1).integers(0, 255, (900, 900, 3), dtype=np.uint8), "RGB")
    members = [("001.jpg", jpeg(colour())), ("002.png", png(noise))]
    (line,) = converted(
        site,
        site.chapter(site.series(), members, {"version": 1, "ops": [{"op": "remove_page", "page": 1, "cause": _U}]}),
    )
    assert "convert: staged file " in line
    assert "< 10% of the download's" in line


@budget(load="pool")
def test_an_untouched_flag_mix_is_noted(site):
    members = [("001.jpg", jpeg(colour())), ("002.gif", encoded(colour(seed=3), "GIF"))]
    (line,) = converted(site, site.chapter(site.series(), members))
    assert "convert: untouched-flag: formats GIF+JPEG mixed" in line


@budget(load="pool")
def test_a_jpeg_of_another_chroma_subsampling_is_noted(site, monkeypatch):
    monkeypatch.setattr(images, "odd_jpeg_chroma", lambda _data: True)  # Pillow writes no 4:4:0 JPEG
    members = [("001.jpg", encoded(colour(), "JPEG", quality=92, subsampling=0))]
    (line,) = converted(site, site.chapter(site.series(), members))
    assert "convert: JPEG chroma subsampling encoded as 4:4:4: 001.jpg" in line


@budget(load="pool")
def test_a_cover_page_a_volume_cover_replaced_is_no_chroma_note(site, monkeypatch):
    monkeypatch.setattr(images, "odd_jpeg_chroma", lambda _data: True)
    full = {"quality": 92, "subsampling": 0}
    members = [
        ("000_cover.jpg", encoded(colour(seed=5), "JPEG", **full)),
        ("001.jpg", encoded(colour(), "JPEG", **full)),
    ]
    chapter_id = site.chapter(site.series(), members)
    add_cover(site, chapter_id, COVER)
    (line,) = converted(site, chapter_id)
    assert "convert: JPEG chroma subsampling encoded as 4:4:4: 001.jpg" in line, "the replaced 000_cover is not named"


@budget(load="pool")
def test_odd_chroma_is_noted_only_for_colour_pages_of_an_avif_outcome(site, monkeypatch):
    monkeypatch.setattr(images, "odd_jpeg_chroma", lambda _data: True)
    full = {"quality": 92, "subsampling": 0}
    gray_rgb = [("001.jpg", encoded(gray().convert("RGB"), "JPEG", **full))]
    found = converted(site, site.chapter(site.series("G"), gray_rgb))
    assert not any("chroma" in n for n in found), "a gray page encodes 4:0:0"
    fake.SCORE[0] = lambda _ref, _dec: 50.0
    colour_jpeg = [("001.jpg", encoded(colour(), "JPEG", **full))]
    found = converted(site, site.chapter(site.series("L"), colour_jpeg))
    assert not any("chroma" in n for n in found), "a lossless page keeps its own subsampling"


@budget(load="pool")
def test_a_cover_page_a_volume_cover_replaced_is_left_out_of_the_drift_mean(site):
    series_id = site.series()
    with db.transaction(site.conn):
        site.conn.execute(
            "INSERT INTO series_calibration (series_id, grp, q, fixed, origin, why, samples)"
            " VALUES (%s, 'colour', 75, 1, 'computed', 'test', '[]')",
            (series_id,),
        )
    fake.SCORE[0] = lambda ref, _dec: 80.0 if "000_cover" in Path(ref).name else 84.0  # the pages' mean is 84
    members = [("000_cover.jpg", jpeg(colour(seed=5))), *pages(2)]
    chapter_id = site.chapter(series_id, members)
    add_cover(site, chapter_id, COVER)
    assert not any("quality-drift" in n for n in converted(site, chapter_id)), "the replaced page is not the chapter's"


@budget(load="pure")
def test_layout_claims_name_their_source():
    assert strip.layout_claims(["Long Strip", "Manga"], "stored") == [
        ("stored genre", "strip", "Long Strip"),
        ("stored origin", "pages", "Manga"),
    ]
    assert strip.layout_claims(["Manhwa", "Manhua"], "stored") == [], "2 origins: no origin claim"


@budget(load="pure")
def test_page_aspects_differ_to_2_decimals():
    assert strip.same_aspects([1.421, 1.5], [1.424, 1.5]), "the same to 2 decimals"
    assert not strip.same_aspects([1.42], [1.435]), "1.42 and 1.44"
    assert not strip.same_aspects([1.42, 1.5], [1.5, 1.42]), "the order counts: the first is the split's"


@budget(load="pure")
def test_a_4_4_0_jpeg_header_is_an_odd_chroma():
    data = bytearray(encoded(colour(), "JPEG", quality=92, subsampling=0))
    sof = data.index(b"\xff\xc0")
    assert data[sof + 11] == 0x11, "4:4:4: the luma component samples 1x1"
    assert not images.odd_jpeg_chroma(bytes(data))
    data[sof + 11] = 0x12  # luma 1x2: 4:4:0
    assert images.odd_jpeg_chroma(bytes(data)), "4:4:0 is no subsampling avifenc keeps"
    assert not images.odd_jpeg_chroma(jpeg(gray())), "a gray JPEG has no chroma"


@budget(load="pool")
def test_animated_pages_converted_for_a_volume_cover_are_noted(site):
    frames = [colour(seed=1).convert("P"), colour(seed=2).convert("P")]
    gif = encoded(frames[0], "GIF", save_all=True, append_images=frames[1:])
    chapter_id = site.chapter(site.series(), [("001.gif", gif)])
    add_cover(site, chapter_id, COVER)
    (line,) = converted(site, chapter_id)
    assert "convert: animated pages converted to 1 frame for the volume cover: 001.gif" in line


@budget(load="pool")
def test_the_chapter_that_fixes_a_calibration_group_is_noted(site):
    series_id = site.series()
    lines = [converted(site, site.chapter(series_id, pages(8, seed=s))) for s in range(1, 4)]
    fixing = [line for found in lines for line in found if "calibration: colour fixed at q" in line]
    assert len(fixing) == 1, "1 chapter fixes the group, and only it is noted"
    assert "; samples of chapters " in fixing[0], "the chapters its samples came from"


@budget(load="pool")
def test_a_retried_chapter_that_fixed_its_group_is_still_noted(site, monkeypatch):
    series_id = site.series()
    for s in (1, 2):
        converted(site, site.chapter(series_id, pages(8, seed=s)))
    third = site.chapter(series_id, pages(8, seed=3))
    real, failed = check.check, []

    def first_fails(*args, **kw):
        if not failed:  # the fixing attempt fails after its samples are stored
            failed.append(1)
            return ["forced"]
        return real(*args, **kw)

    monkeypatch.setattr(check, "check", first_fails)
    with pytest.raises(RuntimeError, match="forced"):
        site.run(third)
    assert calibration(site, series_id)["colour"]["fixed"] == 1, "the failed attempt fixed the group"
    (line,) = converted(site, third)
    assert "calibration: colour fixed at q" in line, "the retry of the fixing chapter writes its note"


def specks():
    """Return a gray page with 2 faint colour specks, each split across the 8 px colour tiles: it classes gray.

    A crop of 1 to 7 rows lines them up with the tiles: the cropped page classes colour (2 marks are no badge).
    """
    a = np.full((256, 96, 3), 200, np.uint8)
    for y in (4, 204):
        a[y : y + 8, 4:12] = (240, 160, 200)  # spread 80: 20 per tile when split 4 ways
    return a


@budget(load="pool")
def test_a_gray_rendered_page_that_classes_colour_after_its_crop_is_kept_exact(site):
    fake.SCORE[0] = lambda _ref, _dec: 50.0
    page = specks()
    classify = images.classify
    assert classify(page, images.COLOUR_BLOCK, images.TINT_P99, images.MARK_LIMITS)[0] == images.GRAY
    assert classify(page[4:], images.COLOUR_BLOCK, images.TINT_P99, images.MARK_LIMITS)[0] == images.COLOUR
    members = [("001.png", png(Image.fromarray(page, "RGB"))), ("002.png", png(gray(seed=4).convert("RGB")))]
    edit = {"version": 1, "ops": [{"op": "remove_rows", "page": 0, "rows": [0, 4], "cause": _U}]}  # 4 rows cut
    result, out = staged_result(site, site.chapter(site.series(), members, edit))
    assert result["outcome"] == "lossless", "the post-check passes: the page is kept colour, compared exactly"
    assert result["gray"] is False, "BlackAndWhite: a page kept in colour is not gray"
    assert out[0]["height"] == 252


@budget(load="pool")
def test_a_page_a_volume_cover_replaced_counts_in_no_note(site):
    fake.SCORE[0] = lambda _ref, _dec: 50.0
    members = [
        ("000_cover.jpg", jpeg(colour(seed=5))),
        ("001.png", png(colour(seed=1))),
        ("002.png", png(colour(seed=2))),
    ]
    chapter_id = site.chapter(site.series(), members)
    add_cover(site, chapter_id, COVER)
    (line,) = converted(site, chapter_id)
    assert "published lossless" in line
    assert "mixed-format" not in line, "the replaced JPEG cover page is not a page of the staged file"


@budget(load="pool")
def test_a_chapter_whose_only_page_a_volume_cover_replaced_gets_no_mixed_format_note(site):
    # the volume cover's AVIF passes (work/cover), the chapter's own page's fails (work/encode): it goes out lossless
    fake.SCORE[0] = lambda ref, _dec: 50.0 if "encode" in Path(ref).parts else 90.0
    chapter_id = site.chapter(site.series(), [("000_cover.png", png(colour(seed=5)))])
    add_cover(site, chapter_id, COVER)
    found = converted(site, chapter_id)
    result = json.loads(chapter(site.conn, chapter_id)["convert_result"])
    assert (result["outcome"], result["cover"]["format"]) == ("lossless", "AVIF"), "the cover replaced the only page"
    assert not any("mixed-format" in line for line in found), "no page of its own is left: no format to list"


@budget(load="pool")
def test_an_animated_page_of_a_rendered_chapter_is_no_cover_note(site):
    edit = {"version": 1, "ops": [{"op": "remove_rows", "page": 0, "rows": [64, 128], "cause": _U}]}
    members = [("001.jpg", jpeg(colour())), ("002.gif", encoded(colour(seed=3), "GIF"))]
    found = converted(site, site.chapter(site.series(), members, edit))
    assert not any("volume cover" in line for line in found), "only a volume cover's force_avif is noted"


@budget(load="pool")
def test_a_retried_convert_replaces_its_notes_and_keeps_junks(site):
    fake.SCORE[0] = lambda _ref, _dec: 50.0
    chapter_id = site.chapter(site.series(), [("001.jpg", jpeg(colour())), ("002.png", png(colour(seed=3)))])
    with db.transaction(site.conn):
        site.conn.execute(
            "UPDATE chapter SET notes = %s WHERE id = %s",
            (json.dumps(["rest of card mixed: piece 1", "convert: an old note"]), chapter_id),
        )
    site.record(site.run(chapter_id))
    kept = json.loads(chapter(site.conn, chapter_id)["notes"])
    assert kept[0] == "rest of card mixed: piece 1", "junk's note stays"
    assert "convert: an old note" not in kept, "convert's earlier notes are replaced"
    assert any(n.startswith("convert: AVIF rejected") for n in kept)


@budget(load="db")
def test_notes_of_another_prefix_are_refused(site):
    chapter_id = site.chapter(site.series(), pages(1))
    with pytest.raises(ValueError, match="not starting with"), db.transaction(site.conn):
        workflow.replace_notes(site.conn, chapter_id, "convert: ", ["junk: x"])


@budget(load="db")
def test_status_lists_done_chapters_notes_of_the_last_7_days_and_counts_older_ones(site):
    series_id = site.series()
    old, recent, open_ = (site.chapter(series_id, pages(1)) for _ in range(3))
    now = datetime.fromisoformat(db.now(site.conn))
    with db.transaction(site.conn):
        for chapter_id, days, state in ((old, 8, "done"), (recent, 1, "done"), (open_, 30, "ready")):
            site.conn.execute(
                "UPDATE chapter SET notes = %s, status = %s, updated_at = %s WHERE id = %s",
                (json.dumps([f"note {chapter_id}"]), state, (now - timedelta(days=days)).isoformat(), chapter_id),
            )
    assert listed(site, old) == [], "a done chapter updated 8 days ago is not listed"
    assert listed(site, recent) == [f"note {recent}"]
    assert listed(site, open_) == [f"note {open_}"], "an open chapter is listed however old"
    assert "  1 done chapter(s) with notes, updated over 7 days ago: not listed" in status.report(
        site.conn, base_cfg()["workflow"]["attempt_limit"]
    )


@budget(load="pool")
def test_status_counts_done_chapters_with_only_routine_notes_apart(site):
    series_id = site.series()
    only, mixed, old, open_ = (site.chapter(series_id, pages(1)) for _ in range(4))
    blank, width, short = "blank pages: 002.png", "width outliers: 1 of 4 pages", "short: strip length 1"
    now = datetime.fromisoformat(db.now(site.conn))
    with db.transaction(site.conn):
        for chapter_id, notes, days, state in (
            (only, [blank], 1, "done"),
            (mixed, [blank, short], 1, "done"),
            (old, [width], 30, "done"),
            (open_, [blank, width], 1, "ready"),
        ):
            site.conn.execute(
                "UPDATE chapter SET notes = %s, status = %s, updated_at = %s WHERE id = %s",
                (json.dumps(notes), state, (now - timedelta(days=days)).isoformat(), chapter_id),
            )
    lines = status.report(site.conn, base_cfg()["workflow"]["attempt_limit"])
    assert listed(site, only) == [], "a done chapter with only routine notes is not listed"
    assert listed(site, mixed) == [short], "a done chapter's routine notes are left out"
    assert listed(site, open_) == [f"{blank}; {width}"], "an open chapter is listed whole"
    assert "  2 done chapter(s) with only blank-page or width notes: not listed" in lines, "of every age"
    assert not any("updated over 7 days ago" in line for line in lines), "the old routine-only one is not there"


@budget(load="pool")
def test_convert_opens_download_once_and_never_zip_opens_staged_file(site, monkeypatch):
    chapter_id = site.chapter(site.series(), pages(2))
    ((dl_stored,),) = site.conn.execute("SELECT download_path FROM chapter WHERE id = %s", (chapter_id,)).fetchall()
    dl_path = config.to_local(site.cfg, dl_stored)
    staging = config.abs_path(site.cfg["paths"]["staging"])
    dl_opens = 0
    staged_zip_opens = 0
    real_zip = zipfile.ZipFile

    def spy_zip(file, *args, **kwargs):
        nonlocal dl_opens, staged_zip_opens
        p = Path(file) if isinstance(file, (str, Path)) else None
        if p is not None:
            if p == dl_path:
                dl_opens += 1
            elif p.parent == staging:
                staged_zip_opens += 1
        return real_zip(file, *args, **kwargs)

    monkeypatch.setattr(zipfile, "ZipFile", spy_zip)
    assert isinstance(site.run(chapter_id), workflow.Done)
    assert dl_opens == 1, "convert opens the download CBZ once (extract_members feeds measure_pages)"
    assert staged_zip_opens == 0, "post-check runs in local scratch; staged CBZ is verified by size + SHA-256"


@budget(load="pure")
def test_target_names_prefixes_leading_zero_cover_when_plain_order_differs_from_natural():
    """00_cover.jpg / 0_cover.jpg gets 000- prefix so plain and natural orders agree."""
    for cover_name in ("00_cover.jpg", "0_cover.jpg"):
        got = convert_pages.target_names([(cover_name, images.JPEG), ("01.jpg", images.JPEG)])
        assert convert_pages.name_problems(got) == [], f"{cover_name}: {got}"
        assert got[0].startswith("000-"), got


@budget(load="fs", seconds=2)
def test_page_size_reads_avif_dimensions_without_full_decode(tmp_path, monkeypatch):
    """images.page_size reads AVIF dimensions header-only without calling images.open_image."""
    avif_path = tmp_path / "page.avif"
    rng = np.random.default_rng(7)
    arr = rng.integers(0, 256, (750, 550, 3), dtype=np.uint8)
    Image.fromarray(arr, "RGB").save(avif_path, format="AVIF")
    assert avif_path.stat().st_size > images.HEADER_BYTES
    assert images.file_dimensions(avif_path) is None, "truncated AVIF header must fall through file_dimensions"

    def boom(_src):
        msg = "open_image must not be called for a readable AVIF header"
        raise AssertionError(msg)

    monkeypatch.setattr(images, "open_image", boom)
    assert images.page_size(avif_path) == (550, 750)


# ---------------------------------------------------------------- the calibration spread at a series' first conversion


def three_chapters(site, series_id, second=None, third=None):
    """Add 3 convert-stage chapters of 8 colour JPEG pages each (or the members given); return their ids."""
    return [
        site.chapter(series_id, pages(8, seed=1)),
        site.chapter(series_id, second or pages(8, seed=2)),
        site.chapter(series_id, third or pages(8, seed=3)),
    ]


@budget(load="pool", seconds=15)
def test_a_series_with_3_files_is_fixed_by_a_spread_at_its_first_conversion(site):
    fake.SCORE[0] = q_scores(lambda q: 95 - (80 - q) * 0.5)  # q60 the last to pass
    series_id = site.series()
    first, _, _ = three_chapters(site, series_id)
    lines = converted(site, first)
    rows = calibration(site, series_id)
    assert (rows["colour"]["fixed"], rows["colour"]["q"], rows["colour"]["samples"]) == (1, 60, [])
    assert rows["colour"]["why"] == "spread: q55 fails: mean 82.5 < 85 (24 samples); files Ch 1.cbz, Ch 2.cbz, Ch 3.cbz"
    assert (rows["gray"]["fixed"], rows["gray"]["q"]) == (1, 80), "every group gets a row"
    assert json.loads(chapter(site.conn, first)["convert_result"])["quality"]["colour"] == 60, "encoded at the spread q"
    assert any("calibration: colour fixed at q60 by spread: q55 fails" in line for line in lines), lines


@budget(load="pool", seconds=15)
def test_a_spread_left_with_fewer_than_3_usable_files_writes_nothing_and_the_chapter_samples(site):
    series_id = site.series()
    webps = [(f"{i:03d}.webp", webp(colour(seed=50 + i))) for i in range(1, 5)]  # untouched: no AVIF page
    first, _, _ = three_chapters(site, series_id, second=webps, third=webps)
    converted(site, first)
    row = calibration(site, series_id)["colour"]
    assert (row["fixed"], len(row["samples"])) == (0, 8), "no spread: the chapter's own 8 pages are its samples"


@budget(load="pool", seconds=15)
def test_a_chapter_whose_avif_outcome_is_its_cover_alone_does_not_spread(site):
    series_id = site.series()
    cover_only = site.chapter(series_id, [("cover.jpg", jpeg(colour(seed=9)))])
    site.chapter(series_id, pages(8, seed=2))
    site.chapter(series_id, pages(8, seed=3))
    converted(site, cover_only)
    assert calibration(site, series_id) == {}, "no spread from a cover-only chapter, and a cover is never a sample"


@budget(load="pool", seconds=15)
def test_a_spread_whose_claim_is_lost_before_its_write_writes_nothing(site, monkeypatch):
    series_id = site.series()
    first, _, _ = three_chapters(site, series_id)

    def lost(_ctx, _chapter):
        raise workflow.ClaimLost

    monkeypatch.setattr(workflow, "holds_claim", lost)
    with pytest.raises(workflow.ClaimLost):
        site.run(first)
    assert calibration(site, series_id) == {}


@budget(load="pool", seconds=15)
def test_a_share_error_or_a_scorer_error_in_a_spread_writes_nothing(site, monkeypatch):
    series_id = site.series()
    first, _, _ = three_chapters(site, series_id)
    extract = convert_pages.extract_members

    def sibling_gone(cbz, x_dir):
        if Path(cbz).name == "Ch 3.cbz":
            raise OSError(errno.EIO, "share gone")
        return extract(cbz, x_dir)

    monkeypatch.setattr(convert_pages, "extract_members", sibling_gone)
    with pytest.raises(workflow.Unreachable, match="share"):
        site.run(first)
    assert calibration(site, series_id) == {}
    monkeypatch.setattr(convert_pages, "extract_members", extract)

    def no_scorer(*_args):
        msg = "GPU lost"
        raise vship.VshipError(msg)

    monkeypatch.setattr(calibrate, "probe", no_scorer)
    with pytest.raises(vship.VshipError):
        site.run(first)
    assert calibration(site, series_id) == {}, "the scorer's error fails the attempt, nothing written"


@budget(load="fs")
def test_post_check_parallel_matches_serial_and_detects_crc_fail(tmp_path):
    good_pages = [(f"{i:03}.jpg", jpeg(colour(seed=i))) for i in range(1, 10)]  # >= 9 pages exercises sliding window
    rec: check.Staged = {
        "outcome": "untouched",
        "gate": None,
        "edits": "drops",
        "cover": None,
        "lossless": {},
        "scores": {},
        "output": [{"name": n, "sha1": archive.sha1(d)} for n, d in good_pages],
    }
    kept: list[check.SourceBytes] = [{"bytes": len(d)} for _, d in good_pages]
    ok_cbz = staged(tmp_path, good_pages)
    assert check.check(ok_cbz, rec, kept, workers=1) == []
    assert check.check(ok_cbz, rec, kept, workers=4) == []

    for bad_w in (0, -1, True, False):
        with pytest.raises(ValueError, match="positive integer"):
            check.check(ok_cbz, rec, kept, workers=bad_w)

    # Mismatched extensions and undecodable page produce identical failure list order.
    bad_pages = [
        ("001.png", good_pages[0][1]),
        ("002.jpg", good_pages[1][1][:40]),
        ("003.jpg", good_pages[2][1]),
        ("004.png", good_pages[3][1]),
    ]
    bad_rec: check.Staged = {
        **rec,
        "output": [{"name": n, "sha1": archive.sha1(d)} for n, d in bad_pages],
    }
    bad_cbz = staged(tmp_path, bad_pages)
    assert check.check(bad_cbz, bad_rec, [{"bytes": len(d)} for _, d in bad_pages], workers=4) == check.check(
        bad_cbz, bad_rec, [{"bytes": len(d)} for _, d in bad_pages], workers=1
    )

    # Corrupt CRC on a page entry and on an extra entry.
    for target_name, entries in [
        ("002.jpg", good_pages),
        ("notes.txt", [*good_pages, ("notes.txt", b"hello world" * 10)]),
    ]:
        cbz = tmp_path / f"crc_{target_name}.cbz"
        archive.write_local(cbz, entries)
        raw = bytearray(cbz.read_bytes())
        marker = target_name.encode()
        pos = raw.find(marker)
        raw[pos + len(marker) + 5] ^= 0xFF
        cbz.write_bytes(bytes(raw))
        for w in (1, 4):
            assert check.check(cbz, rec, kept, workers=w) == [f"crc-fail: {target_name}"]


@budget(load="fs")
def test_post_check_propagates_memory_error(tmp_path, monkeypatch):
    good_pages = [(f"{i:03}.jpg", jpeg(colour(seed=i))) for i in range(1, 5)]
    rec: check.Staged = {
        "outcome": "untouched",
        "gate": None,
        "edits": "drops",
        "cover": None,
        "lossless": {},
        "scores": {},
        "output": [{"name": n, "sha1": archive.sha1(d)} for n, d in good_pages],
    }
    ok_cbz = staged(tmp_path, good_pages)

    def oom(_self):
        msg = "post-check oom"
        raise MemoryError(msg)

    monkeypatch.setattr(convert_pages.Page, "raw", oom)
    with pytest.raises(MemoryError, match="post-check oom"):
        check.check(ok_cbz, rec, [{"bytes": len(d)} for _, d in good_pages], workers=4)


@budget(load="fs")
def test_plan_build_uses_in_memory_members_without_rereading_files(tmp_path, monkeypatch):
    cbz_path = tmp_path / "ch.cbz"
    archive.write_local(cbz_path, pages(2, seed=1))
    files, members, problems = convert_pages.extract_members(cbz_path, tmp_path / "x")
    assert problems == []
    measured = images.measure_pages(cbz_path, members=members)

    real_read_bytes = Path.read_bytes

    def fail_on_extracted(self):
        if self in files:
            msg = f"unexpected disk re-read of {self}"
            raise AssertionError(msg)
        return real_read_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", fail_on_extracted)
    ch_plan = plan.build_from_members(
        "ch",
        [(p, f, raw) for p, f, (_, raw) in zip(measured, files, members, strict=True)],
        {"version": 1, "ops": []},
        plan.SeriesLayout("pages", None),
        each=map,
    )
    assert len(ch_plan.pages) == 2


@budget(load="pool", seconds=15)
def test_spread_summarizes_left_out_files_in_one_warning_naming_all(site, monkeypatch, caplog):
    series_id = site.series()
    first, _, _ = three_chapters(site, series_id)
    bad_files = [
        calibration_spread.Bad("a.cbz", "no AVIF page"),
        calibration_spread.Bad("b.cbz", "no AVIF page"),
        calibration_spread.Bad("c.cbz", "missing"),
    ]
    monkeypatch.setattr(
        calibration_spread,
        "calibrate_series",
        lambda *_a, **_kw: calibration_spread.Result(left_out=bad_files),
    )
    with caplog.at_level("WARNING", logger="manga_pipeline.stages.convert"):
        site.run(first)
    warnings = [
        r.getMessage() for r in caplog.records if r.levelname == "WARNING" and "spread: left out" in r.getMessage()
    ]
    assert len(warnings) == 1
    msg = warnings[0]
    assert "a.cbz" in msg
    assert "b.cbz" in msg
    assert "c.cbz" in msg
    assert "no AVIF page (2)" in msg
    assert "missing (1)" in msg


@budget(load="pool")
def test_a_scorer_error_costs_1_chapter_1_attempt_and_skips_convert_for_the_run(site):
    series_id = site.series()
    first, second = (site.chapter(series_id, pages(2, seed=s)) for s in (1, 2))
    # claimed after both convert chapters: of another series, and discovered last
    junk = add_chapter(site.conn, add_series(site.conn, "J"), "j1", stage="junk", number=1)

    def gpu_lost(_ref, _dec):
        msg = "GPU lost"
        raise vship.VshipError(msg)

    fake.SCORE[0] = gpu_lost
    claims = []

    def convert_stage(ctx, row):
        claims.append(row["id"])
        return convert.run(ctx, row)

    def run():
        ctx = workflow.context(site.cfg, site.conn, "process")
        stages = {"junk": lambda _ctx, _chapter: workflow.Done(), "convert": convert_stage}
        workflow.run_part(ctx, lambda c: workflow.drain(c, stages))
        with db.transaction(site.conn):  # the junk chapter is done with; its convert is not this test's
            site.conn.execute("UPDATE chapter SET status = 'done' WHERE id = %s", (junk,))
        return ctx

    ctx = run()
    row = chapter(site.conn, first)
    assert (row["status"], row["attempts"], row["last_error"]) == ("ready", 1, "VshipError: GPU lost")
    assert row["retry_after"] is not None, "the failed chapter pauses as after any failure"
    assert claims == [first], "no second convert chapter is claimed in the run"
    assert chapter(site.conn, junk)["stage"] == "convert", "junk goes on after the scorer error"
    assert db.meta_get(site.conn, f"{ctx.owner}.last_result") == "unreachable: gpu"

    for _ in range(2):
        with db.transaction(site.conn):
            site.conn.execute("UPDATE chapter SET retry_after = NULL WHERE id = %s", (first,))
        run()
    assert claims == [first] * 3
    assert (chapter(site.conn, first)["status"], chapter(site.conn, first)["attempts"]) == ("needs_human", 3)
    assert chapter(site.conn, second)["attempts"] == 0, "the other chapter is never charged"


# ---------------------------------------------------------------- the page workers


def counted_pools(monkeypatch, make):
    """Have image.pool make its pools with `make`; return the list they are added to."""
    pools = []

    def pool(workers):
        pools.append(make(workers))
        return pools[-1]

    monkeypatch.setattr(image, "pool", pool)
    return pools


@budget(load="pool")
def test_2_chapters_of_a_process_use_1_pool(site, monkeypatch):
    pools = counted_pools(monkeypatch, fake.PicklingPool)
    series_id = site.series()
    for seed in (1, 2):
        staged_result(site, site.chapter(series_id, pages(2, seed=seed)))
    assert len(pools) == 1


@budget(load="pool", seconds=30)
def test_a_worker_that_dies_fails_its_chapter_1_attempt_and_the_next_gets_new_workers(site, monkeypatch):
    pools = counted_pools(monkeypatch, fake.spawned_pool)
    series_id = site.series()
    first, second = (site.chapter(series_id, pages(2, seed=s)) for s in (1, 2))
    with monkeypatch.context() as m:
        m.setattr(image, "encode_page", fake.die)
        outcome = workflow.work(site.ctx, claimed(site.conn, site.ctx, first), convert.run)
    assert isinstance(outcome, workflow.Failed)
    row = chapter(site.conn, first)
    assert (row["status"], row["attempts"]) == ("ready", 1)
    assert row["last_error"].startswith("BrokenProcessPool")
    staged_result(site, second)
    assert len(pools) == 2, "new workers once the kept ones are broken"


@budget(load="pool", seconds=30)
def test_a_worker_that_dies_between_chapters_costs_nothing(site, monkeypatch):
    pools = counted_pools(monkeypatch, fake.spawned_pool)
    series_id = site.series()
    first, second = (site.chapter(series_id, pages(2, seed=s)) for s in (1, 2))
    staged_result(site, first)
    assert isinstance(pools[0].submit(os._exit, 1).exception(), BrokenExecutor)
    outcome = workflow.work(site.ctx, claimed(site.conn, site.ctx, second), convert.run)
    assert isinstance(outcome, workflow.Done)
    assert len(pools) == 2
    assert chapter(site.conn, second)["attempts"] == 0


@budget(load="pool")
def test_an_error_leaves_no_page_work_running(site):
    """The stage deletes the chapter's scratch folder next: a stop signal between 2 submits leaves work running."""
    jobs = []

    def stopped():
        with convert.encoder(site.cfg) as enc:
            jobs.append(enc.pool.submit(time.sleep, 0.5))
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        stopped()
    assert jobs[0].done()


# ---------------------------------------------------------------- an infill's audit pictures


def infill_chapter(site, members, ops):
    """Add a convert-stage chapter whose dossier holds the ops and an audit row per infill; return (id, dossier id)."""
    chapter_id = site.chapter(site.series(), members, edit=None)
    return chapter_id, audits.save_dossier(site.conn, chapter_id, ops)


def pictures(site, chapter_id, k=0):
    """Return ((before's mode, pixels), (after's mode, pixels)) of the chapter's k-th audit row."""
    folder = audits.folder(site.cfg, chapter_id, k)
    return audits.picture(folder / "before.png"), audits.picture(folder / "after.png")


@budget(load="pool")
def test_a_transparent_pages_audit_pictures_are_rgb_on_white(site, monkeypatch):
    """Converts a page with real alpha and an infill; checks both pictures where it is transparent."""
    audits.paint_with(monkeypatch, 90)
    rgba = np.dstack([np.asarray(colour()), np.full((128, 96), 255, np.uint8)])
    rgba[:, 48:, 3] = 0
    chapter_id, _ = infill_chapter(
        site, [("001.png", png(Image.fromarray(rgba)))], [audits.infill(1, 0, (10, 10, 60, 40))]
    )
    staged_result(site, chapter_id)
    (before_mode, before), (after_mode, after) = pictures(site, chapter_id)
    assert (before_mode, after_mode) == ("RGB", "RGB")
    expected = rgba[..., :3].copy()
    expected[:, 48:] = 255
    assert np.array_equal(before, expected), "before is the page on white"
    expected[10:40, 10:48] = 90
    assert np.array_equal(after, expected), "after is the painted page on white"


@budget(load="pool")
def test_a_gray_pages_audit_pictures_are_both_rgb(site, monkeypatch):
    """Converts an L page with an infill; checks the mode and pixels of both pictures."""
    audits.paint_with(monkeypatch, 90)
    chapter_id, _ = infill_chapter(site, [("001.png", png(gray()))], [audits.infill(1, 0, (10, 10, 60, 40))])
    staged_result(site, chapter_id)
    (before_mode, before), (after_mode, after) = pictures(site, chapter_id)
    assert (before_mode, after_mode) == ("RGB", "RGB")
    expected = np.asarray(gray().convert("RGB")).copy()
    assert np.array_equal(before, expected)
    expected[10:40, 10:60] = 90
    assert np.array_equal(after, expected)


@budget(load="pool")
def test_overlapping_infills_audit_pictures_show_the_page_with_both_painted(site, monkeypatch):
    """Paints 2 overlapping boxes in 2 grays; both after pictures are the whole painted page's crop."""
    used = audits.paint_with(monkeypatch, 90, 170)
    ops = [audits.infill(1, 0, (10, 10, 50, 50)), audits.infill(2, 0, (30, 30, 70, 70))]
    chapter_id, _ = infill_chapter(site, [("001.png", png(colour()))], ops)
    staged_result(site, chapter_id)
    expected = np.asarray(colour()).copy()
    expected[10:50, 10:50] = 90
    expected[30:70, 30:70] = 170
    assert used == [90, 170], "each infill is painted once"
    assert np.array_equal(pictures(site, chapter_id, 0)[1][1], expected)
    assert np.array_equal(pictures(site, chapter_id, 1)[1][1], expected)


@budget(20.0, load="pool")
def test_an_infill_covered_by_a_lift_gets_pictures_of_the_lifted_page(site, monkeypatch):
    """Converts 8 stamped pages with an infill over the 1st stamp; after shows the art given back, not an infill."""
    used = audits.paint_with(monkeypatch, 90)
    pages_in = sp.stamped(8)
    x, y = sp.AT
    chapter_id, _ = infill_chapter(
        site,
        [(f"{i:03d}.png", png(Image.fromarray(one.page))) for i, one in enumerate(pages_in, 1)],
        [audits.infill(1, 0, (x + 20, y, x + 60, y + 20))],
    )
    result, _ = staged_result(site, chapter_id)
    assert result["lifted"]["001.png"] == 1
    assert used == [], "the lift took the infill's place"
    (_, before), (_, after) = pictures(site, chapter_id)
    cut = np.s_[y - 160 : y + 180, 10 : x + 220]
    stamp = pages_in[0].covered[cut]
    art = pages_in[0].art[cut].astype(int)
    assert np.array_equal(before, pages_in[0].page[cut])
    was, now = (np.abs(p.astype(int) - art)[stamp].mean() for p in (before, after))
    assert now < was / 5, "the art under the stamp is back"


@budget(load="pool")
def test_a_chapter_whose_avif_fails_still_gets_its_audit_pictures(site, monkeypatch):
    """Rejects every AVIF; the lossless chapter's infill has both pictures."""
    audits.paint_with(monkeypatch, 90)
    fake.SCORE[0] = lambda _ref, _dec: 50.0
    chapter_id, _ = infill_chapter(site, pages(1), [audits.infill(1, 0, (10, 10, 60, 40))])
    result, _ = staged_result(site, chapter_id)
    assert result["outcome"] == "lossless"
    assert audits.written(site.cfg) == [f"ch-{chapter_id}-10/after.png", f"ch-{chapter_id}-10/before.png"]


@budget(load="pool")
def test_an_audit_folder_reported_as_existing_right_after_its_creation_gets_its_pictures(site, monkeypatch):
    """Injects the share's mkdir fault on the audit folder."""
    chapter_id, _ = infill_chapter(site, pages(1), [audits.infill(1, 0, (10, 10, 60, 40))])
    real_mkdir = os.mkdir
    faults = [audits.folder(site.cfg, chapter_id).resolve()]

    def mkdir(path, *a, **kw):
        real_mkdir(path, *a, **kw)
        if Path(path) in faults:
            faults.remove(Path(path))
            raise FileExistsError(errno.EEXIST, "exists", str(path))

    monkeypatch.setattr(os, "mkdir", mkdir)
    staged_result(site, chapter_id)
    assert faults == [], "the fault was injected"
    assert audits.written(site.cfg) == [f"ch-{chapter_id}-10/after.png", f"ch-{chapter_id}-10/before.png"]


@budget(load="pool")
def test_a_picture_that_cannot_be_written_fails_the_attempt_and_the_retry_completes_both(site, monkeypatch):
    """Refuses the 1st after.png.part through the part's drain, then runs the chapter again."""
    chapter_id, _ = infill_chapter(site, pages(1), [audits.infill(1, 0, (10, 10, 60, 40))])
    real_save, refused = Image.Image.save, []

    def save(self, fp, *a, **kw):
        if not refused and Path(fp).name == "after.png.part":
            refused.append(fp)
            raise PermissionError(errno.EACCES, "denied", str(fp))
        return real_save(self, fp, *a, **kw)

    monkeypatch.setattr(Image.Image, "save", save)

    def run():
        ctx = workflow.context(site.cfg, site.conn, "process")
        workflow.run_part(ctx, lambda c: workflow.drain(c, {"convert": convert.run}))
        return chapter(site.conn, chapter_id)

    row = run()
    assert (row["stage"], row["status"], row["attempts"], row["staged_path"]) == ("convert", "ready", 1, None)
    assert "denied" in row["last_error"]
    assert list(config.abs_path(site.cfg["paths"]["staging"]).glob("*.cbz")) == [], "nothing is staged"
    with db.transaction(site.conn):
        site.conn.execute("UPDATE chapter SET retry_after = NULL WHERE id = %s", (chapter_id,))
    row = run()
    assert (row["stage"], row["status"]) == ("comicinfo", "ready")
    (_, before), (_, after) = pictures(site, chapter_id)
    assert before.shape == after.shape == (128, 96, 3), "both pictures are whole"


@budget(load="pool")
def test_a_claim_lost_during_the_encode_writes_no_picture(site, monkeypatch):
    """Another run takes the chapter during the encode, after the calibration's own claim check."""
    chapter_id, _ = infill_chapter(site, pages(1), [audits.infill(1, 0, (10, 10, 60, 40))])

    real = image.process_chapter

    def taken(*args, **kw):
        with db.transaction(site.conn):
            site.conn.execute("UPDATE chapter SET claim_count = claim_count + 1 WHERE id = %s", (chapter_id,))
        return real(*args, **kw)

    monkeypatch.setattr(image, "process_chapter", taken)
    with pytest.raises(workflow.ClaimLost):
        site.run(chapter_id)
    assert audits.written(site.cfg) == []
    assert list(config.abs_path(site.cfg["paths"]["staging"]).glob("*.cbz")) == []


@budget(load="pool")
def test_a_row_answered_while_the_pages_are_painted_gets_no_pictures(site, monkeypatch):
    """Answers the 1st of 2 rows during the inpainting; only the 2nd gets pictures."""
    ops = [audits.infill(1, 0, (10, 10, 30, 30)), audits.infill(2, 0, (10, 40, 30, 60))]
    chapter_id, dossier_id = infill_chapter(site, pages(2), ops)
    answers = [0]

    def answered():
        while answers:
            audits.answer(site.conn, dossier_id, answers.pop())

    audits.paint_with(monkeypatch, 90, during=answered)
    staged_result(site, chapter_id)
    assert audits.written(site.cfg) == [f"ch-{chapter_id}-11/after.png", f"ch-{chapter_id}-11/before.png"]


@budget(load="pool")
def test_encoder_forwards_distinct_gpu_and_score_threads(site):
    convert.loaded_scorer.cache_clear()
    try:
        site.cfg["convert"]["gpu"] = 1
        site.cfg["convert"]["score_threads"] = 5
        with convert.encoder(site.cfg) as enc:
            assert isinstance(enc.scorer, fake.FakeScorer)
            assert enc.scorer.gpu == 1
            assert enc.scorer.threads_count == 5
    finally:
        convert.loaded_scorer.cache_clear()
        convert.close_pool()
