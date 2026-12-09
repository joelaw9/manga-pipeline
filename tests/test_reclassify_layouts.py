"""The book-page re-evaluation of stored computed strips (scripts/reclassify_layouts.py; plan layout-book-pages).

Series built in the database with files on the test share: book pages (gray, 1 printed size, white margins: every
join continuous, so geometry alone stored them as strips) and colour slices.
"""

import io
import json
from contextlib import closing

import numpy as np
import pytest
from PIL import Image

from manga_pipeline import archive, config, db, preflight
from scripts import reclassify_layouts

from tests import pages as fx
from tests.builders import add_chapter, add_series, adopted, config_file, running
from tests.timing import budget


def png(im):
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


def book_pages(n=4):
    out = []
    for i in range(n):
        a = np.asarray(fx.manga_page((140, 200), seed=i)).copy()
        a[:8], a[-8:] = 255, 255
        out.append((f"{i + 1:03d}.png", png(Image.fromarray(a))))
    return out


def colour_slices(n=4):
    im = fx.webtoon_page((140, 200 * n), seed=1)
    return [(f"{i + 1:03d}.png", png(im.crop((0, 200 * i, 140, 200 * i + 200)))) for i in range(n)]


@pytest.fixture
def site(tmp_path):
    cfg = adopted(tmp_path)
    with closing(db.connect(cfg)) as conn:
        yield Site(cfg, conn, tmp_path)


class Site:
    """An adopted site with builders of strip series, their files and the script's run."""

    def __init__(self, cfg, conn, tmp_path):
        """Store the site's config, connection and test folder."""
        self.cfg, self.conn, self.tmp_path = cfg, conn, tmp_path

    def series(self, name="S", layout="strip", origin="computed", rules_key=None):
        """Add a series with its series_conversion row and a computed and a record calibration group."""
        series_id = add_series(self.conn, name, origin="kavita")
        with db.transaction(self.conn):
            self.conn.execute("UPDATE series SET rules_key = %s WHERE id = %s", (rules_key, series_id))
            self.conn.execute(
                "INSERT INTO series_conversion (series_id, layout, origin) VALUES (%s, %s, %s)",
                (series_id, layout, origin),
            )
            self.conn.execute(
                """INSERT INTO series_calibration (series_id, grp, q, fixed, origin, why)
                VALUES (%s, 'gray', 60, 1, 'computed', 'strip'), (%s, 'colour', 70, 1, 'record', 'record')""",
                (series_id, series_id),
            )
        return series_id

    def file(self, series_id, n, members, *, origin="pipeline", original=True):
        """Add confirmed file n: a pipeline file with its original kept (or none), or an adopted library file."""
        library = config.abs_path(self.cfg["paths"]["library"]) / f"S{series_id}" / f"Ch {n}.cbz"
        library.parent.mkdir(parents=True, exist_ok=True)
        archive.write(library, members)
        kept = None
        if origin == "pipeline" and original:
            path = config.abs_path(self.cfg["paths"]["retention"]) / f"S{series_id}" / f"Chapter {n}.cbz"
            path.parent.mkdir(parents=True, exist_ok=True)
            archive.write(path, members)
            kept = config.to_stored(self.cfg, path)
        with db.transaction(self.conn):
            return self.conn.execute(
                """INSERT INTO published_file
                    (library_path, series_id, identity, state, origin, original, source_name, junk)
                VALUES (%s, %s, %s, 'confirmed', %s, %s, %s, %s) RETURNING id""",
                (
                    config.to_stored(self.cfg, library),
                    series_id,
                    json.dumps(["", None, "", str(n), ""]),
                    origin,
                    kept,
                    f"Chapter {n}",
                    2.5 if origin == "pipeline" else None,
                ),
            ).fetchone()["id"]

    def book_series(self, name="S", **kw):
        """Add a computed strip of 3 pipeline files of book pages; return its id."""
        series_id = self.series(name, **kw)
        for n in (1, 2, 3):
            self.file(series_id, n, book_pages())
        return series_id

    def run(self, *args):
        """Run the script on the site with these arguments; return its exit code."""
        return reclassify_layouts.main(["--config", str(config_file(self.tmp_path, self.cfg)), *args])

    def layout(self, series_id):
        """Return the series' stored (layout, origin)."""
        return tuple(
            self.conn.execute(
                "SELECT layout, origin FROM series_conversion WHERE series_id = %s", (series_id,)
            ).fetchone()
        )

    def groups(self, series_id):
        """Return the series' calibration groups, sorted."""
        rows = self.conn.execute("SELECT grp FROM series_calibration WHERE series_id = %s ORDER BY grp", (series_id,))
        return [r[0] for r in rows]


@budget(load="db", seconds=10)
def test_a_computed_strip_of_book_pages_flips_to_pages(site, capsys):
    series_id = site.book_series()
    convert = add_chapter(site.conn, series_id, '["", null, "", "4", ""]', stage="convert", status="ready")
    assert site.run() == 0
    assert site.layout(series_id) == ("pages", "computed"), "a book sample flips the stored strip"
    stage = site.conn.execute("SELECT stage FROM chapter WHERE id = %s", (convert,)).fetchone()[0]
    assert stage == "junk", "its download at convert goes back to junk (workflow.layout_changed)"
    junk = [r[0] for r in site.conn.execute("SELECT junk FROM published_file WHERE series_id = %s", (series_id,))]
    assert junk == [None, None, None], "strip-row junk means nothing under pages"
    assert site.groups(series_id) == ["colour"], "the computed group goes, the record's stays"
    out = capsys.readouterr().out
    ids = " ".join(str(r[0]) for r in site.conn.execute("SELECT id FROM published_file ORDER BY id"))
    assert f"  rebuild: {ids}\n" in out, "the files rewrite rebuild takes are printed"
    assert "1 of 1 series flipped" in out


@budget(load="db", seconds=10)
def test_a_series_whose_stored_genres_claim_strip_does_not_flip(site, capsys):
    series_id = site.book_series()
    with db.transaction(site.conn):
        site.conn.execute(
            """INSERT INTO fetched (series_id, source, kind, payload, payload_hash, fetched_at)
            VALUES (%s, 'mangabaka', 'series', %s, 'h', '2026-01-01')""",
            (series_id, json.dumps({"id": 50, "type": "manhwa"})),
        )
    assert site.run() == 0
    assert site.layout(series_id) == ("strip", "computed"), "a Manhwa keeps its strip"
    assert f"series {series_id}: claimed" in capsys.readouterr().out


@budget(load="db", seconds=10)
def test_only_computed_strips_of_book_pages_change(site):
    record = site.book_series("Record", origin="record")
    pages = site.book_series("Pages", layout="pages")
    colour = site.series("Colour")
    for n in (1, 2, 3):
        site.file(colour, n, colour_slices())
    (site.tmp_path / "overrides" / "over.yaml").write_text("layout: strip\n", encoding="utf-8")
    (site.tmp_path / "overrides" / "bad.yaml").write_text("layout: [\n", encoding="utf-8")
    over = site.book_series("Over", rules_key="over")
    bad = site.book_series("Bad", rules_key="bad")
    assert site.run() == 0
    assert [site.layout(s) for s in (record, pages, colour, over, bad)] == [
        ("strip", "record"),
        ("pages", "computed"),
        ("strip", "computed"),
        ("strip", "computed"),
        ("strip", "computed"),
    ], "a record, a stored pages, colour slices and a series with an override file (named or malformed) stay"
    assert site.groups(colour) == ["colour", "gray"], "an unflipped series keeps its calibration"


@budget(load="db", seconds=10)
def test_a_pipeline_file_with_no_original_is_left_out_and_library_files_are_sampled(site, capsys):
    series_id = site.series()
    bare = site.file(series_id, 1, colour_slices(), original=False)
    for n in (2, 3, 4):
        site.file(series_id, n, book_pages(), origin="library")
    assert site.run() == 0
    assert site.layout(series_id) == ("pages", "computed"), "the stitched file is no sample: its library files are"
    out = capsys.readouterr().out
    assert f"left out file {bare}: a pipeline file with no original" in out
    assert f"  no original (left stitched): {bare}\n" in out


@budget(load="db", seconds=10)
def test_dry_run_writes_nothing_and_a_rerun_flips_nothing_more(site, capsys):
    series_id = site.book_series()
    assert site.run("--dry-run") == 0
    assert site.layout(series_id) == ("strip", "computed"), "a dry run writes nothing"
    assert "1 of 1 series would flip" in capsys.readouterr().out
    assert site.run() == 0
    assert site.run() == 0
    assert "0 of 0 series flipped" in capsys.readouterr().out.splitlines()[-1], "a flipped series is no strip"


@budget(load="db", seconds=10)
def test_a_listed_series_that_is_no_computed_strip_is_refused(site, capsys):
    strip_id = site.book_series()
    record = site.book_series("Record", origin="record")
    assert site.run("--series", str(strip_id), str(record)) == 2
    assert site.layout(strip_id) == ("strip", "computed"), "refused before any work"
    assert f"series {record}: not a computed layout" in capsys.readouterr().out


@budget(load="db", seconds=10)
def test_a_rerun_with_the_same_list_lists_a_flipped_series_again(site, capsys):
    """A stopped run is rerun with its --series list: a series it flipped already has its files printed again."""
    series_id = site.book_series()
    assert site.run("--series", str(series_id)) == 0
    capsys.readouterr()
    assert site.run("--series", str(series_id)) == 0
    out = capsys.readouterr().out
    assert f"series {series_id}: already pages" in out, "not refused: it is a computed layout"
    assert "  rebuild: " in out, "its rebuild ids are printed again"


@budget(load="db", seconds=10)
def test_an_original_no_longer_in_retention_is_left_out(site, capsys):
    series_id = site.series()
    purged = site.file(series_id, 1, colour_slices())
    for n in (2, 3, 4):
        site.file(series_id, n, book_pages())
    original = site.conn.execute("SELECT original FROM published_file WHERE id = %s", (purged,)).fetchone()[0]
    config.to_local(site.cfg, original).unlink()
    assert site.run() == 0
    assert site.layout(series_id) == ("pages", "computed"), "the purged original is no sample: the rest are"
    out = capsys.readouterr().out
    assert f"left out file {purged}: its original {original} is no longer in retention" in out
    assert f"  original not on the share: {purged}\n" in out, "its rebuild would fail: marked"


@budget(load="db", seconds=10)
def test_a_file_that_cannot_be_opened_holds_its_series(site, capsys):
    series_id = site.series()
    for n in (1, 2, 3):
        site.file(series_id, n, book_pages(), origin="library")
    path = site.conn.execute("SELECT library_path FROM published_file ORDER BY id LIMIT 1").fetchone()[0]
    config.to_local(site.cfg, path).unlink()
    assert site.run() == 0
    assert site.layout(series_id) == ("strip", "computed"), "held: not flipped"
    assert f"series {series_id}: held" in capsys.readouterr().out


@budget(load="db", seconds=10)
def test_a_share_drop_stops_the_run_keeping_its_flips(site, capsys):
    first, second = site.book_series("A"), site.series("B")
    for n in (1, 2, 3):
        site.file(second, n, book_pages(), origin="library")
    path = site.conn.execute(
        "SELECT library_path FROM published_file WHERE series_id = %s ORDER BY id LIMIT 1", (second,)
    ).fetchone()[0]
    config.to_local(site.cfg, path).unlink()
    preflight.owner_file(site.cfg).unlink()  # unmounted: a file missing is the share's (A's files still read)
    assert site.run() == 1, "a share drop stops the run"
    assert [site.layout(first), site.layout(second)] == [("pages", "computed"), ("strip", "computed")]
    out = capsys.readouterr()
    assert f"series {first}: book: flips to pages" in out.out, "the flip made is printed"
    assert "error: " in out.err


@budget(load="db", seconds=10)
def test_a_part_running_refuses_the_live_run(site):
    series_id = site.book_series()
    with running(site.cfg, "process"):
        assert site.run() == 3, "a part runs: refused"
    assert site.layout(series_id) == ("strip", "computed"), "nothing written"
