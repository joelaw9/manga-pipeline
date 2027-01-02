"""The calibration spread (manga_pipeline/calibration_spread.py, scripts/calibrate_spread.py; SPEC "Calibration").

A series calibrated from 3 of its files spread over the series: the spread itself, mostly
through the bulk script's run, and its file list. The convert stage's spread: tests/test_convert_stage.py. Tools and
scorer are the fakes.
"""

import errno
import json
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from manga_pipeline import archive, calibration_spread, config, db, errors, images, preflight, workflow
from manga_pipeline.convert import calibrate, image, plan, tools, vship
from manga_pipeline.convert import pages as convert_pages
from manga_pipeline.stages import convert
from scripts import calibrate_spread

from tests.builders import WinFileNotFoundError, add_chapter, add_series, adopted, config_file, running
from tests.convert_pages import colour, gray, jpeg, png, webp
from tests.fakes import convert as fake
from tests.timing import budget

LADDER_SCORES = {80: 95.0, 75: 92.5, 70: 90.0, 65: 87.5, 60: 85.0, 55: 82.5, 50: 80.0}  # q55: mean 82.5 < 85


def by_quality(_ref, dec):
    """Score an AVIF by the quality fake_run encoded it at: q60 is the last step to pass."""
    return LADDER_SCORES[fake.quality_of(dec)]


@pytest.fixture
def site(tmp_path):
    cfg = adopted(tmp_path)
    fake.SCORE[0] = by_quality
    with closing(db.connect(cfg)) as conn:
        yield Site(cfg, conn, tmp_path)


class Site:
    """An adopted site with builders of adopted series and their files, and the script's run."""

    def __init__(self, cfg, conn, tmp_path):
        """Store the site's config, connection and test folder."""
        self.cfg, self.conn, self.tmp_path = cfg, conn, tmp_path

    def series(self, name="S", layout="pages", aspect=None, origin="kavita"):
        """Add a series (adopted by default) with its series_conversion row; return its id."""
        series_id = add_series(self.conn, name, origin=origin)
        with db.transaction(self.conn):
            self.conn.execute(
                "INSERT INTO series_conversion (series_id, layout, page_aspect, origin)"
                " VALUES (%s, %s, %s, 'computed')",
                (series_id, layout, None if aspect is None else json.dumps(aspect)),
            )
        return series_id

    def file(self, series_id, n, members):
        """Add adopted file `Ch <n>.cbz` of the series holding `members` (bytes: the file's own); return its id."""
        path = config.abs_path(self.cfg["paths"]["library"]) / f"S{series_id}" / f"Ch {n}.cbz"
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(members, bytes):
            path.write_bytes(members)
        else:
            archive.write(path, members)
        with db.transaction(self.conn):
            return self.conn.execute(
                """INSERT INTO published_file (library_path, series_id, identity, state, origin, comicinfo_number)
                VALUES (%s, %s, %s, 'confirmed', 'library', %s) RETURNING id""",
                (config.to_stored(self.cfg, path), series_id, f'["", null, "", "{n}", ""]', str(n)),
            ).fetchone()["id"]

    def fixed_group(self, series_id, q, origin, why):
        """Store the series' colour group, fixed."""
        with db.transaction(self.conn):
            self.conn.execute(
                "INSERT INTO series_calibration (series_id, grp, q, fixed, origin, why)"
                " VALUES (%s, 'colour', %s, 1, %s, %s)",
                (series_id, q, origin, why),
            )

    def main(self, *args):
        """Run the script's main on this site; return its exit code."""
        return calibrate_spread.main([*args, "--config", str(config_file(self.tmp_path, self.cfg))])

    def groups(self, series_id):
        """Return the series' stored calibration groups."""
        return calibrate.rows(self.conn, series_id)

    def spread(self, series_id, work, layout, share_present=lambda: True):
        """Spread the series directly (calibration_spread.calibrate_series over its files); return the result."""
        with convert.encoder(self.cfg) as enc:
            return calibration_spread.calibrate_series(
                calibration_spread.files(self.cfg, self.conn, series_id), layout, enc, work, share_present
            )


def pages(n, seed=0, page=colour, size=(96, 128)):
    return [(f"{i:03d}.jpg", jpeg(page(size=size, seed=seed * 100 + i))) for i in range(1, n + 1)]


def lossy_webp(n, seed=0, size=(96, 128)):
    return [(f"{i:03d}.webp", webp(colour(size=size, seed=seed * 100 + i))) for i in range(1, n + 1)]


# ---------------------------------------------------------------- the selection of files and units


@budget(load="pure")
def test_spread_and_share_follow_the_bulk_converter():
    assert calibration_spread.spread(46) == [0, 22, 45], "first, middle and last of 46"
    assert calibration_spread.spread(2) == [0, 1], "fewer than 3: all"
    lengths = [len(c) for c in calibration_spread.share([list(range(10)), list(range(30)), list(range(30))])]
    assert lengths == [10, 15, 15], "40 shared shortest first: a short file's shortfall goes to the others"


@budget(load="pool", seconds=20)
def test_a_page_series_is_fixed_from_3_files_spread_over_it_and_every_group_gets_a_row(site, capsys):
    series_id = site.series()
    first = site.file(series_id, 1, pages(8, seed=1))
    site.file(series_id, 2, lossy_webp(8, seed=2))  # untouched route: no AVIF page, never read (not picked)
    for n in (3, 4, 5):
        site.file(series_id, n, pages(8, seed=n))
    add_chapter(site.conn, series_id, '["", null, "", "1", ""]', "junk", published_file_id=first)  # an open conversion
    assert site.main() == 0
    rows = site.groups(series_id)
    assert (rows["colour"]["q"], rows["colour"]["fixed"], rows["colour"]["samples"]) == (60, 1, [])
    assert rows["colour"]["why"] == (
        "spread: q55 fails: mean 82.5 < 85 (24 samples); files Ch 1.cbz, Ch 3.cbz, Ch 5.cbz"
    ), "first, middle and last of the 5; the open conversion's file is listed once, as its adopted file"
    assert (rows["gray"]["q"], rows["gray"]["fixed"]) == (80, 1), "a group with no unit in the 3 files: q80, fixed"
    assert rows["gray"]["why"].startswith("spread: q80: 0 sample pages < 20")
    out = capsys.readouterr().out
    assert "series: 1; spread and written: 1; failed (run again): 0; fewer than 3 usable files: 0" in out
    assert "left out" not in out, "the unusable Ch 2 is not picked, so never read"


@budget(load="pool", seconds=20)
def test_exactly_20_units_in_the_3_files_are_probed(site):
    series_id = site.series()
    for n, count in ((1, 7), (2, 7), (3, 6)):
        site.file(series_id, n, pages(count, seed=n))
    assert site.main() == 0
    assert site.groups(series_id)["colour"]["q"] == 60, "20 sample pages fix the group by the rule, not at q80"


@budget(load="pool", seconds=20)
def test_a_series_left_with_fewer_than_3_usable_files_writes_nothing(site, capsys):
    series_id = site.series()
    site.file(series_id, 1, lossy_webp(4, seed=1))
    site.file(series_id, 2, b"not a zip archive")  # zipfile's own error, archive.UNREADABLE
    site.file(series_id, 3, lossy_webp(4, seed=3))
    assert site.main() == 0
    assert site.groups(series_id) == {}
    out = capsys.readouterr().out
    head = f"series {series_id} (S, pages): fewer than 3 usable files; nothing written"
    line = f"{head}; left out Ch 2.cbz: cannot be read"
    assert line in out, "the file that cannot be read is left out at read; 2 left: none planned, nothing written"
    assert "fewer than 3 usable files: 1" in out


@budget(load="pool", seconds=20)
def test_every_group_samples_from_the_same_3_files_picked_once(site):
    series_id = site.series()
    for n in range(1, 6):
        extra = pages(8, seed=50 + n, page=gray) if n in (2, 3, 4) else []
        site.file(series_id, n, pages(8, seed=n) + [(f"g{name}", data) for name, data in extra])
    assert site.main() == 0
    rows = site.groups(series_id)
    assert rows["colour"]["why"].endswith("files Ch 1.cbz, Ch 3.cbz, Ch 5.cbz")
    assert rows["gray"]["q"] == 80, "gray takes its pages from the 3 files only: 8 of its 24, fewer than 20"
    assert rows["gray"]["why"].startswith("spread: q80: 8 sample pages < 20")


@budget(load="pool", seconds=20)
def test_a_page_repeated_in_2_picked_files_is_probed_once_and_counted_each_time(site):
    series_id = site.series()
    shared = pages(2, seed=9)
    site.file(series_id, 1, pages(5, seed=1) + [(f"x{n}", d) for n, d in shared])
    site.file(series_id, 2, pages(7, seed=2))
    site.file(series_id, 3, pages(5, seed=3) + [(f"x{n}", d) for n, d in shared])
    fake.CALLS.clear()
    assert site.main() == 0
    row = site.groups(series_id)["colour"]
    assert (row["q"], row["why"].split(";")[0]) == (60, "spread: q55 fails: mean 82.5 < 85 (21 samples)")
    avifenc = sum(name == "avifenc" for name, _ in fake.CALLS)
    assert avifenc == 19 * 7, "19 distinct pages, each encoded at q80 and the 6 ladder steps once"


@budget(load="pool", seconds=20)
def test_no_probe_holds_2_units_of_1_page_name(site, monkeypatch):
    probe, calls = calibrate.probe, []

    def recorded(encoder, picked, work_dir):  # probe names its work files by the unit's stem
        calls.append([Path(u["path"]).stem for u in picked])
        return probe(encoder, picked, work_dir)

    monkeypatch.setattr(calibrate, "probe", recorded)
    series_id = site.series()
    for n in (1, 2, 3):
        site.file(series_id, n, pages(8, seed=n))  # every file's pages are 001 ... 008
    assert site.main() == 0
    assert site.groups(series_id)["colour"]["q"] == 60
    assert len(calls) == 3, "1 probe per picked file"
    assert all(len(set(stems)) == len(stems) for stems in calls), "no 2 units of 1 stem in 1 probe"


@budget(load="pool", seconds=20)
def test_a_stitched_file_of_lossy_webp_pages_is_usable_at_the_aspect_its_series_files_give(site):
    series_id = site.series()  # no stored aspect: square pages give 1.0, so a page 2.0 tall is 2 stitched pages
    site.file(series_id, 1, pages(8, seed=1, size=(96, 96)))
    site.file(series_id, 2, lossy_webp(6, seed=2, size=(96, 192)))
    site.file(series_id, 3, pages(8, seed=3, size=(96, 96)))
    assert site.main() == 0
    row = site.groups(series_id)["colour"]
    assert row["why"].endswith("files Ch 1.cbz, Ch 2.cbz, Ch 3.cbz"), "split, it renders: usable (unsplit: untouched)"
    assert "(28 samples)" in row["why"], "8 + 6 split in 2 + 8 units"


@budget(load="pool", seconds=20)
def test_a_re_sliced_page_file_is_planned_split_as_junk_would(site, monkeypatch):
    series_id = site.series(aspect=[1.4])
    stack = np.concatenate([np.asarray(colour(size=(96, 134), seed=50 + i)) for i in range(9)])  # 9 pages of 134
    sliced = [stack[k * 201 : (k + 1) * 201] for k in range(6)]  # 6 images of 1 1/2 pages
    site.file(series_id, 1, [(f"{k + 1:03d}.png", png(Image.fromarray(im))) for k, im in enumerate(sliced)])
    for n in (2, 3):
        site.file(series_id, n, pages(8, seed=n, size=(96, 134)))
    planned = []
    build = plan.build

    def recorded(name, measured_files, edit, layout, *, each):
        div = next((op for op in edit["ops"] if op["op"] == "divide"), None)
        planned.append((name, div is not None, None if div is None else div["pages"]))
        return build(name, measured_files, edit, layout, each=each)

    monkeypatch.setattr(plan, "build", recorded)
    assert site.main() == 0
    assert ("Ch 1.cbz", True, 9) in planned, "the re-sliced file is planned split into its 9 pages, as junk would"
    assert ("Ch 2.cbz", False, None) in planned, "a file of whole pages is planned unsplit"


@budget(load="pool", seconds=20)
def test_a_picked_strip_file_that_gives_no_unit_is_replaced_by_another(site, capsys):
    series_id = site.series(layout="strip")
    site.file(series_id, 1, [("cover.jpg", jpeg(colour(seed=7)))])  # cover pages only
    site.file(series_id, 2, pages(8, seed=2))
    site.file(series_id, 3, [("001.jpg", b"not an image")])
    site.file(series_id, 4, pages(8, seed=4))
    site.file(series_id, 5, pages(8, seed=5))
    assert site.main() == 0
    assert site.groups(series_id)["colour"]["why"].endswith("files Ch 2.cbz, Ch 4.cbz, Ch 5.cbz")
    out = capsys.readouterr().out
    assert "left out Ch 1.cbz: no AVIF page" in out
    assert "left out Ch 3.cbz: cannot be" in out


@budget(load="pool", seconds=20)
def test_a_picked_file_that_cannot_be_rendered_is_replaced_by_another(site, monkeypatch, capsys):
    series_id = site.series(layout="strip")
    for n in range(1, 5):
        site.file(series_id, n, pages(8, seed=n))
    render = image.render

    def render_or_fail(chapter_plan, x_dir, out_dir, **how):
        if chapter_plan.name == "Ch 1.cbz":
            msg = "image file is truncated"  # Pillow's: an OSError with no errno, the file's fault
            raise OSError(msg)
        return render(chapter_plan, x_dir, out_dir, **how)

    monkeypatch.setattr(image, "render", render_or_fail)
    assert site.main() == 0
    assert site.groups(series_id)["colour"]["why"].endswith("files Ch 2.cbz, Ch 3.cbz, Ch 4.cbz")
    assert "left out Ch 1.cbz: cannot be planned: image file is truncated" in capsys.readouterr().out


@budget(load="pool", seconds=20)
def test_a_machine_error_on_a_file_fails_its_series_and_the_run_goes_on(site, monkeypatch, capsys):
    denied, fine = site.series("Denied", layout="strip"), site.series("Fine", layout="strip")
    for series_id in (denied, fine):
        for n in (1, 2, 3):
            site.file(series_id, n, pages(8, seed=series_id * 10 + n))
    render = image.render

    def render_or_deny(chapter_plan, x_dir, out_dir, **how):
        if f"s{denied}" in Path(x_dir).parts:
            msg = "scratch denied"
            raise OSError(errno.EACCES, msg)
        return render(chapter_plan, x_dir, out_dir, **how)

    monkeypatch.setattr(image, "render", render_or_deny)
    assert site.main() == 0
    assert site.groups(denied) == {}, "an errno is the machine's: nothing written, not a file left out"
    assert site.groups(fine)["colour"]["fixed"] == 1
    out = capsys.readouterr().out
    assert f"series {denied} (Denied, strip): failed, nothing written:" in out
    assert "failed (run again): 1" in out


@budget(load="pool", seconds=20)
def test_a_series_of_2_files_is_not_due_and_listed_writes_nothing(site, capsys):
    series_id = site.series(layout="strip")
    site.file(series_id, 1, pages(8, seed=1))
    site.file(series_id, 2, pages(8, seed=2))
    assert site.main() == 0
    assert f"series {series_id}" not in capsys.readouterr().out, "2 files: not due, not taken by the default run"
    assert site.main("--series", str(series_id)) == 0
    assert site.groups(series_id) == {}, "fewer than 3 files: no q80 from 1 or 2 files"
    assert f"series {series_id} (S, strip): fewer than 3 usable files; nothing written" in capsys.readouterr().out


@budget(load="pool", seconds=20)
def test_2_groups_of_20_or_more_are_probed_in_1_call_per_file(site, monkeypatch):
    probe, calls = calibrate.probe, []

    def recorded(encoder, picked, work_dir):
        calls.append(len(picked))
        return probe(encoder, picked, work_dir)

    monkeypatch.setattr(calibrate, "probe", recorded)
    series_id = site.series()
    for n in (1, 2, 3):
        mixed = pages(7, seed=n) + [(f"g{name}", data) for name, data in pages(7, seed=50 + n, page=gray)]
        site.file(series_id, n, mixed)
    assert site.main() == 0
    rows = site.groups(series_id)
    assert (rows["gray"]["q"], rows["colour"]["q"]) == (60, 60), "21 units each: both probed"
    assert calls == [14, 14, 14], "1 probe per picked file, both groups' units in it"


@budget(load="pool", seconds=20)
def test_the_default_run_leaves_a_calibrated_series_and_series_refixes_it_but_a_record_group(site):
    done, own, record = site.series("Done"), site.series("Own"), site.series("Record")
    for series_id in (done, own, record):
        for n in (1, 2, 3):
            site.file(series_id, n, pages(8, seed=series_id * 10 + n))
    site.fixed_group(done, 70, "computed", "spread: kept")
    site.fixed_group(own, 75, "computed", "q70 fails: ...")
    site.fixed_group(record, 65, "record", "record: q60 fails")
    assert site.main() == 0
    assert site.groups(done)["colour"]["why"] == "spread: kept", "a fixed group: not due"
    assert site.groups(own)["colour"]["q"] == 75, "a group fixed by sampling: not due, left as it is"
    assert "gray" not in site.groups(record), "a record's group: not due"
    assert site.main("--series", str(own), str(record)) == 0
    assert site.groups(own)["colour"]["q"] == 60, "listed: own-chapter sampling's q is replaced"
    kept = site.groups(record)["colour"]
    assert (kept["q"], kept["origin"], kept["why"]) == (65, "record", "record: q60 fails"), "a record's group stands"
    assert site.groups(record)["gray"]["why"].startswith("spread: q80")


@budget(load="pool", seconds=20)
def test_a_share_error_or_a_second_encode_error_writes_nothing_for_its_series_and_the_run_goes_on(
    site, monkeypatch, capsys
):
    dropped, failing, fine = site.series("Dropped"), site.series("Failing"), site.series("Fine")
    for series_id in (dropped, failing, fine):
        for n in (1, 2, 3, 4):  # Failing: its 2nd pick fails too
            site.file(series_id, n, pages(8, seed=series_id * 10 + n))
    measure, probe = images.measure_pages, calibrate.probe

    def measure_or_drop(cbz, *args, **kwargs):
        if Path(cbz).parent.name == f"S{dropped}":
            raise OSError(errno.EIO, "share gone")
        return measure(cbz, *args, **kwargs)

    def probe_or_fail(encoder, picked, work_dir):
        if f"s{failing}" in Path(work_dir).parts:
            raise tools.ToolError(1, ["avifenc"], "", "broken")
        return probe(encoder, picked, work_dir)

    monkeypatch.setattr(images, "measure_pages", measure_or_drop)
    monkeypatch.setattr(calibrate, "probe", probe_or_fail)
    assert site.main() == 0
    assert site.groups(dropped) == {}
    assert site.groups(failing) == {}
    assert site.groups(fine)["colour"]["q"] == 60
    out = capsys.readouterr().out
    assert f"series {dropped} (Dropped, pages): failed, nothing written: share" in out
    assert f"series {failing} (Failing, pages): failed, nothing written:" in out, "a 2nd tool error: the tool's"


@budget(load="pool", seconds=20)
def test_a_dry_run_writes_nothing_and_series_narrows_the_run(site, capsys):
    one, other = site.series("One"), site.series("Other")
    for series_id in (one, other):
        for n in (1, 2, 3):
            site.file(series_id, n, pages(8, seed=series_id * 10 + n))
    assert site.main("--dry-run", "--series", str(one)) == 0
    assert site.groups(one) == {}
    out = capsys.readouterr().out
    assert f"series {one} (One, pages): gray q80" in out
    assert "colour q60 (q55 fails" in out
    assert f"series {other}" not in out
    assert "series: 1; spread (dry run: nothing written): 1" in out


@budget(load="pool")
def test_a_new_series_is_taken_once_admitted_and_a_listed_one_not_taken_is_named(site, capsys):
    admitted, waiting = site.series("Admitted", origin="new"), site.series("Waiting", origin="new")
    with db.transaction(site.conn):
        site.conn.execute("UPDATE series SET admitted_at = NULL WHERE id = %s", (waiting,))
    for series_id in (admitted, waiting):
        for n in (1, 2, 3):
            site.file(series_id, n, pages(8, seed=series_id * 10 + n))
    assert site.main() == 0
    assert site.groups(admitted)["colour"]["fixed"] == 1, "a fresh admitted new series is spread"
    assert site.groups(waiting) == {}, "a new series not admitted is not"
    assert site.main("--series", str(waiting)) == 0
    assert f"series {waiting}: {calibrate_spread.NOT_TAKEN}" in capsys.readouterr().out


@budget(load="pool")
def test_a_failed_preflight_check_exits_4_before_anything(site, tmp_path):
    want = (
        preflight.SHARE_FOLDERS_PRESENT,
        preflight.IMAGE_TOOLS,
        preflight.MachineCheck("scorer settings", preflight.HARD, preflight.scorer_settings),
        preflight.SCRATCH_SPACE,
        preflight.LONG_PATHS,
    )
    assert want == calibrate_spread.CHECKS
    series_id = site.series()
    site.file(series_id, 1, pages(8, seed=1))
    # Trigger a real preflight check (SHARE_FOLDERS_PRESENT) without overwriting CHECKS.
    site.cfg["paths"]["downloads"] = str(tmp_path / "missing-downloads-share")
    assert site.main() == 4
    assert site.groups(series_id) == {}


@budget(load="pool")
def test_a_part_running_exits_3_and_a_scorer_that_does_not_load_exits_1_before_any_read(site, monkeypatch):
    series_id = site.series()
    site.file(series_id, 1, pages(8, seed=1))
    with running(site.cfg, "process"):
        assert site.main() == 3
    read = []
    monkeypatch.setattr(images, "measure_pages", lambda *a, **_k: read.append(a) or [])

    def no_gpu(_kind, _path, _gpu, _threads):
        msg = "no GPU"
        raise vship.VshipError(msg)

    monkeypatch.setattr(convert, "loaded_scorer", no_gpu)
    assert site.main() == 1
    assert read == [], "nothing read"
    assert site.groups(series_id) == {}


@budget(load="pool")
def test_calibrate_probe_writes_ref_png_once_per_sample_across_all_7_qualities(site, tmp_path, monkeypatch):
    """calibrate.probe writes each sample's ref/gray PNG once across all 7 qualities (including jpeg_feed=True)."""
    colour_page = tmp_path / "001.png"
    gray_page = tmp_path / "002.png"
    jpeg_page = tmp_path / "003.jpg"
    colour_page.write_bytes(png(colour(seed=1)))
    gray_page.write_bytes(png(gray(seed=2)))
    jpeg_page.write_bytes(jpeg(colour(seed=3)))
    picked: list[calibrate.Unit] = [
        {
            "path": colour_page,
            "sha1": "s1",
            "class": images.COLOUR,
            "yuv": "444",
            "fmt": images.PNG,
            "jpeg_feed": False,
            "rendered": False,
        },
        {
            "path": gray_page,
            "sha1": "s2",
            "class": images.GRAY,
            "yuv": "400",
            "fmt": images.PNG,
            "jpeg_feed": False,
            "rendered": False,
        },
        {
            "path": jpeg_page,
            "sha1": "s3",
            "class": images.COLOUR,
            "yuv": "420",
            "fmt": images.JPEG,
            "jpeg_feed": True,
            "rendered": False,
        },
    ]
    saved = []
    real_save = images.save_png

    def spy_save(im, path):
        saved.append(Path(path).name)
        return real_save(im, path)

    refs_seen: dict[str, set[bytes]] = {}

    def checking_score(ref, dec):
        refs_seen.setdefault(ref.name, set()).add(ref.read_bytes())
        return by_quality(ref, dec)

    fake.SCORE[0] = checking_score
    monkeypatch.setattr(images, "save_png", spy_save)
    work_dir = tmp_path / "probe"
    with convert.encoder(site.cfg) as enc:
        scores = calibrate.probe(enc, picked, work_dir)
    assert sorted(saved) == ["001.ref.png", "002.gray.png", "003.ref.png"], (
        "1 reference PNG per sample across all 7 qualities"
    )
    assert {name: len(blobs) for name, blobs in refs_seen.items()} == {
        "001.ref.png": 1,
        "002.gray.png": 1,
        "003.ref.png": 1,
    }, "identical reference PNG bytes scored across every quality"
    # Compare reused ref bytes against an uncached encode_page for both gray and jpeg_feed=True colour
    tool_paths = {name: str(tmp_path / name) for name in tools.NAMES}
    for u, ref_name in ((picked[1], "002.gray.png"), (picked[2], "003.ref.png")):
        uncached_dir = tmp_path / f"uncached-{u['sha1']}"
        uncached_dir.mkdir()
        got = image.encode_page(
            (
                {
                    "src": str(u["path"]),
                    "out": str(uncached_dir / f"{u['path'].stem}.avif"),
                    "tmp": str(uncached_dir),
                    "fmt": u["fmt"],
                    "cls": u["class"],
                    "yuv": u["yuv"],
                    "jpeg_feed": u["jpeg_feed"],
                    "q": calibrate.CEILING,
                    "retry_q": None,
                    "tools": tool_paths,
                },
                calibrate.CEILING,
                False,
            )
        )
        assert refs_seen[ref_name] == {Path(got["ref"]).read_bytes()}, "shared ref PNG matches uncached encode_page"
        assert scores[u["sha1"]][str(calibrate.CEILING)][1] == got["bytes_out"], "AVIF bytes match uncached encode_page"
    want_qs = {str(q) for q in (calibrate.CEILING, *calibrate.LADDER)}
    for sha in ("s1", "s2", "s3"):
        assert set(scores[sha]) == want_qs
    assert not (work_dir / "ref").exists(), "shared ref folder cleaned up after probe"


# ---------------------------------------------------------------- the spread's file list, rule and left-out files


@budget(load="pure")
def test_a_series_is_due_with_no_fixed_group_no_samples_and_3_files():
    def group(fixed, samples) -> calibrate.Group:
        return {"q": 80, "fixed": fixed, "origin": "computed", "why": "", "samples": samples}

    sample: calibrate.Sample = {"sha1": "a", "rendered": False, "bytes_in": 1, "scores": {}, "chapter_id": 1}
    assert calibration_spread.due({}, 3), "nothing stored, 3 files"
    assert calibration_spread.due({"colour": group(0, [])}, 3), "an open group with no samples"
    assert not calibration_spread.due({}, 2), "2 files"
    assert not calibration_spread.due({"colour": group(1, [])}, 3), "a fixed group"
    assert not calibration_spread.due({"colour": group(0, [sample])}, 3), "samples stored"


@budget(load="db")
def test_the_file_list_leaves_out_a_path_this_machine_cannot_open(site, monkeypatch):
    series_id = site.series()
    for n in (1, 2, 3):
        site.file(series_id, n, pages(1, seed=n))
    add_chapter(site.conn, series_id, '["", null, "", "4", ""]', "junk", download_path="downloads/S/Ch 4?.cbz")
    monkeypatch.setattr(workflow, "_is_windows", lambda: True)
    names = [f.name for f in calibration_spread.files(site.cfg, site.conn, series_id)]
    assert names == ["Ch 1.cbz", "Ch 2.cbz", "Ch 3.cbz"], "a name Windows cannot open is not in Windows' list"
    monkeypatch.setattr(workflow, "_is_windows", lambda: False)
    assert len(calibration_spread.files(site.cfg, site.conn, series_id)) == 4, "Linux opens it"


@budget(load="pool", seconds=20)
def test_a_picked_file_an_encode_tool_fails_on_is_left_out_and_the_next_pick_used(site, monkeypatch, capsys):
    series_id = site.series()  # 24 units: probed
    for n in range(1, 5):
        site.file(series_id, n, pages(8, seed=n))
    probe = calibrate.probe

    def probe_or_fail(encoder, picked, work_dir):
        if Path(work_dir).name == "f0-probe":  # Ch 1's probe
            raise tools.ToolError(1, ["avifenc"], "", "broken page")
        return probe(encoder, picked, work_dir)

    monkeypatch.setattr(calibrate, "probe", probe_or_fail)
    assert site.main() == 0
    assert site.groups(series_id)["colour"]["why"].endswith("files Ch 2.cbz, Ch 3.cbz, Ch 4.cbz")
    assert "left out Ch 1.cbz: encode failed" in capsys.readouterr().out


@budget(load="pool", seconds=20)
def test_a_missing_file_is_left_out_while_the_share_is_mounted_else_the_share_is_unreachable(site, tmp_path):
    series_id = site.series(layout="strip")
    for n in range(1, 5):
        site.file(series_id, n, pages(8, seed=n))
    missing = config.abs_path(site.cfg["paths"]["library"]) / f"S{series_id}" / "Ch 1.cbz"
    missing.unlink()
    layout = plan.SeriesLayout("strip", None)
    result = site.spread(series_id, tmp_path / "mounted", layout)
    assert result.picked == ["Ch 2.cbz", "Ch 3.cbz", "Ch 4.cbz"]
    assert calibration_spread.Bad("Ch 1.cbz", "missing") in result.left_out
    with pytest.raises(workflow.Unreachable, match="share"):
        site.spread(series_id, tmp_path / "unmounted", layout, share_present=lambda: False)


@budget(load="pool", seconds=20)
def test_a_file_left_out_after_it_was_read_has_its_folder_removed_at_once(site, tmp_path):
    series_id = site.series(layout="strip")
    site.file(series_id, 1, [("cover.jpg", jpeg(colour(seed=7)))])  # reads, then gives no unit
    for n in range(2, 5):
        site.file(series_id, n, pages(8, seed=n))
    result = site.spread(series_id, tmp_path / "w", plan.SeriesLayout("strip", None))
    assert result.picked == ["Ch 2.cbz", "Ch 3.cbz", "Ch 4.cbz"]
    assert calibration_spread.Bad("Ch 1.cbz", "no AVIF page") in result.left_out
    assert not (tmp_path / "w" / "f0").exists(), "a left-out file's folder is removed at once"
    assert (tmp_path / "w" / "f1").exists(), "a picked file's stays until the caller removes the work folder"


@budget(load="pool", seconds=20)
def test_a_dropped_share_on_windows_is_unreachable_without_asking_whether_it_is_mounted(site, tmp_path, monkeypatch):
    series_id = site.series(layout="strip")
    for n in (1, 2, 3):
        site.file(series_id, n, pages(8, seed=n))
    extract = convert_pages.extract_members

    def dropped(cbz, x_dir):
        if Path(cbz).name == "Ch 1.cbz":
            e = WinFileNotFoundError(errno.ENOENT, "share gone", str(cbz))
            e.winerror = next(iter(errors.SHARE_WINERRORS))
            raise e
        return extract(cbz, x_dir)

    monkeypatch.setattr(convert_pages, "extract_members", dropped)
    with pytest.raises(workflow.Unreachable, match="share"):
        site.spread(series_id, tmp_path / "w", plan.SeriesLayout("strip", None), share_present=lambda: True)


@budget(load="pool", seconds=20)
def test_a_page_series_with_no_stored_aspect_plans_its_picks_at_the_aspect_of_the_3_that_read(site, tmp_path):
    series_id = site.series()  # no stored aspect
    site.file(series_id, 1, b"not a zip archive")
    site.file(series_id, 2, pages(8, seed=2, size=(96, 96)))
    site.file(series_id, 3, lossy_webp(6, seed=3, size=(96, 192)))  # 2 stitched square pages each
    site.file(series_id, 4, pages(8, seed=4, size=(96, 96)))
    site.file(series_id, 5, b"not a zip archive")
    result = site.spread(series_id, tmp_path / "w", plan.SeriesLayout("pages", None))
    assert result.picked == ["Ch 2.cbz", "Ch 3.cbz", "Ch 4.cbz"], (
        "Ch 3, read first beside 2 broken files, is planned only once 3 files read: split at their square aspect, it"
        " renders and gives units (planned alone it would be untouched lossy WebP and left out)"
    )


@budget(load="pool", seconds=20)
def test_a_page_series_with_a_stored_aspect_reads_only_its_picked_files_each_once(site, tmp_path, monkeypatch):
    series_id = site.series(aspect=[1.33])
    for n in range(1, 6):
        site.file(series_id, n, pages(8, seed=n))
    extract, measure, read, measured = convert_pages.extract_members, images.measure_pages, [], []

    def recorded_extract(cbz, x_dir):
        read.append(Path(cbz).name)
        return extract(cbz, x_dir)

    def recorded_measure(cbz, *args, **kwargs):
        measured.append(kwargs.get("members") is not None)
        return measure(cbz, *args, **kwargs)

    monkeypatch.setattr(convert_pages, "extract_members", recorded_extract)
    monkeypatch.setattr(images, "measure_pages", recorded_measure)
    result = site.spread(series_id, tmp_path / "w", plan.SeriesLayout("pages", [1.33]))
    assert result.picked == ["Ch 1.cbz", "Ch 3.cbz", "Ch 5.cbz"]
    assert sorted(read) == ["Ch 1.cbz", "Ch 3.cbz", "Ch 5.cbz"], "only the picked files, each opened once"
    assert measured == [True, True, True], "measured from the members read, not a 2nd open"


@budget(load="pool")
@pytest.mark.parametrize(("key", "value"), [("gpu", -1), ("score_threads", 0)])
def test_invalid_scorer_settings_exit_4_before_locking_or_reading(site, monkeypatch, key, value):
    site.cfg["convert"][key] = value
    called = []
    monkeypatch.setattr(convert, "encoder", lambda _cfg: called.append("encoder"))
    assert site.main() == 4
    assert called == []
