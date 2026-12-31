"""Source review's samples (SPEC "Source review", Samples), and the review run on a Windows share root."""

import io
import os
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image

from manga_pipeline import config, edit, intake, process, source_sample, validation
from manga_pipeline.junk import ocr

from tests import pages as fx
from tests.builders import settle
from tests.source_world import FILES, SOURCE, candidate, link, main, make_world, pages, zipped
from tests.timing import budget
from tests.world import credit_page, decide_junk


@pytest.fixture
def world(tmp_path, monkeypatch):
    monkeypatch.setattr(ocr, "text", lambda _im, _device, _model_dir: "")
    return make_world(tmp_path, monkeypatch)


def offered(w, images_of, numbers=range(1, FILES + 1), names=None):
    """Add the candidate manga; set the pages its reader serves: images_of(n) for each chapter n.

    Returns (manga id, {number: chapter id}).
    """
    manga, chapters = candidate(w, numbers, names=names)
    for n, chapter_id in chapters.items():
        w.suwayomi.set_pages(chapter_id, images_of(n))
    return manga, chapters


def sample(w, capsys, manga, *more):
    return main(w, capsys, "source", "sample", "1", str(manga), *more)


def file_line(lines, file_id):
    return next(line for line in lines if line.startswith(f"file {file_id} "))


def scratch(w):
    return config.abs_path(w.cfg["paths"]["scratch"]) / source_sample.FOLDER


def downloads(w):
    return sorted(p for p in w.mangas.rglob("*") if p.is_file())


@budget(load="db", seconds=4)
def test_a_wider_copy_would_replace_its_files_and_the_sample_touches_no_download(world, capsys):
    manga, _ = offered(world, lambda n: pages(24, seed=str(n)))
    stale = scratch(world) / "1-7" / "3.cbz"  # left by a killed run
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"PK")
    before = downloads(world)
    ran = sample(world, capsys, manga)
    assert ran.code == 0, ran
    for file_id in (3, 4, 5):
        assert file_line(ran.lines, file_id).endswith(": better: would replace"), ran.lines
    assert "  candidate: pages 3, width 24, strip length 4500," in "\n".join(ran.lines)
    assert ran.lines[-1].startswith("junk counts only what the series' stored decisions remove: a lower bound")
    assert [w[0] for w in world.suwayomi.writes].count("chapter_pages") == 3, "pages come through the reader API"
    assert not [w for w in world.suwayomi.writes if w[0] in ("enqueue", "start_downloader", "set_in_library")]
    assert downloads(world) == before, "nothing is written under mangas/"
    assert list(scratch(world).iterdir()) == [], "a killed run's files are emptied and the sample's folder is gone"
    assert world.rows("SELECT count(*) FROM junk_scan") == [(0,)], "a sample is stored nowhere"
    assert world.rows("SELECT count(*) FROM junk_seen") == [(0,)]


@pytest.mark.real_art
@budget(load="db", seconds=4)
@pytest.mark.parametrize(
    ("drawn", "want"),
    [(5, ": better: would replace"), (6, ": not the same chapter: a person decides (art match ")],
    ids=["same-art", "another-chapter"],
)
def test_a_copy_is_compared_by_its_art(world, capsys, drawn, want):
    (world.library / "Alpha" / "Ch.5.cbz").write_bytes(zipped(fx.art_pages(5, (200, 480, 720))))
    manga, _ = offered(world, lambda _n: fx.art_pages(drawn, (240, 480, 720), width=200))
    ran = sample(world, capsys, manga, "--chapters", "1")
    assert ran.code == 0, ran
    assert want in file_line(ran.lines, 5), ran.lines


@budget(load="db", seconds=4)
def test_a_recompressed_copy_is_a_duplicate(world, capsys):
    world.rows(
        "UPDATE published_file SET pages_in = 3, reshaped = 0, median_page_width = 16, strip_length = 4500, bpp = 50"
        " RETURNING id"
    )
    manga, _ = offered(world, lambda n: pages(16, seed=str(n)))
    ran = sample(world, capsys, manga, "--chapters", "1")
    assert ran.code == 0, ran
    assert "file 5 #5 / chapter" in ran.lines[1]
    assert ": duplicate: would be dropped (bits per pixel " in ran.lines[1], ran.lines
    assert ran.lines[3] == "  published: pages 3, width 16, strip length 4500, bits per pixel 50.00, junk 0, rating 1"


@budget(load="db", seconds=4)
def test_an_uncensored_copy_is_better_by_its_rating(world, capsys):
    manga, _ = offered(world, lambda n: pages(16, seed=str(n)), names={5: "Chapter 5 [R18]"})
    ran = sample(world, capsys, manga)
    assert ran.code == 0, ran
    assert file_line(ran.lines, 5).endswith(": better: would replace"), "a higher edition rating wins"
    assert file_line(ran.lines, 4).endswith(
        ": duplicate: would be dropped (no better in width, bits per pixel or junk)"
    ), "the same rating and measures"


@budget(load="db", seconds=4)
def test_the_units_junk_would_offer_are_listed_and_the_junk_called_a_lower_bound(world, capsys):
    manga, _ = offered(world, lambda n: [*pages(16, n=2, seed=str(n)), credit_page()])
    ran = sample(world, capsys, manga, "--chapters", "1")
    assert ran.code == 0, ran
    assert any(line.startswith("  for review: signature (") for line in ran.lines), ran.lines
    assert "a lower bound" in ran.lines[-1]
    assert world.rows("SELECT count(*) FROM scan") == [(0,)], "nothing offered is stored"
    assert world.rows("SELECT count(*) FROM decision") == [(0,)], "nothing offered is stored"


@budget(load="db", seconds=4)
def test_a_rotated_page_and_a_file_with_no_match_are_left_out(world, capsys):
    def rotated(n):
        out = pages(24, seed=str(n))
        if n == 5:
            exif = Image.Exif()
            exif[0x0112] = 6
            data = io.BytesIO()
            Image.new("RGB", (24, 36), "gray").save(data, "JPEG", exif=exif)
            out[1] = data.getvalue()
        return out

    manga, _ = offered(world, rotated)
    world.suwayomi.add_chapter(manga, "Chapter 4", scanlator=SOURCE)  # 2 rows under 1 scanlator: ambiguous
    ran = sample(world, capsys, manga)
    assert ran.code == 0, ran
    assert file_line(ran.lines, 3).endswith(": better: would replace")
    assert file_line(ran.lines, 4) == "file 4 #4: no match on the manga: left out"
    assert file_line(ran.lines, 5).endswith("has EXIF orientation 6 (not upright): left out"), ran.lines


@budget(load="db", seconds=4)
def test_sample_picks_dominant_scanlator_on_multi_scanlator_manga(world, capsys):
    """A candidate manga with multiple scanlators samples the dominant scanlator rather than leaving files out."""
    manga, chapters = offered(world, lambda n: pages(24, seed=str(n)))
    for n in (3, 4, 5):
        other_id = world.suwayomi.add_chapter(manga, f"Chapter {n}", scanlator="MinorGroup")
        world.suwayomi.chapter_rows[other_id]["sourceOrder"] = -n  # earlier than SOURCE in sourceOrder
        world.suwayomi.set_pages(other_id, pages(12, seed=f"minor-{n}"))  # narrower: would be duplicate if picked
    ran = sample(world, capsys, manga)
    assert ran.code == 0, ran
    for file_id in (3, 4, 5):
        line = file_line(ran.lines, file_id)
        assert f"/ chapter {chapters[file_id]} " in line, line
        assert line.endswith(": better: would replace"), line


@budget(load="db", seconds=4)
def test_the_sample_folder_is_gone_after_a_failure(world, capsys, monkeypatch):
    manga, _ = offered(world, lambda n: pages(24, seed=str(n)))

    def broken(*_args, **_kwargs):
        msg = "validation broke"
        raise RuntimeError(msg)

    monkeypatch.setattr(validation, "check", broken)
    assert sample(world, capsys, manga).code == 1
    assert list(scratch(world).iterdir()) == [], "the sample's folder is deleted after a failure"


@budget(load="db", seconds=5)
def test_a_copy_with_2_extra_credit_pages_gets_the_outcome_a_download_of_it_gets(world, capsys):
    padded = [*pages(16, seed="5"), credit_page("a"), credit_page("b")]
    manga, chapters = offered(world, lambda _n: padded)
    ran = sample(world, capsys, manga, "--chapters", "1")
    assert ran.code == 0, ran
    assert ": not the same chapter: a person decides (pages_in after junk 5 against 3)" in ran.lines[1], ran.lines
    link(world, manga)
    world.suwayomi.manga_rows[manga]["inLibrary"] = True
    downloaded = world.suwayomi.path(chapters[5])  # the same chapter, downloaded
    downloaded.parent.mkdir(parents=True)
    downloaded.write_bytes(zipped(padded))
    settle(downloaded)
    world.suwayomi.chapter_rows[chapters[5]]["isDownloaded"] = True
    for part in (intake, intake, process):
        world.run(part)
    decide_junk(world.cfg, "keep")  # the sample's junk is what stored decisions remove: none here
    world.run(process)
    ((status, reason),) = world.rows("SELECT status, last_error FROM chapter WHERE kind = 'download'")
    assert status == "needs_human"
    assert "not the same chapter" in reason
    assert reason.endswith("pages_in after junk 5 against 3"), "the same rule, the same measures"


def candidate_pages(lines, file_id):
    """Return the page count the candidate row of 1 file's sample prints."""
    start = lines.index(file_line(lines, file_id)) + 1
    row = next(line for line in lines[start:] if line.startswith("  candidate: "))
    return int(row.removeprefix("  candidate: pages ").split()[0].rstrip(","))


def notes_of(lines, file_id):
    """Return the note lines of 1 file's sample."""
    start = lines.index(file_line(lines, file_id)) + 1
    end = next((i for i in range(start, len(lines)) if not lines[i].startswith("  ")), len(lines))
    return [line for line in lines[start:end] if line.startswith("  note: ")]


@budget(load="db", seconds=5)
def test_a_copy_whose_pages_are_cut_in_2_is_noted_and_judged_on_the_pages_its_junk_edit_makes(world, capsys):
    """Pages served as other images are noted and judged on their 4 pages; whole ones are not noted.

    A page and its sliver (MangaK 162343: every 1,602 px page as 1,500 + 102) slice repair joins; 2 equal halves are a
    re-sliced chapter; 2 pages stacked in 1 image a stitched one, cut at the series' page aspect.
    """
    cuts = {5: (225, 240), 4: (120, 240)}  # chapter: the rows each page is cut at

    def served(n):
        whole = [fx.manga_page((160, 240), seed=n * 10 + i, noise=4) for i in range(4)]
        if n == 2:
            return [fx.png(fx.stack(*whole[k : k + 2])) for k in (0, 2)]
        if n not in cuts:
            return [fx.png(im) for im in whole]
        cut, h = cuts[n]
        return [fx.png(im.crop(box)) for im in whole for box in ((0, 0, 160, cut), (0, cut, 160, h))]

    world.rows(  # each file as the pipeline publishes one: 4 pages served whole, no junk
        """UPDATE published_file SET origin = 'pipeline', pages_in = 4, reshaped = 0, junk = 0, median_page_width = 160,
            strip_length = 6000 RETURNING id"""
    )
    world.rows("UPDATE series_conversion SET page_aspect = '[1.5]' WHERE series_id = 1 RETURNING series_id")
    manga, _ = offered(world, served)
    ran = sample(world, capsys, manga, "--chapters", "4")
    assert ran.code == 0, ran
    assert notes_of(ran.lines, 5) == [
        "  note: cut pages: 4 of 8 pages are the rest of the page before (convert joins them)"
    ], ran.lines
    assert notes_of(ran.lines, 4) == [
        "  note: re-sliced pages: its 8 images are 4 pages sliced at other heights (convert cuts them back)"
    ], ran.lines
    assert notes_of(ran.lines, 3) == [], "a whole copy is not noted"
    assert notes_of(ran.lines, 2) == [
        "  note: stitched pages: its 2 images hold whole pages joined (convert cuts them apart)"
    ], ran.lines
    for file_id in (2, 3, 4, 5):
        assert "not the same chapter" not in file_line(ran.lines, file_id), ran.lines
        assert candidate_pages(ran.lines, file_id) == 4, (
            "SPEC 'Library copies': a page count is of the pages the junk edit makes of the images"
        )


@budget(load="db", seconds=4)
def test_source_sample_compares_a_bulk_file_as_measured_and_a_pipeline_file_after_its_junk(world, capsys):
    world.rows(  # file 5 as the pipeline publishes one: an original of 5 pages, 2 of them junk its download lost
        "UPDATE published_file SET origin = 'pipeline', pages_in = 5, reshaped = 0, median_page_width = 16,"
        " strip_length = 7500, junk = 2 WHERE id = 5 RETURNING id"
    )
    padded = [*pages(16, seed="4"), credit_page("a"), credit_page("b")]
    manga, _ = offered(world, lambda n: padded if n == 4 else pages(16, seed=str(n)))
    ran = sample(world, capsys, manga, "--chapters", "2")
    assert ran.code == 0, ran
    assert file_line(ran.lines, 4).endswith(
        "not the same chapter: a person decides (pages_in after junk 5 against 3)"
    ), "the bulk file's 3 pages as measured, against the sample's 5 after its junk (none known)"
    assert file_line(ran.lines, 5).endswith(": better: would replace"), (
        "3 pages against the original's 5 less its 2 of junk: the same chapter, and less junk removed"
    )


# ---------------------------------------------------------------- a Windows share root (SPEC "Source review")


@pytest.fixture
def mapped_drive(world):
    """Map a free drive letter onto the world's share (subst: no admin rights), as a mapped drive gives one.

    The letter is unmapped after the test. A letter another test's worker took meanwhile makes subst fail: the next one
    is tried.
    """
    subst = Path(os.environ["SYSTEMROOT"]) / "System32" / "subst.exe"
    for letter in "ZYXWVUTSRQPONMLKJIH":
        drive = f"{letter}:"
        taken = Path(f"{drive}\\").exists()
        if not taken and subprocess.run([subst, drive, world.share], capture_output=True, check=False).returncode == 0:
            break
    else:
        pytest.fail("no free drive letter to map the share onto")
    yield drive
    subprocess.run([subst, drive, "/D"], capture_output=True, check=True)


def windows_roots(cfg, share, base):
    r"""Return cfg with every share root pointing at base instead of the folder share, written with backslashes.

    base: a loopback administrative share (\\localhost\C$\...) or a mapped drive (Z:), as another Windows machine
    writes the root.
    """
    paths = dict(cfg["paths"])
    for root in config.SHARE_ROOTS:
        paths[root] = base + "\\" + str(Path(paths[root]).resolve().relative_to(share.resolve()))
    return {**cfg, "paths": paths}


@pytest.mark.skipif(sys.platform != "win32", reason="a Windows share root")
@budget(load="db", seconds=6)
@pytest.mark.parametrize("form", ["unc", "drive"])
def test_measure_and_sample_read_the_library_under_a_windows_share_root(world, capsys, request, form):
    share = world.share.resolve()
    unc = f"\\\\localhost\\{share.drive[0]}$\\{str(share)[3:]}"
    base = unc if form == "unc" else request.getfixturevalue("mapped_drive")
    cfg = windows_roots(world.cfg, world.share, base)
    assert cfg["paths"]["library"].startswith(base + "\\")
    assert Path(cfg["paths"]["library"]).is_dir(), "the root reaches the share's library folder"
    ran = main(world, capsys, "source", "measure", "1", cfg=cfg)
    assert ran.code == 0, ran
    files = [line for line in ran.lines if line.startswith("file ")]
    assert len([line for line in files if "width 16, bits per pixel -," in line]) == FILES, "read under the root"
    manga, _ = offered(world, lambda n: pages(24, seed=str(n)))
    ran = main(world, capsys, "source", "sample", "1", str(manga), "--chapters", "1", cfg=cfg)
    assert ran.code == 0, ran
    assert file_line(ran.lines, 5).endswith(": better: would replace")
    assert "  published: pages 3, width 16," in ran.lines[3], "the library file read under the root"


@budget(load="db", seconds=4)
def test_strip_sample_uses_strip_junk_width_not_median_width(world, monkeypatch, capsys):
    """Computes sampled strip junk with strip.junk_width (mode 1000) rather than all-page median width (900)."""
    world.rows("UPDATE series_conversion SET layout = 'strip' WHERE series_id = 1 RETURNING series_id")

    def mixed_pages(seed):
        out = []
        for i, (width, height) in enumerate([(600, 900), (800, 1200), (1000, 1500), (1000, 1500)]):
            buf = io.BytesIO()
            Image.new("RGB", (width, height), (30 + i * 40 + int(seed), 80, 180)).save(buf, "PNG")
            out.append(buf.getvalue())
        return out

    manga, _ = offered(world, mixed_pages)
    ch_edit: edit.Edit = {
        "version": 1,
        "ops": [
            {
                "op": "remove_rows",
                "page": 3,
                "rows": [0, 100],
                "cause": {"kind": "unit", "unit": 1, "decision": 1, "rule": None},
            }
        ],
    }
    monkeypatch.setattr(source_sample, "_junk", lambda _s, _p, _m: source_sample.SampleJunk(ch_edit, None, ()))
    ran = sample(world, capsys, manga, "--chapters", "1")
    assert ran.code == 0, ran
    cand_line = next(line for line in ran.lines if line.startswith("  candidate: "))
    assert "width 900," in cand_line, "candidate width stays median_page_width (900)"
    assert "junk 100," in cand_line, (
        "sampled strip junk scales removed rows by page width (1000 -> 100), not median width (900 -> 111.1)"
    )
