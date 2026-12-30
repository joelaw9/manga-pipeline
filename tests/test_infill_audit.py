"""Tests for `manga_pipeline/junk/infill_audit.py` (SPEC "Conversion", Blanks: an infill's audit pictures)."""

import errno
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from manga_pipeline import config, db
from manga_pipeline.junk import infill_audit

from tests.builders import add_chapter, add_series, site_cfg
from tests.infill_audits import FIRST_UNIT_NO, answer, infill, rel, save_dossier, written
from tests.timing import budget


@pytest.fixture
def cfg(tmp_path):
    return site_cfg(tmp_path)


@pytest.fixture
def conn(cfg):
    with closing(db.connect(cfg)) as conn:
        yield conn


@pytest.fixture
def chapter_id(conn):
    return add_chapter(conn, add_series(conn, "S"), '["", null, "", "1", ""]', stage="convert")


def pair(value=0):
    im = Image.new("RGB", (4, 4), (value, value, value))
    return infill_audit.Pair(im, im)


@budget(load="pure")
@pytest.mark.parametrize(
    ("box", "crop"),
    [
        ((300, 400, 340, 420), (140, 240, 500, 580)),
        ((10, 20, 50, 40), (0, 0, 210, 200)),
        ((560, 960, 600, 1000), (400, 800, 600, 1000)),
    ],
    ids=["inside", "top left corner", "bottom right corner"],
)
def test_a_crop_is_the_box_and_160_px_clamped_to_the_page(box, crop):
    """Crops a noise page and its painted copy; checks which rows and columns each picture holds."""
    page = np.random.default_rng(1).integers(0, 256, (1000, 600, 3), dtype=np.uint8)
    painted = 255 - page
    x0, y0, x1, y1 = crop
    got = infill_audit.crop([infill(7, 0, box)], Image.fromarray(page), Image.fromarray(painted))
    assert list(got) == [7]
    assert np.array_equal(np.asarray(got[7].before), page[y0:y1, x0:x1]), "before is the source page"
    assert np.array_equal(np.asarray(got[7].after), painted[y0:y1, x0:x1]), "after is the painted page"


@budget(load="db")
def test_each_op_gets_its_own_folder_whatever_the_order_the_ops_are_stored_in(conn, chapter_id):
    """Pairs 3 ops stored out of unit order; the k-th by unit is the k-th row by unit_no."""
    save_dossier(conn, chapter_id, [infill(u, 0, (0, 0, 4, 4)) for u in (30, 2, 9)])
    assert infill_audit.targets(conn, chapter_id) == {
        2: rel(chapter_id, 0),
        9: rel(chapter_id, 1),
        30: rel(chapter_id, 2),
    }


@budget(load="db")
def test_the_newest_dossiers_rows_are_the_ones_paired(conn, chapter_id):
    """Stores 2 dossiers of 1 chapter; the older one's rows are not read."""
    save_dossier(conn, chapter_id, [infill(1, 0, (0, 0, 4, 4)), infill(2, 0, (4, 4, 8, 8))])
    save_dossier(conn, chapter_id, [infill(5, 0, (0, 0, 4, 4))])
    assert infill_audit.targets(conn, chapter_id) == {5: rel(chapter_id, 0)}


@budget(load="db")
@pytest.mark.parametrize(
    ("ops", "rows"),
    [
        ([infill(1, 0, (0, 0, 4, 4)), infill(2, 0, (4, 4, 8, 8))], 1),
        ([], 1),
        ([infill(1, 0, (0, 0, 4, 4), decision=77)], 1),
    ],
    ids=["a row is missing", "a row has no op", "another decision"],
)
def test_ops_and_rows_that_do_not_pair_are_refused(conn, chapter_id, ops, rows):
    """Stores a dossier whose infill ops and audit rows differ by count or decision."""
    dossier_id = save_dossier(conn, chapter_id, ops, rows)
    with pytest.raises(ValueError, match=f"dossier {dossier_id}: its {len(ops)} infill ops do not pair with its 1 "):
        infill_audit.targets(conn, chapter_id)


@budget(load="db")
def test_an_answered_row_is_paired_and_gets_no_pictures(conn, chapter_id):
    """Answers the 1st of 2 rows; the 2nd op keeps the 2nd row's folder."""
    dossier_id = save_dossier(conn, chapter_id, [infill(1, 0, (0, 0, 4, 4)), infill(2, 0, (4, 4, 8, 8))])
    answer(conn, dossier_id, 0)
    assert infill_audit.targets(conn, chapter_id) == {2: rel(chapter_id, 1)}


@budget(load="fs")
@pytest.mark.parametrize("outside", ["../escaped", "."])
def test_a_folder_outside_the_candidates_folder_is_refused_and_nothing_is_written(cfg, outside):
    """Saves a good folder before a bad one; the good one is not written either."""
    before = sorted(p for p in config.abs_path(cfg["paths"]["candidates"]).parent.rglob("*"))
    with pytest.raises(ValueError, match="is not below"):
        infill_audit.save(cfg, {1: pair(), 2: pair()}, {1: "infill-audit/a", 2: outside})
    assert sorted(p for p in config.abs_path(cfg["paths"]["candidates"]).parent.rglob("*")) == before


@budget(load="fs")
def test_a_folder_whose_unit_was_not_painted_is_refused_and_nothing_is_written(cfg):
    """Saves 2 folders with the crops of 1."""
    with pytest.raises(ValueError, match="unit 2 was not painted"):
        infill_audit.save(cfg, {1: pair()}, {1: "infill-audit/a", 2: f"infill-audit/{FIRST_UNIT_NO}"})
    assert written(cfg) == []


@budget(load="fs")
def test_a_folder_that_holds_both_pictures_is_left_alone(cfg):
    """Saves twice: a chapter's next attempt may run on a machine that cannot change the folder."""
    folder = config.abs_path(cfg["paths"]["candidates"]) / "infill-audit/a"
    infill_audit.save(cfg, {1: pair(0)}, {1: "infill-audit/a"})
    first = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in folder.iterdir()}
    infill_audit.save(cfg, {1: pair(200)}, {1: "infill-audit/a"})
    assert {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in folder.iterdir()} == first
    assert sorted(first) == ["after.png", "before.png"], "the folder holds the 2 pictures and no part file"


@budget(load="fs")
def test_a_folder_an_attempt_left_half_written_is_completed(cfg):
    """Saves over a cut before.png and a cut part file, as a crash leaves them."""
    folder = config.abs_path(cfg["paths"]["candidates"]) / "infill-audit/a"
    folder.mkdir(parents=True)
    for name in ("before.png", "after.png.part"):
        (folder / name).write_bytes(b"cut")
    infill_audit.save(cfg, {1: pair(200)}, {1: "infill-audit/a"})
    assert sorted(p.name for p in folder.iterdir()) == ["after.png", "before.png"]
    for name in ("before.png", "after.png"):
        with Image.open(folder / name) as im:
            assert im.getpixel((0, 0)) == (200, 200, 200), f"{name} is not the new picture"


@budget(load="fs")
def test_a_folder_after_a_complete_one_still_gets_its_pictures(cfg):
    """Saves 1 folder, then that one and another."""
    root = config.abs_path(cfg["paths"]["candidates"])
    infill_audit.save(cfg, {1: pair()}, {1: "infill-audit/a"})
    infill_audit.save(cfg, {1: pair(), 2: pair()}, {1: "infill-audit/a", 2: "infill-audit/b"})
    assert sorted(p.name for p in (root / "infill-audit/b").iterdir()) == ["after.png", "before.png"]


@budget(load="fs")
def test_no_after_picture_stands_without_its_before_picture(cfg, monkeypatch):
    """Refuses before.png: a folder with after.png counts as complete, so none may be there."""
    real_save = Image.Image.save

    def save(self, fp, *a, **kw):
        if Path(fp).name == "before.png":
            raise PermissionError(errno.EACCES, "denied", str(fp))
        return real_save(self, fp, *a, **kw)

    monkeypatch.setattr(Image.Image, "save", save)
    with pytest.raises(PermissionError):
        infill_audit.save(cfg, {1: pair()}, {1: "infill-audit/a"})
    assert list((config.abs_path(cfg["paths"]["candidates"]) / "infill-audit/a").iterdir()) == []
