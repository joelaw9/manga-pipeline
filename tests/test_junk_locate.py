"""`junk/locate.py`: the place of a resolver worklist item's mark, in the pixels `cut` and `blank` take."""

import errno
import io
import json
import zipfile
from collections.abc import Sequence
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from manga_pipeline import archive, config, db, images, workflow
from manga_pipeline.junk import canvas, cut, groups, locate, ocr, resolve_run, resolver_store, segment

from tests.test_junk_stage import Site
from tests.timing import budget

RED = (255, 0, 0)
SITE_LINE = "READ AT EXAMPLE.COM"


def ink(arr) -> tuple[int, int, int, int] | None:
    """Return the box of an array's red pixels, None for none."""
    red = (arr[..., 0] > 200) & (arr[..., 1] < 60) & (arr[..., 2] < 60)
    if not red.any():
        return None
    ys, xs = np.nonzero(red)
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def read_red(monkeypatch: pytest.MonkeyPatch, line: str = SITE_LINE) -> None:
    """Make the primary recognizer read `line` where a tile is red."""

    def read(arr):
        box = ink(arr)
        return [] if box is None else [(box, line)]

    monkeypatch.setattr(ocr, "_engines", {})
    monkeypatch.setattr(ocr, "_new_reader", lambda _device, _model_dir: read)


def art(seed: int, width: int = 400, height: int = 1200) -> np.ndarray:
    """Return a page of coarse grey noise: no blank row, no red."""
    small = np.random.default_rng(seed).integers(60, 200, (height // 8, width // 8), np.uint8)
    return np.stack([np.asarray(Image.fromarray(small).resize((width, height)))] * 3, axis=-1).copy()


def marked(seed: int, *boxes: tuple[int, int, int, int], width: int = 400, height: int = 1200) -> np.ndarray:
    """Return an art page with red boxes on it."""
    page = art(seed, width, height)
    for x0, y0, x1, y1 in boxes:
        page[y0:y1, x0:x1] = RED
    return page


def write_cbz(path: Path, pages: Sequence[tuple[str, np.ndarray]]) -> None:
    """Write a CBZ of named PNG pages."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as z:
        for name, arr in pages:
            buf = io.BytesIO()
            Image.fromarray(arr).save(buf, format="PNG")
            z.writestr(name, buf.getvalue())


def publish(conn, cfg, cbz: Path, layout: str = "pages") -> int:
    """Store a confirmed file of its own series; return its id."""
    name = cbz.stem
    sid = db.one_row(
        conn,
        "INSERT INTO series (name, rules_key, folder, origin, status) VALUES (%s, %s, %s, 'kavita', 'ok') RETURNING id",
        (name, name, name),
    )[0]
    conn.execute("INSERT INTO series_conversion (series_id, layout, origin) VALUES (%s, %s, 'computed')", (sid, layout))
    row = db.one_row(
        conn,
        """INSERT INTO published_file (series_id, identity, library_path, state, origin)
           VALUES (%s, %s, %s, 'confirmed', 'pipeline') RETURNING id""",
        (sid, json.dumps(["", None, None, "1", ""]), config.to_stored(cfg, cbz)),
    )
    return int(row[0])


def item(
    file_id: int, key: str, *, kind: str = "signature", others: tuple[str, ...] = ()
) -> resolver_store.WorklistItem:
    """Return a worklist item of a file."""
    return resolver_store.WorklistItem(
        series_id=1,
        series_key="Alpha",
        series_name="Alpha",
        key_kind=kind,
        key_value=key,
        member_keys=(key, *others),
        nature="contains junk",
        determiner="claude",
        decision_id=None,
        rule=None,
        note=None,
        decision_images=None,
        file_ids=(file_id,),
        sample_file_id=file_id,
        sample_chapter_id=None,
        sample_dossier_id=1,
        sample_unit_no=0,
        unit_count=1,
        last_attempt=None,
        attempted_current=False,
    )


def key_of_red(cbz: Path, tmp_path: Path, layout: canvas.Layout) -> str:
    """Return the signature of the first unit holding red, as the junk stage cuts the file."""
    pages = cut.read_cbz(cbz)
    assert pages is not None
    paths, names, sizes = cut.extract_to(tmp_path / "key", "k", pages)
    seg = segment.segment_chapter(paths, names, sizes, layout=layout)
    return next(u["signature"] for u in seg.units if ink(np.asarray(canvas.render_rows(seg.cv, *u["rows"]))))


def archive_page(cbz: Path, index: int) -> np.ndarray:
    """Return the archive page `blank --file FILE:PAGE` paints for PAGE `index`."""
    with zipfile.ZipFile(cbz) as z:
        return np.asarray(Image.open(io.BytesIO(z.read(archive.archive_pages(z.namelist())[index]))).convert("RGB"))


@pytest.fixture
def site(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Site:
    """Provide an isolated share and database, its OCR reading red as a site's line."""
    read_red(monkeypatch)
    return Site(tmp_path, monkeypatch)


@budget(load="pure")
@pytest.mark.parametrize(
    ("size", "box"),
    [((500, 40), (100, 10, 300, 30)), ((500, 2000), (100, 1700, 300, 1740)), ((2000, 900), (400, 300, 900, 380))],
    ids=["padded", "second-tile", "scaled-down"],
)
def test_boxes_map_back_to_the_images_own_pixels(monkeypatch, tmp_path, size, box):
    read_red(monkeypatch)
    im = np.full((size[1], size[0], 3), 255, np.uint8)
    im[box[1] : box[3], box[0] : box[2]] = RED
    got = ocr.boxes(Image.fromarray(im), "cpu", tmp_path)
    assert {text for _, text in got} == {SITE_LINE}
    off = [int(np.abs(np.subtract(found, box)).max()) for found, _ in got]
    assert min(off) <= 3, f"{got}: 1 is the whole line, in the image's own pixels ({box})"
    assert all(box[1] - 3 <= found[1] and found[3] <= box[3] + 3 for found, _ in got), "a line cut by a tile lies in it"


@budget(load="pure")
def test_a_place_never_crosses_a_page_and_near_lines_join(tmp_path):
    paths = [tmp_path / "0.png", tmp_path / "1.png"]
    sizes = [(1000, 2000), (500, 1000)]  # the second page is drawn at twice its size on the canvas
    for path, size in zip(paths, sizes, strict=True):
        Image.new("RGB", size).save(path)
    cv = canvas.build_canvas(paths, [p.name for p in paths], sizes, layout="strip")
    lines = [(100, 1900, 500, 1940), (200, 1960, 400, 2060), (100, 2100, 500, 2140), (100, 3000, 500, 3040)]
    got = [(s.pos, s.box) for s in locate.join_lines(cv, lines)]
    assert got == [
        (0, (100, 1900, 500, 2000)),
        (1, (50, 0, 250, 70)),
        (1, (50, 500, 250, 520)),
    ], "lines join within 1 page, are split where 2 pages meet, and far lines stay apart"


@budget(load="pure")
def test_marks_side_by_side_but_far_apart_are_2_places(tmp_path):
    Image.new("RGB", (1000, 2000)).save(tmp_path / "0.png")
    cv = canvas.build_canvas([tmp_path / "0.png"], ["0.png"], [(1000, 2000)], layout="strip")
    lines = [(20, 500, 120, 540), (880, 505, 980, 545), (20, 560, 200, 600)]
    assert [s.box for s in locate.join_lines(cv, lines)] == [(20, 500, 200, 600), (880, 505, 980, 545)], (
        "2 corner marks do not make 1 box over the art between them"
    )


@budget(load="pure")
def test_the_manifest_gives_pages_boxes_strip_rows_and_the_count():
    place = locate.Place(3, (10, 20, 30, 40), (920, 940), Path("p-1.png"))
    on_strip = locate.Found((place,), 1, is_strip=True, reason=None)
    on_pages = locate.Found((place,), 4, is_strip=False, reason=None)
    assert resolve_run.place_lines(on_strip) == ["  place: page=3 box=10,20,30,40 strip_rows=920:940 picture=p-1.png"]
    assert resolve_run.place_lines(on_pages) == [
        "  place: page=3 box=10,20,30,40 picture=p-1.png",
        "  places: the first 1 of 4",
    ]


@budget(load="db")
def test_the_exact_unit_wins_over_an_earlier_near_one_and_places_are_capped(site, tmp_path, monkeypatch):
    boxes = [(100, y, 300, y + 40) for y in (100, 400, 700, 1000)]
    cbz = config.abs_path(site.cfg["paths"]["library"]) / "Alpha" / "Alpha.cbz"
    pages = [marked(21), marked(22, *boxes), art(23)]
    write_cbz(cbz, [(f"{i:03}.png", p) for i, p in enumerate(pages)])

    def read(arr):
        red = (arr[..., 0] > 200) & (arr[..., 1] < 60)
        rows = np.flatnonzero(red.any(axis=1))
        return [
            ((250, int(r[0]), 750, int(r[-1]) + 1), SITE_LINE)
            for r in np.split(rows, np.flatnonzero(np.diff(rows) > 1) + 1)
            if len(r)
        ]

    monkeypatch.setattr(ocr, "_new_reader", lambda _device, _model_dir: read)
    dest = tmp_path / "dest"
    dest.mkdir()
    with closing(db.connect(site.cfg)) as conn:
        fid = publish(conn, site.cfg, cbz)
        key = key_of_red(cbz, tmp_path, "pages")
        monkeypatch.setattr(resolver_store, "keys_match", lambda _kind, _a, _b: True)  # every unit is near the key
        (found,) = locate.locate(site.cfg, conn, [item(fid, key)], tmp_path / "work", dest)
    assert found.total == len(boxes)
    assert [p.page for p in found.places] == [1] * locate.MAX_PLACES, "the unit with the item's own key is read"


@budget(load="db")
def test_a_place_is_the_page_and_box_blank_takes(site, tmp_path):
    cbz = config.abs_path(site.cfg["paths"]["library"]) / "Alpha" / "Alpha.cbz"
    mark = (120, 700, 280, 740)
    write_cbz(cbz, [("000_cover.png", art(1)), ("001.png", art(2)), ("002.png", marked(3, mark)), ("003.png", art(4))])
    work, dest = tmp_path / "work", tmp_path / "dest"
    dest.mkdir()
    with closing(db.connect(site.cfg)) as conn:
        fid = publish(conn, site.cfg, cbz)
        key = key_of_red(cbz, tmp_path, "pages")
        (found,) = locate.locate(site.cfg, conn, [item(fid, key)], work, dest)
    assert found.reason is None
    (place,) = found.places
    x0, y0, x1, y1 = place.box
    assert ink(archive_page(cbz, place.page)[y0:y1, x0:x1]) is not None, "the place's page index counts the cover"
    assert np.abs(np.subtract(place.box, mark)).max() <= 3
    picture = Image.open(place.picture)
    assert max(picture.size) <= groups.SHEET_LONG_EDGE
    assert picture.width * picture.height <= groups.SHEET_PIXELS
    assert not (work / "x").exists(), "the file's pages are removed"


@budget(load="db")
def test_a_strip_place_also_gives_the_rows_seams_takes(site, tmp_path):
    cbz = config.abs_path(site.cfg["paths"]["library"]) / "Strip" / "Strip.cbz"
    mark = (150, 500, 450, 560)
    pages = [("000.png", art(5)), ("001.png", art(6)), ("002.png", marked(7, mark, width=600, height=1800))]
    write_cbz(cbz, pages)
    dest = tmp_path / "dest"
    dest.mkdir()
    with closing(db.connect(site.cfg)) as conn:
        fid = publish(conn, site.cfg, cbz, "strip")
        (found,) = locate.locate(
            site.cfg, conn, [item(fid, key_of_red(cbz, tmp_path, "strip"))], tmp_path / "work", dest
        )
    (place,) = found.places
    assert found.is_strip
    assert place.page == 2
    assert np.abs(np.subtract(place.box, mark)).max() <= 4, "the box is in the page's own pixels"
    read = cut.read_cbz(cbz)
    assert read is not None
    paths, names, sizes = cut.extract_to(tmp_path / "seams", "s", read)
    cv = segment.segment_chapter(paths, names, sizes, layout="strip").cv
    rows = ink(np.asarray(canvas.render_rows(cv, 0, cv.height)))
    assert rows is not None
    assert np.abs(np.subtract(place.rows, (rows[1], rows[3]))).max() <= 4, "strip_rows are the strip's own rows"


@budget(load="db")
def test_an_item_without_a_place_leaves_the_others_theirs(site, tmp_path, monkeypatch):
    library = config.abs_path(site.cfg["paths"]["library"])
    good, broken, gone = (library / n / f"{n}.cbz" for n in ("Good", "Broken", "Gone"))
    write_cbz(good, [("000.png", art(8)), ("001.png", marked(9, (100, 300, 300, 340))), ("002.png", art(10))])
    broken.parent.mkdir(parents=True)
    broken.write_bytes(b"not a zip")
    opened: list[Path] = []
    real = cut.read_cbz
    monkeypatch.setattr(cut, "read_cbz", lambda cbz: (opened.append(cbz), real(cbz))[1])
    dest = tmp_path / "dest"
    dest.mkdir()
    with closing(db.connect(site.cfg)) as conn:
        ids = {p: publish(conn, site.cfg, p) for p in (good, broken, gone)}
        key = key_of_red(good, tmp_path, "pages")
        opened.clear()
        blank_key = images.sig_to_str(images.signature(Image.fromarray(art(99, 400, 90))))
        items = [
            item(ids[broken], key),
            item(ids[gone], key),
            item(ids[good], "a template", kind="template"),
            item(ids[good], blank_key),
            item(ids[good], blank_key, others=(key,)),
            item(ids[good], key),
        ]
        found = locate.locate(site.cfg, conn, items, tmp_path / "work", dest)
    assert [f.reason for f in found] == [
        "its archive cannot be read",
        "its file is not on this machine",
        "its key is a template, not a picture",
        "no unit of its file matches its key",
        None,
        None,
    ]
    assert found[4].places[0].box == found[5].places[0].box, "another key of the group finds the unit"
    assert opened == [broken, good], "a file is opened once for all its items"


@budget(load="db")
@pytest.mark.parametrize(
    ("line", "places"),
    [
        ("EXAMPLE.COM", 1),  # .com is a weak word: it counts here although the unit is taller than ocr.MAX_WEAK_PX
        ("WHAT ARE YOU DOING", 0),
        ("ASURA, LOCALIZATION PRODUCED BY TAPAS MEDIA", 0),
        ("JOIN US", 0),
    ],
    ids=["weak-on-a-tall-unit", "story", "suppressed", "paired-alone"],
)
def test_only_a_line_naming_a_site_is_a_place(site, tmp_path, monkeypatch, line, places):
    read_red(monkeypatch, line)
    cbz = config.abs_path(site.cfg["paths"]["library"]) / "Alpha" / "Alpha.cbz"
    write_cbz(cbz, [("000.png", art(11)), ("001.png", marked(12, (100, 300, 300, 340))), ("002.png", art(13))])
    dest = tmp_path / "dest"
    dest.mkdir()
    with closing(db.connect(site.cfg)) as conn:
        fid = publish(conn, site.cfg, cbz)
        (found,) = locate.locate(
            site.cfg, conn, [item(fid, key_of_red(cbz, tmp_path, "pages"))], tmp_path / "work", dest
        )
    assert len(found.places) == places
    assert (found.reason is None) == bool(places)


@budget(load="db")
def test_an_unreachable_share_ends_the_search(site, tmp_path, monkeypatch):
    def down(_cbz):
        raise OSError(errno.EIO, "the share is gone")

    cbz = config.abs_path(site.cfg["paths"]["library"]) / "Alpha" / "Alpha.cbz"
    write_cbz(cbz, [("000.png", art(14))])
    monkeypatch.setattr(cut, "read_cbz", down)
    with closing(db.connect(site.cfg)) as conn:
        fid = publish(conn, site.cfg, cbz)
        with pytest.raises(workflow.Unreachable):
            locate.locate(site.cfg, conn, [item(fid, "k")], tmp_path / "work", tmp_path)
