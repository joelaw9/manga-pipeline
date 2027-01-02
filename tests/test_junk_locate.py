"""`junk/locate.py`: the place of a resolver worklist item's mark, in the pixels `cut` and `blank` take."""

import errno
import io
import json
import zipfile
from collections.abc import Sequence
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

import numpy as np
import pytest
from PIL import Image

from manga_pipeline import archive, config, db, errors, images, strip, workflow
from manga_pipeline.junk import (
    badges,
    canvas,
    decision_store,
    geometry_cmd,
    groups,
    locate,
    ocr,
    outcome,
    propose_lookup,
    question_store,
    resolve_run,
    resolver_store,
    segment,
)

from tests.builders import WinFileNotFoundError, site_cfg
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
    pages = geometry_cmd.read_cbz(cbz)
    assert pages is not None
    paths, names, sizes = geometry_cmd.extract_to(tmp_path / "key", "k", pages)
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
    projected = [s for line in lines for s in canvas.box_to_pages(cv, line, min_share=locate.SLIVER_SHARE)]
    got = [(s.pos, s.box) for s in locate.join_spans(cv, projected)]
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
    projected = [s for line in lines for s in canvas.box_to_pages(cv, line, min_share=locate.SLIVER_SHARE)]
    assert [s.box for s in locate.join_spans(cv, projected)] == [(20, 500, 200, 600), (880, 505, 980, 545)], (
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
        monkeypatch.setattr(decision_store, "keys_match", lambda _kind, _a, _b: True)  # every unit is near the key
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


BANNER_TOP, BANNER_END = (150, 700, 250, 720), (150, 760, 250, 780)
BLUE = (0, 0, 255)


class Banner(NamedTuple):
    """1 page's site lines (red), its other line (blue) with that line's text, and the place's box."""

    site_lines: tuple[tuple[int, int, int, int], ...]
    other: tuple[int, int, int, int]
    text: str
    expected: tuple[int, int, int, int]


WIDE_LINE = "BY READING THE SERIES ON OUR"
BANNER = (150, 700, 250, 780)


def read_red_and_blue(monkeypatch: pytest.MonkeyPatch, blue_text: str) -> None:
    """Make the recognizer read a site line in each red box and `blue_text` in each blue one."""

    def read(arr):
        lines = []
        for channel, line in ((0, SITE_LINE), (2, blue_text)):
            off = [c for c in range(3) if c != channel]
            hit = (arr[..., channel] > 200) & (arr[..., off] < 60).all(axis=-1)
            rows = np.flatnonzero(hit.any(axis=1))
            for r in np.split(rows, np.flatnonzero(np.diff(rows) > 1) + 1):
                if len(r):
                    xs = np.flatnonzero(hit[r].any(axis=0))
                    lines.append(((int(xs[0]), int(r[0]), int(xs[-1]) + 1, int(r[-1]) + 1), line))
        return lines

    monkeypatch.setattr(ocr, "_new_reader", lambda _device, _model_dir: read)


@pytest.mark.parametrize(
    "case",
    [
        Banner((BANNER_TOP, BANNER_END), (100, 730, 300, 750), WIDE_LINE, (100, 700, 300, 780)),
        Banner((BANNER_TOP, BANNER_END), (100, 660, 300, 680), WIDE_LINE, BANNER),
        Banner((BANNER_TOP, BANNER_END), (100, 800, 300, 820), WIDE_LINE, BANNER),
        Banner((BANNER_TOP, BANNER_END), (300, 730, 380, 750), "AND COME", BANNER),
        Banner((BANNER_TOP, BANNER_END), (100, 730, 300, 750), "ORIGINAL WORK BY SOMEONE", BANNER),
        Banner(((150, 700, 239, 740),), (240, 710, 350, 730), "AND COME", (150, 700, 239, 740)),
    ],
    ids=["between", "above", "below", "other columns", "suppressed", "beside a 1-line stamp"],
)
@budget(load="db")
def test_a_place_grows_only_over_a_line_between_2_site_lines(site, tmp_path, monkeypatch, case: Banner):
    page = marked(3)
    x0, y0, x1, y1 = case.other
    page[y0:y1, x0:x1] = BLUE
    for x0, y0, x1, y1 in case.site_lines:
        page[y0:y1, x0:x1] = RED
    cbz = config.abs_path(site.cfg["paths"]["library"]) / "Alpha" / "Alpha.cbz"
    write_cbz(cbz, [("001.png", art(2)), ("002.png", page), ("003.png", art(4))])

    read_red_and_blue(monkeypatch, case.text)
    real = ocr.is_suppressed
    monkeypatch.setattr(ocr, "is_suppressed", lambda line, words: line.startswith("ORIGINAL") or real(line, words))
    dest = tmp_path / "dest"
    dest.mkdir()
    with closing(db.connect(site.cfg)) as conn:
        fid = publish(conn, site.cfg, cbz)
        key = key_of_red(cbz, tmp_path, "pages")
        (found,) = locate.locate(site.cfg, conn, [item(fid, key)], tmp_path / "work", dest)
    (place,) = found.places
    assert np.abs(np.subtract(place.box, case.expected)).max() <= 3
    assert not found.covered_by


@budget(load="db")
def test_a_place_never_grows_over_a_line_of_another_unit(site, tmp_path, monkeypatch):
    page = marked(3, (150, 660, 250, 680), (150, 880, 250, 900))
    page[770:790, 100:300] = BLUE
    page[690:740] = page[820:870] = 255  # 3 units, 1 line in each
    cbz = config.abs_path(site.cfg["paths"]["library"]) / "Alpha" / "Alpha.cbz"
    write_cbz(cbz, [("001.png", art(2)), ("002.png", page), ("003.png", art(4))])
    read_red_and_blue(monkeypatch, WIDE_LINE)
    monkeypatch.setattr(locate, "JOIN_SHARE", 0.6)  # the 2 site lines are 1 place
    dest = tmp_path / "dest"
    dest.mkdir()
    with closing(db.connect(site.cfg)) as conn:
        fid = publish(conn, site.cfg, cbz)
        key = key_of_red(cbz, tmp_path, "pages")
        monkeypatch.setattr(decision_store, "keys_match", lambda _kind, _a, _b: True)  # every unit is read
        (found,) = locate.locate(site.cfg, conn, [item(fid, key)], tmp_path / "work", dest)
    (place,) = found.places
    assert np.abs(np.subtract(place.box, (150, 660, 250, 900))).max() <= 3
    assert place.unit_rows == (0, 1200), "the rows of the 2 site lines' units"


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
    read = geometry_cmd.read_cbz(cbz)
    assert read is not None
    paths, names, sizes = geometry_cmd.extract_to(tmp_path / "seams", "s", read)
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
    real = geometry_cmd.read_cbz
    monkeypatch.setattr(geometry_cmd, "read_cbz", lambda cbz: (opened.append(cbz), real(cbz))[1])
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
        ("VISIT OUR SITE, LOCALIZATION PRODUCED BY TAPAS MEDIA", 0),
        ("READ ON OUR WEBSITE", 1),
        ("LIKEMANGA,IO", 1),
        ("JOIN US", 0),
    ],
    ids=[
        "weak-on-a-tall-unit",
        "story",
        "suppressed",
        "suppressed-promo",
        "promo-phrase",
        "ocr-stamp",
        "paired-alone",
    ],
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


RULE_LINE = "LIKEMANGA.IO"


def locate_rule_item(
    site, tmp_path: Path, pages: Sequence[np.ndarray], *, removed: strip.Rows | None = None, **fields: object
) -> locate.Found:
    """Locate an item, of decision 41, whose mark is a built-in rule's stamp; `removed`: rows its dossier took out."""
    cbz = config.abs_path(site.cfg["paths"]["library"]) / "Alpha" / "Alpha.cbz"
    write_cbz(cbz, [(f"{n:03}.png", p) for n, p in enumerate(pages)])
    dest = tmp_path / "dest"
    dest.mkdir()
    with closing(db.connect(site.cfg)) as conn:
        fid = publish(conn, site.cfg, cbz)
        if removed is not None:
            op = {"op": "remove_rows", "page": 0, "rows": list(removed), "cause": {"kind": "cleanup"}}
            did = db.one_row(
                conn,
                """INSERT INTO dossier (
                    series_key, content_digest, decided_at,
                    rounds, units, proposals, natures, resolutions, segment_version, document
                ) VALUES ('Alpha', %s, %s, 1, 1, 0, '{}', '{}', 1, %s) RETURNING id""",
                (archive.pages_digest(cbz), db.now(conn), json.dumps({"edit": {"version": 1, "ops": [op]}})),
            )[0]
            conn.execute("UPDATE published_file SET junk_dossier = %s WHERE id = %s", (did, fid))
        it = item(fid, key_of_red(cbz, tmp_path, "pages"))._replace(decision_id=41)._replace(**fields)
        (found,) = locate.locate(site.cfg, conn, [it], tmp_path / "work", dest)
    return found


@budget(load="db")
def test_an_item_the_stamp_rules_paint_is_covered_by_its_own_decision(site, tmp_path, monkeypatch):
    """The junk stage will paint the stamp, so the item needs a rebuild and no session."""
    read_red(monkeypatch, RULE_LINE)
    found = locate_rule_item(site, tmp_path, [art(11), marked(12, (100, 300, 300, 340))])
    assert (found.places, found.total, found.reason) == ((), 0, None)
    assert found.covered_by == (41,)
    assert list((tmp_path / "dest").iterdir()) == []


@budget(load="db")
@pytest.mark.parametrize(
    "fields",
    [{"decision_id": None}, {"nature": "junk"}, {"file_ids": (1, 2)}],
    ids=["no-active-decision", "junk", "2-files"],
)
def test_the_stamp_rules_settle_only_contains_junk_items_of_1_file(site, tmp_path, monkeypatch, fields):
    read_red(monkeypatch, RULE_LINE)
    found = locate_rule_item(site, tmp_path, [marked(12, (100, 300, 300, 340))], **fields)
    assert found.covered_by == ()
    assert len(found.places) == 1


@budget(load="db")
@pytest.mark.parametrize(
    "second",
    [
        [((100, 300, 300, 340), RULE_LINE), ((100, 342, 300, 372), "NOT SO FAST")],
        [((100, 300, 300, 340), RULE_LINE), ((100, 342, 300, 372), "LOCALIZATION PRODUCED BY TAPAS MEDIA")],
        [((100, 300, 300, 340), SITE_LINE)],
    ],
    ids=["refused-beside-dialogue", "refused-beside-a-suppressed-line", "no-stamp"],
)
def test_1_unit_the_rules_leave_gives_places(site, tmp_path, monkeypatch, second):
    """Every matching unit must be painted, and the rules see suppressed lines as the junk stage shows them."""
    page = marked(12, (100, 300, 300, 340))
    reads = iter([[((100, 300, 300, 340), RULE_LINE)], second])
    monkeypatch.setattr(ocr, "boxes", lambda *_a, **_kw: next(reads))
    found = locate_rule_item(site, tmp_path, [page, page])
    assert found.covered_by == ()
    assert found.places


@budget(load="db")
@pytest.mark.parametrize("touched", ["dossier", "template", "template-search-failed"])
def test_a_unit_a_removal_or_a_template_reaches_is_not_settled_by_the_rules(site, tmp_path, monkeypatch, touched):
    """The junk stage applies those first, and the rules may then refuse or find no stamp."""
    read_red(monkeypatch, RULE_LINE)
    rows = (900, 950)
    if touched == "template":
        region = SimpleNamespace(decision_id=7, box=(0, rows[0], 400, rows[1]), mask=None)
        monkeypatch.setattr(locate, "_page_regions", lambda *_a: (region,))
    if touched == "template-search-failed":

        def fail(*_a, **_kw):
            msg = "no template search"
            raise ValueError(msg)

        monkeypatch.setattr(decision_store, "search_templates", lambda *_a: {"t": SimpleNamespace(decision=None)})
        monkeypatch.setattr(propose_lookup, "PageExtrasCollector", fail)
    page = marked(12, (100, 300, 300, 340))
    found = locate_rule_item(site, tmp_path, [page], removed=rows if touched == "dossier" else None)
    assert found.covered_by == ()
    assert len(found.places) == 1


@budget(load="db")
def test_an_unreachable_share_ends_the_search(site, tmp_path, monkeypatch):
    def down(_cbz):
        raise OSError(errno.EIO, "the share is gone")

    cbz = config.abs_path(site.cfg["paths"]["library"]) / "Alpha" / "Alpha.cbz"
    write_cbz(cbz, [("000.png", art(14))])
    monkeypatch.setattr(geometry_cmd, "read_cbz", down)
    with closing(db.connect(site.cfg)) as conn:
        fid = publish(conn, site.cfg, cbz)
        with pytest.raises(workflow.Unreachable):
            locate.locate(site.cfg, conn, [item(fid, "k")], tmp_path / "work", tmp_path)


def _seed_search_decision(
    conn,
    series_key: str,
    badge: badges.Badge,
    geometry: dict[str, object],
    *,
    determiner: str = "human",
) -> int:
    with db.transaction(conn):
        at = db.now(conn)
        act = decision_store.new_act(conn, "seed-search", at)
        res = decision_store.upsert(
            conn,
            decision_store.DecisionWrite(
                series_key=series_key,
                nature="junk",
                determiner=determiner,
                decided_at=at,
                keys=(decision_store.KeySpec("template", badges.search_key(badge)),),
                command="seed-search",
                found_by="search",
                geometry=json.dumps(geometry),
            ),
            act_id=act,
        )
    assert res.decision_id is not None
    return res.decision_id


def _retire_decision(conn, dec_id: int) -> None:
    with db.transaction(conn):
        act = decision_store.new_act(conn, "retire", db.now(conn))
        decision_store.retire(conn, [dec_id], act)


def _textured_stamp(w: int = 200, h: int = 44, *, seed: int = 7) -> np.ndarray:
    """High-contrast 2D RGB stamp on dark background with strong Sobel gradients on both axes."""
    stamp = np.full((h, w, 3), 40, np.uint8)
    rng = np.random.default_rng(seed)
    stamp[4 : h - 4, 8 : w - 8] = rng.integers(140, 250, (h - 8, w - 16, 1), np.uint8).repeat(3, axis=2)
    stamp[8:14, 16 : w - 16] = RED
    return stamp


def _item_for(series_key: str, file_id: int, key: str) -> resolver_store.WorklistItem:
    return item(file_id, key)._replace(series_key=series_key, series_name=series_key)


def _mock_boxes(
    monkeypatch: pytest.MonkeyPatch,
    boxes_on_page: Sequence[tuple[int, int, int, int]],
    *,
    top: int = 300,
) -> None:
    """Return fixed site lines in unit-relative coords (subtracting `top` so `_find` maps back to page pixels)."""
    monkeypatch.setattr(
        ocr,
        "boxes",
        lambda _im, _dev, _dir: [((x0, y0 - top, x1, y1 - top), SITE_LINE) for x0, y0, x1, y1 in boxes_on_page],
    )


@budget(load="db")
def test_locate_covered_by_plain_paint_and_from_original(site, tmp_path, monkeypatch):
    """Plain-ground paint template covers its line, skips picture drawing, and tracks from_original safely."""
    stamp = _textured_stamp()
    page = np.full((1200, 400, 3), 255, np.uint8)
    page[300:344, 100:300] = stamp
    cbz = config.abs_path(site.cfg["paths"]["library"]) / "PlainCov" / "PlainCov.cbz"
    orig = config.abs_path(site.cfg["paths"]["retention"]) / "src" / "PlainCov" / "PlainCov.cbz"
    write_cbz(cbz, [("000.png", page)])
    write_cbz(orig, [("000.png", page)])
    _mock_boxes(monkeypatch, [(105, 305, 295, 339)])
    badge = badges.make(page, (90, 290, 310, 354), 400, None)
    dest = tmp_path / "dest"
    dest.mkdir()
    with closing(db.connect(site.cfg)) as conn:
        fid = publish(conn, site.cfg, cbz)
        dec_id = _seed_search_decision(
            conn, "PlainCov", badge, {"kind": "paint", "fill": None, "shape": False, "infill": False}
        )
        key = key_of_red(cbz, tmp_path, "pages")
        (f_lib,) = locate.locate(site.cfg, conn, [_item_for("PlainCov", fid, key)], tmp_path / "w1", dest)
        assert (f_lib.places, f_lib.total, f_lib.reason) == ((), 0, None)
        assert f_lib.covered_by == (dec_id,)
        assert f_lib.from_original is False
        assert list(dest.iterdir()) == []

        conn.execute("UPDATE published_file SET original = %s WHERE id = %s", (config.to_stored(site.cfg, orig), fid))
        (f_orig,) = locate.locate(site.cfg, conn, [_item_for("PlainCov", fid, key)], tmp_path / "w2", dest)
        assert f_orig.covered_by == (dec_id,)
        assert f_orig.from_original is True

        # Unusable original path (empty string) falls back to library_path without raising PathError.
        conn.execute("UPDATE published_file SET original = '' WHERE id = %s", (fid,))
        (f_empty,) = locate.locate(site.cfg, conn, [_item_for("PlainCov", fid, key)], tmp_path / "w3", dest)
        assert f_empty.covered_by == (dec_id,)
        assert f_empty.from_original is False


@budget(load="db")
def test_locate_shape_infill_checks_actual_polygon_mask_and_eligibility(site, tmp_path, monkeypatch):
    """On-art polygon infill covers inside the polygon mask only, never empty bbox corners, infill=False, or ML."""
    page = art(42, width=600, height=1200)
    # Right-triangle polygon covering bottom-left; top-right corner of its bbox stays unpainted.
    tri = [(100, 300), (100, 480), (300, 480)]
    stamp = _textured_stamp(w=200, h=180, seed=13)
    stamp[120:140, 16:120] = RED
    for y in range(300, 480):
        x_end = 100 + round((y - 300) * 200 / 180)
        if x_end > 100:
            page[y, 100:x_end] = stamp[y - 300, : x_end - 100]
    cbz = config.abs_path(site.cfg["paths"]["library"]) / "PolyArt" / "PolyArt.cbz"
    write_cbz(cbz, [("000.png", page)])
    badge = badges.make_shape(page, tri, 600, None, solid=True)
    dest = tmp_path / "dest"
    dest.mkdir()
    inside_line = (110, 420, 210, 460)
    corner_line = (220, 310, 290, 345)  # inside bbox (100..300, 300..480) but outside the triangle mask
    with closing(db.connect(site.cfg)) as conn:
        fid = publish(conn, site.cfg, cbz)
        key = key_of_red(cbz, tmp_path, "pages")
        # Infill disabled on art -> not covered.
        dec_no_inf = _seed_search_decision(
            conn, "PolyArt", badge, {"kind": "paint", "fill": None, "shape": True, "infill": False, "solid": True}
        )
        _mock_boxes(monkeypatch, [inside_line], top=0)
        (f_off,) = locate.locate(site.cfg, conn, [_item_for("PolyArt", fid, key)], tmp_path / "w1", dest)
        assert f_off.covered_by == ()
        assert len(f_off.places) == 1

        # ML decision on art -> not covered.
        _retire_decision(conn, dec_no_inf)
        dec_ml = _seed_search_decision(
            conn,
            "PolyArt",
            badge,
            {"kind": "paint", "fill": None, "shape": True, "infill": True, "solid": True},
            determiner="ml",
        )
        (f_ml,) = locate.locate(site.cfg, conn, [_item_for("PolyArt", fid, key)], tmp_path / "w2", dest)
        assert f_ml.covered_by == ()

        # Eligible human infill -> covers inside line, refuses empty bbox corner.
        _retire_decision(conn, dec_ml)
        dec_ok = _seed_search_decision(
            conn, "PolyArt", badge, {"kind": "paint", "fill": None, "shape": True, "infill": True, "solid": True}
        )
        (f_in,) = locate.locate(site.cfg, conn, [_item_for("PolyArt", fid, key)], tmp_path / "w3", dest)
        assert f_in.covered_by == (dec_ok,)
        assert f_in.places == ()

        _mock_boxes(monkeypatch, [corner_line], top=0)
        (f_corner,) = locate.locate(site.cfg, conn, [_item_for("PolyArt", fid, key)], tmp_path / "w4", dest)
        assert f_corner.covered_by == ()
        assert len(f_corner.places) == 1


@budget(load="db")
def test_locate_cut_template_requires_blank_outside_anchor(site, tmp_path, monkeypatch):
    """Remembered cut covers its band only when rows outside the anchor mask are blank."""
    clean = np.full((1200, 400, 3), 255, np.uint8)
    clean[300:344, 100:300] = _textured_stamp()
    dirty = clean.copy()
    dirty[305:335, 10:80] = 40  # non-blank pixels outside anchor mask inside the cut band
    cbz_clean = config.abs_path(site.cfg["paths"]["library"]) / "CutClean" / "CutClean.cbz"
    cbz_dirty = config.abs_path(site.cfg["paths"]["library"]) / "CutDirty" / "CutDirty.cbz"
    write_cbz(cbz_clean, [("000.png", clean)])
    write_cbz(cbz_dirty, [("000.png", dirty)])
    _mock_boxes(monkeypatch, [(110, 305, 290, 339)])
    badge, pad_top, pad_bot = badges.make_cut_template(clean, 290, 354, 400, box=(100, 300, 300, 344))
    geom = {"kind": "cut", "pad_top": pad_top, "pad_bottom": pad_bot}
    dest = tmp_path / "dest"
    dest.mkdir()
    with closing(db.connect(site.cfg)) as conn:
        fid_c = publish(conn, site.cfg, cbz_clean)
        fid_d = publish(conn, site.cfg, cbz_dirty)
        dec_c = _seed_search_decision(conn, "CutClean", badge, geom)
        _seed_search_decision(conn, "CutDirty", badge, geom)
        kc = key_of_red(cbz_clean, tmp_path / "kc", "pages")
        kd = key_of_red(cbz_dirty, tmp_path / "kd", "pages")
        (fc,) = locate.locate(site.cfg, conn, [_item_for("CutClean", fid_c, kc)], tmp_path / "wc", dest)
        (fd,) = locate.locate(site.cfg, conn, [_item_for("CutDirty", fid_d, kd)], tmp_path / "wd", dest)
    assert fc.covered_by == (dec_c,)
    assert fc.places == ()
    assert fd.covered_by == ()
    assert len(fd.places) == 1


@budget(load="db")
def test_locate_partial_joint_zero_pixel_touch_and_above_region_miss(site, tmp_path, monkeypatch):
    """Partial/above-region lines stay uncovered; joint masks >= 0.85 cover and exclude 0-pixel-touch templates."""
    page = np.full((1200, 400, 3), 255, np.uint8)
    # Distinct stripe/noise stamps with explicit white fill override so adjacent rings stay plain.
    s1 = np.full((44, 140, 3), 30, np.uint8)
    for x in range(0, 140, 12):
        s1[:, x : x + 6] = 200
    s1[6:12, 10:130] = RED
    s2 = np.full((44, 140, 3), 30, np.uint8)
    for y in range(0, 44, 8):
        s2[y : y + 4, :] = 190
    s3 = _textured_stamp(w=50, h=44, seed=3)
    page[300:344, 60:200] = s1
    page[300:344, 200:340] = s2
    # 3rd mark placed so its GROW=8 box overlaps covered_line (x<=335) with 0 True mask pixels inside.
    page[300:344, 342:392] = s3
    cbz = config.abs_path(site.cfg["paths"]["library"]) / "JointCov" / "JointCov.cbz"
    write_cbz(cbz, [("000.png", page)])
    b1 = badges.make(page, (56, 296, 200, 348), 400, (255, 255, 255))
    b2 = badges.make(page, (200, 296, 340, 348), 400, (255, 255, 255))
    b3 = badges.make(page, (340, 296, 396, 348), 400, (255, 255, 255))
    dest = tmp_path / "dest"
    dest.mkdir()
    with closing(db.connect(site.cfg)) as conn:
        fid = publish(conn, site.cfg, cbz)
        key = key_of_red(cbz, tmp_path, "pages")
        d1 = _seed_search_decision(conn, "JointCov", b1, {"kind": "paint", "fill": [255, 255, 255], "shape": False})
        d2 = _seed_search_decision(conn, "JointCov", b2, {"kind": "paint", "fill": [255, 255, 255], "shape": False})
        _seed_search_decision(conn, "JointCov", b3, {"kind": "paint", "fill": [255, 255, 255], "shape": False})

        # Uncovered line directly ABOVE the paint regions (gap < region height -> negative iy1 - ry0 if unguarded).
        above_line = (100, 250, 300, 285)
        covered_line = (65, 304, 335, 340)
        _mock_boxes(monkeypatch, [above_line, covered_line])
        (f_mix,) = locate.locate(site.cfg, conn, [_item_for("JointCov", fid, key)], tmp_path / "w1", dest)
        assert f_mix.covered_by == ()
        assert len(f_mix.places) == 1
        assert f_mix.places[0].box[1] < 290

        # Single line < 0.85 covered -> NOT covered.
        _mock_boxes(monkeypatch, [(65, 304, 335, 380)])
        (f_part,) = locate.locate(site.cfg, conn, [_item_for("JointCov", fid, key)], tmp_path / "w2", dest)
        assert f_part.covered_by == ()

        # Joint >= 0.85 coverage attributes d1 and d2 only (b3 has 0 True mask pixels inside [65..335]).
        _mock_boxes(monkeypatch, [covered_line])
        (f_joint,) = locate.locate(site.cfg, conn, [_item_for("JointCov", fid, key)], tmp_path / "w3", dest)
        assert f_joint.covered_by == tuple(sorted((d1, d2)))

        # > MAX_PLACES lines: first 3 covered, 4th uncovered -> returns 4th line.
        _mock_boxes(
            monkeypatch,
            [
                (65, 304, 195, 340),
                (205, 304, 335, 340),
                (100, 304, 300, 340),
                (80, 900, 280, 940),
            ],
        )
        (f_four,) = locate.locate(site.cfg, conn, [_item_for("JointCov", fid, key)], tmp_path / "w4", dest)
        assert f_four.covered_by == ()
        assert len(f_four.places) == 1
        assert f_four.places[0].box[1] >= 895


@budget(load="db")
def test_locate_cut_above_region_miss_and_degenerate_geometry_catches(site, tmp_path, monkeypatch):
    """Stacked line above cut band skips cleanly; ValueError in collector or placement_coverage never aborts batch."""
    page = np.full((1200, 400, 3), 255, np.uint8)
    # Distinct non-overlapping cut anchor (left) and paint mark (right) so badges.find matches both simultaneously.
    s_cut = np.full((44, 140, 3), 30, np.uint8)
    for x in range(0, 140, 12):
        s_cut[:, x : x + 6] = 200
    s_paint = np.full((44, 140, 3), 30, np.uint8)
    for y in range(0, 44, 8):
        s_paint[y : y + 4, :] = 190
    s_paint[6:12, 10:130] = RED
    page[300:344, 40:180] = s_cut
    page[300:344, 210:350] = s_paint
    cbz = config.abs_path(site.cfg["paths"]["library"]) / "Degenerate" / "Degenerate.cbz"
    write_cbz(cbz, [("000.png", page)])
    cbadge, pt, pb = badges.make_cut_template(page, 290, 354, 400, box=(40, 300, 180, 344))
    pbadge = badges.make(page, (206, 296, 354, 348), 400, (255, 255, 255))
    dest = tmp_path / "dest"
    dest.mkdir()
    with closing(db.connect(site.cfg)) as conn:
        fid = publish(conn, site.cfg, cbz)
        key = key_of_red(cbz, tmp_path, "pages")
        _seed_search_decision(conn, "Degenerate", cbadge, {"kind": "cut", "pad_top": pt, "pad_bottom": pb})
        dp = _seed_search_decision(
            conn, "Degenerate", pbadge, {"kind": "paint", "fill": [255, 255, 255], "shape": False}
        )

        # Uncovered line directly above cut band (gap < band height).
        _mock_boxes(monkeypatch, [(100, 250, 300, 285), (215, 305, 345, 339)])
        (f_above,) = locate.locate(site.cfg, conn, [_item_for("Degenerate", fid, key)], tmp_path / "w1", dest)
        assert f_above.covered_by == ()
        assert len(f_above.places) == 1
        assert f_above.places[0].box[1] < 290

        # Per-placement ValueError inside outcome.placement_coverage: cut fails, sibling paint still covers.
        def _boom_cut(*_a, **_kw):
            msg = "bad cut check"
            raise ValueError(msg)

        with monkeypatch.context() as mp:
            mp.setattr(outcome, "cut_rows_blank_outside_mask", _boom_cut)
            _mock_boxes(monkeypatch, [(215, 305, 345, 339)])
            (f_sib,) = locate.locate(site.cfg, conn, [_item_for("Degenerate", fid, key)], tmp_path / "w2", dest)
        assert f_sib.covered_by == (dp,)

        # Page-level ValueError inside collector.finish(): page skipped cleanly, item gets its place.
        def _boom_span(*_a, **_kw):
            msg = "empty span"
            raise ValueError(msg)

        with monkeypatch.context() as mp:
            mp.setattr(propose_lookup, "cut_row_span", _boom_span)
            (f_page,) = locate.locate(site.cfg, conn, [_item_for("Degenerate", fid, key)], tmp_path / "w3", dest)
        assert f_page.covered_by == ()
        assert len(f_page.places) == 1


@budget(load="db")
def test_locate_all_sliver_hits_returns_not_found(site, tmp_path, monkeypatch):
    """If OCR hits are all dropped by SLIVER_SHARE in box_to_pages, locate returns not found (never covered)."""
    page = np.full((1200, 400, 3), 255, np.uint8)
    page[300:344, 100:300] = _textured_stamp()
    cbz = config.abs_path(site.cfg["paths"]["library"]) / "SliverOnly" / "SliverOnly.cbz"
    write_cbz(cbz, [("000.png", page)])
    badge = badges.make(page, (90, 290, 310, 354), 400, None)
    monkeypatch.setattr(canvas, "box_to_pages", lambda *_a, **_kw: [])
    _mock_boxes(monkeypatch, [(110, 305, 290, 339)])
    with closing(db.connect(site.cfg)) as conn:
        fid = publish(conn, site.cfg, cbz)
        _seed_search_decision(conn, "SliverOnly", badge, {"kind": "paint", "fill": None, "shape": False})
        key = key_of_red(cbz, tmp_path, "pages")
        (found,) = locate.locate(site.cfg, conn, [_item_for("SliverOnly", fid, key)], tmp_path / "w", tmp_path)
    assert found.covered_by == ()
    assert found.places == ()
    assert found.reason == "no text line of its unit names a site"


@budget(load="db")
def test_locate_multi_unit_checks_all_matching_units(site, tmp_path, monkeypatch):
    """When 2 units match an item's key, an uncovered or site-less 2nd unit blocks auto-cover."""
    p0 = np.full((1200, 400, 3), 255, np.uint8)
    p0[300:344, 100:300] = _textured_stamp()
    p1 = p0.copy()
    cbz = config.abs_path(site.cfg["paths"]["library"]) / "MultiUnit" / "MultiUnit.cbz"
    write_cbz(cbz, [("000.png", p0), ("001.png", p1)])
    badge = badges.make(p0, (90, 290, 310, 354), 400, (255, 255, 255))
    dest = tmp_path / "dest"
    dest.mkdir()
    with closing(db.connect(site.cfg)) as conn:
        fid = publish(conn, site.cfg, cbz)
        _seed_search_decision(conn, "MultiUnit", badge, {"kind": "paint", "fill": [255, 255, 255], "shape": False})
        key = key_of_red(cbz, tmp_path, "pages")
        # Both units match the exact same key; unit 0 is covered, unit 1 has an uncovered line.
        reads = iter(
            [
                [((110, 5, 290, 39), SITE_LINE)],
                [((110, 5, 290, 39), SITE_LINE), ((80, 500, 280, 540), SITE_LINE)],
            ]
        )
        monkeypatch.setattr(ocr, "boxes", lambda *_a, **_kw: next(reads))
        (f_uncov,) = locate.locate(site.cfg, conn, [_item_for("MultiUnit", fid, key)], tmp_path / "w1", dest)
        assert f_uncov.covered_by == ()
        assert len(f_uncov.places) == 1
        assert f_uncov.places[0].page == 1

        # Unit 0 is covered, unit 1 has no site OCR lines -> conservative not found.
        reads2 = iter(
            [
                [((110, 5, 290, 39), SITE_LINE)],
                [],
            ]
        )
        monkeypatch.setattr(ocr, "boxes", lambda *_a, **_kw: next(reads2))
        (f_nosite,) = locate.locate(site.cfg, conn, [_item_for("MultiUnit", fid, key)], tmp_path / "w2", dest)
        assert f_nosite.covered_by == ()
        assert f_nosite.places == ()
        assert f_nosite.reason == "no text line of another matching unit names a site"


@budget(load="db")
def test_locate_strip_mixed_width_and_cache_reuse(site, tmp_path, monkeypatch):
    """Strip layout with mixed page widths scales templates accurately and caches regions per page."""
    p_narrow = art(42, width=400, height=900)
    p_wide = np.full((1200, 600, 3), 255, np.uint8)
    stamp = _textured_stamp()
    p_wide[300:344, 200:400] = stamp
    cbz = config.abs_path(site.cfg["paths"]["library"]) / "MixedStrip" / "MixedStrip.cbz"
    write_cbz(cbz, [("000.png", p_narrow), ("001.png", p_wide)])
    # Template built at modal canvas width (400) for a mark living on the 600-wide page.
    badge = badges.make(p_wide, (190, 290, 410, 354), 400, (255, 255, 255))
    dest = tmp_path / "dest"
    dest.mkdir()
    with closing(db.connect(site.cfg)) as conn:
        fid = publish(conn, site.cfg, cbz, layout="strip")
        dec = _seed_search_decision(
            conn, "MixedStrip", badge, {"kind": "paint", "fill": [255, 255, 255], "shape": False}
        )
        key = key_of_red(cbz, tmp_path, "strip")
        calls = 0
        real_cov = outcome.placement_coverage

        def _counting_cov(rgb, p, tpl):
            nonlocal calls
            calls += 1
            return real_cov(rgb, p, tpl)

        monkeypatch.setattr(outcome, "placement_coverage", _counting_cov)

        def _read_strip(arr):
            box = ink(np.asarray(arr))
            return [] if box is None else [(box, SITE_LINE)]

        monkeypatch.setattr(ocr, "boxes", lambda arr, *_a, **_kw: _read_strip(arr))
        it1 = _item_for("MixedStrip", fid, key)
        it2 = _item_for("MixedStrip", fid, key)
        f1, f2 = locate.locate(site.cfg, conn, [it1, it2], tmp_path / "w", dest)
    assert f1.covered_by == (dec,)
    assert f2.covered_by == (dec,)
    assert f1.is_strip is True
    assert calls == 1


@budget(load="pure")
def test_place_lines_emits_enriched_cues_and_omits_defaults():
    plain_p = locate.Place(
        2, (10, 20, 30, 40), (920, 940), Path("p-1.png"), (400, 1200), 0.996, (240, 140, 19200), (0, 200)
    )
    art_p = locate.Place(
        3, (10, 20, 30, 40), (920, 940), Path("p-2.png"), (400, 1200), 0.976, (240, 140, 19200), (100, 300)
    )
    # 225x20 interior box -> +8 px per side = 241x36 > 240x140 (exceeds single-box --infill).
    oversized_p = locate.Place(
        5, (20, 20, 245, 40), (0, 20), Path("p-4.png"), (400, 1200), 0.99, (240, 140, 19200), None
    )
    # 180x100 interior box -> +8 px per side = 196x116 (fits w/h individually, padded area 22736 > 19200).
    over_area_p = locate.Place(
        7, (20, 20, 200, 120), (0, 100), Path("p-6.png"), (400, 1200), 0.99, (240, 140, 19200), None
    )
    # 232x20 box touching x0=0 -> clamped left pad gives 240x36 <= 240x140 (does not exceed).
    edge_clamped_p = locate.Place(
        6, (0, 20, 232, 40), (0, 20), Path("p-5.png"), (400, 1200), 0.99, (240, 140, 19200), None
    )
    partial_p = locate.Place(4, (10, 20, 30, 40), (0, 20), Path("p-3.png"), (30, 100), 0.5, None, None)
    assert resolve_run.place_lines(locate.Found((plain_p,), 1, is_strip=False, reason=None)) == [
        (
            "  place: page=2 box=10,20,30,40 page_size=400x1200 ring=99% (plain)"
            " box_size=20x20 max_infill_box=240x140 (padded_area<=19200) unit_rows=0:200 picture=p-1.png"
        )
    ]
    assert resolve_run.place_lines(locate.Found((art_p,), 1, is_strip=True, reason=None)) == [
        (
            "  place: page=3 box=10,20,30,40 strip_rows=920:940 page_size=400x1200"
            " ring=97% (non-plain OCR ring; plain blank refuses <98%)"
            " box_size=20x20 max_infill_box=240x140 (padded_area<=19200) strip_unit_rows=100:300 picture=p-2.png"
        )
    ]
    assert resolve_run.place_lines(locate.Found((oversized_p,), 1, is_strip=False, reason=None)) == [
        (
            "  place: page=5 box=20,20,245,40 page_size=400x1200 ring=99% (plain)"
            " box_size=225x20 (exceeds single-box --infill) max_infill_box=240x140 (padded_area<=19200)"
            " picture=p-4.png"
        )
    ]
    read_original = locate.Found((oversized_p,), 1, is_strip=False, reason=None, undoable=True)
    (wide,) = resolve_run.place_lines(read_original, one_file=True)
    assert "max_infill_box=240x140 (padded_area<=19200) wide_infill_box=360x140 (padded_area<=40000) picture" in wide
    for lines in (
        resolve_run.place_lines(read_original),
        resolve_run.place_lines(read_original._replace(undoable=False), one_file=True),
    ):
        assert "wide_infill_box" not in lines[0], "only for a mark in 1 file that has its original"
    assert resolve_run.place_lines(locate.Found((over_area_p,), 1, is_strip=False, reason=None)) == [
        (
            "  place: page=7 box=20,20,200,120 page_size=400x1200 ring=99% (plain)"
            " box_size=180x100 (exceeds single-box --infill) max_infill_box=240x140 (padded_area<=19200)"
            " picture=p-6.png"
        )
    ]
    assert resolve_run.place_lines(locate.Found((edge_clamped_p,), 1, is_strip=False, reason=None)) == [
        (
            "  place: page=6 box=0,20,232,40 page_size=400x1200 ring=99% (plain)"
            " box_size=232x20 max_infill_box=240x140 (padded_area<=19200) picture=p-5.png"
        )
    ]
    assert resolve_run.place_lines(locate.Found((partial_p,), 1, is_strip=False, reason=None)) == [
        (
            "  place: page=4 box=10,20,30,40 page_size=30x100"
            " ring=50% (non-plain OCR ring; plain blank refuses <98%) picture=p-3.png"
        )
    ]


@budget(load="db", seconds=5)
def test_locate_filters_dossier_removed_lines_with_cover_and_digest_check(site, tmp_path, monkeypatch):
    """Dossier-removed lines are skipped before template coverage only when archive digest matches."""
    mark_plain = (120, 300, 280, 340)
    plain_pg = np.full((1200, 400, 3), 255, np.uint8)
    plain_pg[:, :10] = 60  # continuous side borders keep the whole page 1 unit while the mark's ring stays 100% plain
    plain_pg[:, -10:] = 60
    plain_pg[300:340, 120:280] = RED
    art_pg = marked(71, mark_plain)
    cbz = config.abs_path(site.cfg["paths"]["library"]) / "DossierFilter" / "DossierFilter.cbz"
    write_cbz(cbz, [("000_cover.png", art(70)), ("001.png", plain_pg), ("002.png", art_pg)])
    actual_digest = archive.pages_digest(cbz)
    assert actual_digest is not None
    read_red(monkeypatch, SITE_LINE)
    monkeypatch.setattr(decision_store, "keys_match", lambda _kind, _a, _b: True)
    dest = tmp_path / "dest"
    dest.mkdir()
    with closing(db.connect(site.cfg)) as conn:
        fid = publish(conn, site.cfg, cbz)
        key = key_of_red(cbz, tmp_path, "pages")
        # 1. Matching dossier removes page 1 (archive index 1, after cover index 0) -> only page 2 survives.
        with db.transaction(conn):
            doc = {"edit": {"version": 1, "ops": [{"op": "remove_page", "page": 1, "cause": {"kind": "cleanup"}}]}}
            did = int(
                db.one_row(
                    conn,
                    """INSERT INTO dossier (
                        series_key, content_digest, decided_at,
                        rounds, units, proposals, natures, resolutions, segment_version, document
                    ) VALUES (%s, %s, %s, 1, 2, 0, '{}', '{}', 1, %s) RETURNING id""",
                    ("DossierFilter", actual_digest, db.now(conn), json.dumps(doc)),
                )[0]
            )
            conn.execute("UPDATE published_file SET junk_dossier = %s WHERE id = %s", (did, fid))
        (f_partial,) = locate.locate(site.cfg, conn, [_item_for("DossierFilter", fid, key)], tmp_path / "w1", dest)
        assert [p.page for p in f_partial.places] == [2]
        assert f_partial.places[0].page_size == (400, 1200)
        assert f_partial.places[0].infill_limits == outcome.infill_limits(400, 1200)
        assert f_partial.places[0].ring_frac is not None
        assert f_partial.places[0].ring_frac < badges.RING_MIN
        assert f_partial.places[0].unit_rows == (0, 1200)

        # 2. Matching dossier removing pages 1 and 2 leaves 0 uncovered lines -> not found (dossier reason).
        with db.transaction(conn):
            doc2 = {
                "edit": {
                    "version": 1,
                    "ops": [
                        {"op": "remove_page", "page": 1, "cause": {"kind": "cleanup"}},
                        {"op": "remove_rows", "page": 2, "rows": [250, 400], "cause": {"kind": "cleanup"}},
                    ],
                }
            }
            conn.execute("UPDATE dossier SET document = %s WHERE id = %s", (json.dumps(doc2), did))
        (f_all,) = locate.locate(site.cfg, conn, [_item_for("DossierFilter", fid, key)], tmp_path / "w2", dest)
        assert f_all.places == ()
        assert f_all.covered_by == ()
        assert f_all.reason == "all site lines are already removed in its file's current dossier"

        # 3. Mismatched dossier digest is ignored -> both pages returned again, plain page reports ring >= 98%.
        with db.transaction(conn):
            conn.execute("UPDATE dossier SET content_digest = 'deadbeef' WHERE id = %s", (did,))
        (f_mismatch,) = locate.locate(site.cfg, conn, [_item_for("DossierFilter", fid, key)], tmp_path / "w3", dest)
        assert [p.page for p in f_mismatch.places] == [1, 2]
        assert f_mismatch.places[0].ring_frac is not None
        assert f_mismatch.places[0].ring_frac >= badges.RING_MIN


def keep_picture(cfg, arr: np.ndarray, name: str = "kept") -> str:
    """Keep `arr` as a decision's unit picture; return the folder's name."""
    folder = config.abs_path(cfg["paths"]["candidates"]) / question_store.DECIDED / name
    folder.mkdir(parents=True)
    Image.fromarray(arr).save(folder / "unit.png")
    return name


NO_UNIT_KEY = images.sig_to_str(images.signature(Image.fromarray(art(99, 400, 90))))
PICTURE_MARK = (120, 700, 280, 740)


def locate_by_picture(site, tmp_path: Path, pages: Sequence[np.ndarray], picture: np.ndarray | None, count: int = 1):
    """Locate `count` items whose key matches no unit of a file of `pages`, with a kept picture."""
    cbz = config.abs_path(site.cfg["paths"]["library"]) / "Alpha" / "Alpha.cbz"
    write_cbz(cbz, [(f"{n:03}.png", p) for n, p in enumerate(pages, 1)])
    name = None if picture is None else keep_picture(site.cfg, picture)
    dest = tmp_path / "dest"
    dest.mkdir()
    with closing(db.connect(site.cfg)) as conn:
        fid = publish(conn, site.cfg, cbz)
        items = [item(fid, NO_UNIT_KEY)._replace(decision_images=name)] * count
        return locate.locate(site.cfg, conn, items, tmp_path / "work", dest)


@budget(load="db")
def test_an_item_no_unit_matches_is_found_by_its_kept_picture(site, tmp_path, monkeypatch):
    page = marked(3, PICTURE_MARK)
    shrunk: list[int] = []
    real = locate.cv2.resize
    monkeypatch.setattr(locate.cv2, "resize", lambda im, size, **kw: (shrunk.append(size[0]), real(im, size, **kw))[1])
    pages = [art(2), page, art(4)]
    first, second = locate_by_picture(site, tmp_path, pages, page[500:900], count=2)
    for found in (first, second):
        (place,) = found.places
        assert place.page == 1
        assert np.abs(np.subtract(place.box, PICTURE_MARK)).max() <= 3
    pictures = 2
    assert shrunk.count(locate.PICTURE_W) == len(pages) + pictures, "the file's pages are read for the search once"


@budget(load="db")
@pytest.mark.parametrize("case", ["another picture", "2 places", "no picture", "flat", "taller than every page"])
def test_a_kept_picture_without_exactly_1_place_leaves_the_item_not_found(site, tmp_path, case):
    page = marked(3, PICTURE_MARK)
    pages = [art(2), page, art(4)]
    picture: np.ndarray | None = page[500:900]
    if case == "another picture":
        picture = marked(8, PICTURE_MARK)[500:900]
    elif case == "2 places":
        pages.append(page)
    elif case == "no picture":
        picture = None
    elif case == "flat":
        picture = np.full((400, 400, 3), 128, np.uint8)
    else:
        pages, picture = [p[600:900] for p in pages], page[500:900]
    (found,) = locate_by_picture(site, tmp_path, pages, picture)
    assert found.reason == "no unit of its file matches its key"


@budget(load="db")
def test_only_the_rows_of_the_kept_picture_are_read(site, tmp_path):
    other = (120, 200, 280, 240)
    page = marked(3, other, PICTURE_MARK)  # 1 unit holds both marks
    (found,) = locate_by_picture(site, tmp_path, [art(2), page, art(4)], page[500:900])
    (place,) = found.places
    assert np.abs(np.subtract(place.box, PICTURE_MARK)).max() <= 3


@budget(load="db")
def test_a_kept_picture_without_a_site_line_gives_its_page_and_no_other_mark(site, tmp_path):
    page = marked(3, (120, 200, 280, 240))
    (found,) = locate_by_picture(site, tmp_path, [art(2), page, art(4)], page[500:900])
    assert not found.places
    assert found.reason is not None
    assert "names a site; its kept picture was found on page 1 from page row 500 to 900" in found.reason


@budget(load="db")
def test_a_kept_picture_taller_than_the_part_compared_is_read_whole(site, tmp_path):
    page = marked(3, (120, 1100, 280, 1140))
    (found,) = locate_by_picture(site, tmp_path, [art(2), page, art(4)], page[100:1180])
    assert [p.page for p in found.places] == [1], "the mark lies under the compared rows"


@budget(load="db")
@pytest.mark.parametrize("case", ["another lower part", "over 2 pages"])
def test_a_kept_picture_not_whole_on_1_page_leaves_the_item_not_found(site, tmp_path, case):
    page = marked(3, (120, 1100, 280, 1140))
    if case == "another lower part":
        picture = page[100:1180].copy()
        picture[900:] = art(9)[900:1080]
    else:
        picture = np.concatenate([page[200:], art(4)[:300]])
    (found,) = locate_by_picture(site, tmp_path, [art(2), page, art(4)], picture)
    assert found.reason == "no unit of its file matches its key"


@budget(load="fs")
def test_kept_images_raises_when_the_share_dropped(tmp_path, monkeypatch):
    def dropped(_path, **_kwargs):
        error = WinFileNotFoundError(errno.ENOENT, "bad net path")
        error.winerror = 53
        raise error

    cfg = site_cfg(tmp_path, built=False)
    monkeypatch.setattr(errors.Path, "stat", dropped)
    monkeypatch.setattr(errors.Path, "resolve", lambda path: path)
    with pytest.raises(FileNotFoundError):
        question_store.kept_images(cfg, "kept")


@budget(load="pure")
def test_picture_hits_on_1_page_are_apart_by_half_the_pictures_height():
    page = np.random.default_rng(1).integers(0, 255, (300, locate.PICTURE_W), np.uint8)
    picture = page[100:140].copy()
    assert locate.picture_hits([page], picture) == [(0, 100)], "the rows beside a place are the same place"
    page[200:240] = picture
    assert sorted(locate.picture_hits([page], picture)) == [(0, 100), (0, 200)]


@budget(load="db")
def test_a_picture_found_unit_with_every_line_covered_reports_covered_by(site, tmp_path):
    """A picture-found unit whose site lines are covered by an active template settles with covered_by."""
    page = np.full((1200, 400, 3), 255, np.uint8)
    page[500:660] = art(3)[500:660]
    page[780:900] = art(3)[780:900]
    page[700:744, 100:300] = _textured_stamp()
    cbz = config.abs_path(site.cfg["paths"]["library"]) / "PicCov" / "PicCov.cbz"
    orig = config.abs_path(site.cfg["paths"]["retention"]) / "src" / "PicCov" / "PicCov.cbz"
    write_cbz(cbz, [("000.png", page)])
    write_cbz(orig, [("000.png", page)])
    name = keep_picture(site.cfg, page[500:900], name="pic-cov")
    badge = badges.make(page, (90, 690, 310, 754), 400, None)
    dest = tmp_path / "dest"
    dest.mkdir()
    with closing(db.connect(site.cfg)) as conn:
        fid = publish(conn, site.cfg, cbz)
        dec_id = _seed_search_decision(
            conn, "PicCov", badge, {"kind": "paint", "fill": None, "shape": False, "infill": False}
        )
        it = _item_for("PicCov", fid, NO_UNIT_KEY)._replace(decision_images=name)
        (f_lib,) = locate.locate(site.cfg, conn, [it], tmp_path / "w1", dest)
        assert (f_lib.places, f_lib.total, f_lib.reason) == ((), 0, None)
        assert f_lib.covered_by == (dec_id,)
        assert f_lib.from_original is False
        assert list(dest.iterdir()) == []

        conn.execute("UPDATE published_file SET original = %s WHERE id = %s", (config.to_stored(site.cfg, orig), fid))
        (f_orig,) = locate.locate(site.cfg, conn, [it], tmp_path / "w2", dest)
        assert (f_orig.places, f_orig.total, f_orig.reason) == ((), 0, None)
        assert f_orig.covered_by == (dec_id,)
        assert f_orig.from_original is True
        assert list(dest.iterdir()) == []


@budget(load="db")
def test_a_picture_found_unit_with_all_lines_removed_in_dossier_reports_not_found(site, tmp_path):
    """Non-covered not-found reasons on a picture-found unit still name the picture's page and rows."""
    page = marked(3, PICTURE_MARK)
    cbz = config.abs_path(site.cfg["paths"]["library"]) / "Alpha" / "Alpha.cbz"
    write_cbz(cbz, [("000.png", art(2)), ("001.png", page)])
    digest = archive.pages_digest(cbz)
    assert digest is not None
    name = keep_picture(site.cfg, page[500:900], name="pic-removed")
    dest = tmp_path / "dest"
    dest.mkdir()
    with closing(db.connect(site.cfg)) as conn:
        fid = publish(conn, site.cfg, cbz)
        op = {"op": "remove_rows", "page": 1, "rows": [690, 750], "cause": {"kind": "cleanup"}}
        did = db.one_row(
            conn,
            """INSERT INTO dossier (
                series_key, content_digest, decided_at,
                rounds, units, proposals, natures, resolutions, segment_version, document
            ) VALUES ('Alpha', %s, %s, 1, 1, 0, '{}', '{}', 1, %s) RETURNING id""",
            (digest, db.now(conn), json.dumps({"edit": {"version": 1, "ops": [op]}})),
        )[0]
        conn.execute("UPDATE published_file SET junk_dossier = %s WHERE id = %s", (did, fid))
        it = item(fid, NO_UNIT_KEY)._replace(decision_images=name)
        (found,) = locate.locate(site.cfg, conn, [it], tmp_path / "work", dest)
    assert found.covered_by == ()
    assert found.places == ()
    assert found.reason == (
        "all site lines are already removed in its file's current dossier; "
        "its kept picture was found on page 1 from page row 500 to 900"
    )


@budget(load="db")
def test_a_picture_found_stamp_of_a_rule_still_gives_a_place(site, tmp_path, monkeypatch):
    read_red(monkeypatch, RULE_LINE)
    page = marked(3, PICTURE_MARK)
    real = item
    monkeypatch.setattr(f"{__name__}.item", lambda *a, **kw: real(*a, **kw)._replace(decision_id=41))
    (found,) = locate_by_picture(site, tmp_path, [art(2), page], page[500:900])
    assert found.covered_by == ()
    assert len(found.places) == 1


@budget(load="db")
def test_a_share_gone_during_the_picture_search_ends_the_locate(site, tmp_path, monkeypatch):
    def gone(*_a):
        raise OSError(errno.EIO, "the share is gone")

    monkeypatch.setattr(question_store, "kept_images", gone)
    with pytest.raises(workflow.Unreachable):
        locate_by_picture(site, tmp_path, [art(2)], None)
