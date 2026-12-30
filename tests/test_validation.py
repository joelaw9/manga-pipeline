"""validation.check (SPEC "Validation"): each defect of a download and its outcome, from fixture CBZs."""

import errno
import io
import json
import random
import struct
import zipfile
import zlib
from contextlib import closing
from pathlib import Path

import pytest
from PIL import Image

from manga_pipeline import (
    archive,
    db,
    discovery,
    errors,
    images,
    intake,
    measures,
    rewrite_covers,
    validation,
    volumes,
    workflow,
)
from manga_pipeline.stages import discover as discover_stage
from manga_pipeline.stages import validate as validate_stage

from tests.pages import ZERO_BYTE, cbz, crc_bad_comicinfo, jpeg, jxl_of_jpeg, manga_page, png
from tests.timing import budget
from tests.world import World
from tests.world import comicinfo as world_comicinfo

KEY = (None, "", "5")


def pages(n=3, seed=0, size=(300, 420)):
    return {f"{i:03}.jpg": jpeg(manga_page(size=size, seed=seed + i)) for i in range(1, n + 1)}


def measured(tmp_path, key, members, name="m.cbz") -> validation.Published:
    """Return a published file of chapter key, with the measurements of a CBZ built from members."""
    path = cbz(tmp_path / name, members)
    m = measures.summary(images.measure_pages(path))
    return {"key": key, "page_phashes": m["page_phashes"], "strip_length": m["strip_length"], "file": name}


@budget(load="fs")
def test_a_sound_download_passes_with_its_measurements(tmp_path):
    verdict = validation.check(cbz(tmp_path / "c.cbz", pages()), KEY, [])
    assert verdict.kind == "ok"
    assert verdict.notes == []
    assert [p["name"] for p in verdict.pages] == ["001.jpg", "002.jpg", "003.jpg"], "every page measured, in order"
    assert all(p["width"] == 300 and p["format"] == images.JPEG for p in verdict.pages)


def _truncated(tmp_path):
    data = cbz(tmp_path / "t.cbz", pages()).read_bytes()
    path = tmp_path / "truncated.cbz"
    path.write_bytes(data[: len(data) // 2])
    return path


def _crc_bad(tmp_path):
    path = cbz(tmp_path / "crc.cbz", {"001.jpg": jpeg(manga_page(seed=1))}, method=zipfile.ZIP_STORED)
    data = bytearray(path.read_bytes())
    data[200] ^= 0xFF  # inside the stored page: its bytes no longer match the CRC
    path.write_bytes(bytes(data))
    return path


def _encrypted(tmp_path):
    path = cbz(tmp_path / "enc.cbz", {"001.jpg": jpeg(manga_page(seed=1))}, method=zipfile.ZIP_STORED)
    data = bytearray(path.read_bytes())
    for sig in (b"PK\x03\x04", b"PK\x01\x02"):  # set the "encrypted" flag in the local and central headers
        at = data.find(sig)
        flag = at + (6 if sig == b"PK\x03\x04" else 8)
        data[flag] |= 0x01
    path.write_bytes(bytes(data))
    return path


@budget(load="fs")
@pytest.mark.parametrize(
    "make",
    [
        _truncated,
        _crc_bad,
        _encrypted,
        lambda t: cbz(t / "empty.cbz", {}),
        lambda t: cbz(t / "zero.cbz", {"001.jpg": jpeg(manga_page(seed=1)), "002.jpg": ZERO_BYTE}),
        lambda t: cbz(t / "undecodable.cbz", {"001.jpg": jpeg(manga_page(seed=1))[:400]}),
        lambda t: cbz(t / "jxl.cbz", {"001.jpg": jpeg(manga_page(seed=1)), "002.jxl": b"\xff\x0a jxl codestream"}),
    ],
    ids=["truncated", "crc", "encrypted", "no pages", "zero-byte page", "undecodable page", "undecodable jxl page"],
)
def test_a_bad_download_is_bad(tmp_path, make):
    verdict = validation.check(make(tmp_path), KEY, [])
    assert verdict.kind == "bad", f"a bad download is re-downloaded, not handed to a person: {verdict}"


@budget(load="fs")
def test_a_decompression_bomb_page_is_a_bad_download(tmp_path):
    """A 16000x16000 (256 MP) PNG header is caught as an unreadable page (bad download)."""

    def chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", 16_000, 16_000, 8, 0, 0, 0, 0)
    bomb = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IEND", b"")
    verdict = validation.check(cbz(tmp_path / "bomb.cbz", {"001.png": bomb}), KEY, [])
    assert verdict.kind == "bad", f"a 256 MP decompression bomb page must be judged bad: {verdict}"
    assert "exceeds limit" in verdict.reason, f"reason must report the pixel limit: {verdict.reason}"


@budget(load="fs")
@pytest.mark.parametrize(
    "page",
    [b"\x00\x01\x02 not an image at all"],
    ids=["unknown"],
)
def test_a_page_of_a_format_the_pipeline_cannot_read_needs_a_human(tmp_path, page):
    verdict = validation.check(cbz(tmp_path / "f.cbz", {"001.jpg": jpeg(manga_page(seed=1)), "002.jpg": page}), KEY, [])
    assert verdict.kind == "human", "another source would not change an unknown format: a person decides"


@budget(load="fs")
def test_a_download_of_jxl_pages_is_read_like_any_other(tmp_path):
    pages = {f"00{i}.jxl": jxl_of_jpeg(jpeg(manga_page(seed=i))) for i in (1, 2)}
    verdict = validation.check(cbz(tmp_path / "f.cbz", pages), KEY, [])
    assert verdict.kind == "ok", f"JPEG XL pages are decoded and checked, not held: {verdict}"


@budget(load="fs")
def test_a_page_with_an_exif_rotation_needs_a_human(tmp_path):
    exif = Image.Exif()
    exif[0x0112] = 6
    rotated = jpeg(manga_page(seed=1), exif=exif.tobytes())
    verdict = validation.check(cbz(tmp_path / "r.cbz", {"001.jpg": rotated}), KEY, [])
    assert verdict.kind == "human"
    assert "orientation 6" in verdict.reason


@budget(load="fs")
def test_duplicate_pages_are_kept_and_noted(tmp_path):
    page = jpeg(manga_page(seed=1))
    members = {"001.jpg": page, "002.jpg": jpeg(manga_page(seed=2)), "003.jpg": page}
    verdict = validation.check(cbz(tmp_path / "d.cbz", members), KEY, [])
    assert verdict.kind == "ok", "a duplicate page is kept"
    assert len(verdict.pages) == 3, "a duplicate page is kept"
    assert verdict.notes == ["duplicate pages: 001.jpg, 003.jpg"]


def _series(tmp_path, n=3):
    """Write n published files of other chapters, each of 3 distinct pages."""
    return [measured(tmp_path, (None, "", str(10 + i)), pages(seed=100 * (i + 1)), f"p{i}.cbz") for i in range(n)]


@budget(load="fs")
def test_a_download_repeating_another_published_chapter_is_mislabelled(tmp_path):
    series = _series(tmp_path)
    copy = cbz(tmp_path / "copy.cbz", pages(seed=200))  # the pages of the 2nd published file
    verdict = validation.check(copy, KEY, series)
    assert verdict.kind == "human"
    assert verdict.reason.startswith("mislabelled")


@budget(load="fs")
def test_the_mislabel_check_waits_for_3_measured_published_files_and_skips_the_same_chapter(tmp_path):
    series = _series(tmp_path)
    copy = cbz(tmp_path / "copy.cbz", pages(seed=200))
    assert validation.check(copy, KEY, series[:2]).kind == "ok", "2 measured files are too few to judge"
    unmeasured: list[validation.Published] = [
        *series[:2],
        {"key": (None, "", "99"), "page_phashes": None, "strip_length": None, "file": "p99.cbz"},
    ]
    assert validation.check(copy, KEY, unmeasured).kind == "ok", "a file with no stored measurements does not count"
    assert validation.check(copy, (None, "", "11"), series).kind == "ok", (
        "a copy of the same chapter (same season, side label and number) is not mislabelled"
    )


@budget(load="fs")
def test_a_short_chapter_is_noted_and_passes(tmp_path):
    def strip(seed, height):
        return {f"{i:03}.png": png(manga_page((100, height), seed=seed + i)) for i in range(1, 4)}  # not blank

    series = [measured(tmp_path, (None, "", str(i)), strip(10 * i, 500), f"s{i}.cbz") for i in range(3)]
    short = cbz(tmp_path / "short.cbz", strip(90, 150))
    verdict = validation.check(short, KEY, series)
    assert verdict.kind == "ok", "a short chapter is published"
    assert len(verdict.notes) == 1
    assert verdict.notes[0].startswith("short: strip length 4500 is 30%")


@budget(load="pure")
def test_chapter_key_is_season_side_label_and_number():
    assert validation.chapter_key('["grp", "2", "side", "5", "title"]') == ("2", "side", "5")


@budget(load="fs")
def test_the_first_page_with_a_defect_decides(tmp_path):
    members = {"001.jpg": b"\x00 unknown format", "002.jpg": ZERO_BYTE}
    assert validation.check(cbz(tmp_path / "a.cbz", members), KEY, []).kind == "human", "page 1 decides: unknown"
    members = {"001.jpg": ZERO_BYTE, "002.jpg": b"\x00 unknown format"}
    assert validation.check(cbz(tmp_path / "b.cbz", members), KEY, []).kind == "bad", "page 1 decides: empty"


@budget(load="fs")
def test_an_exif_orientation_of_0_reads_as_upright(tmp_path):
    exif = Image.Exif()
    exif[0x0112] = 0
    page = jpeg(manga_page(seed=1), exif=exif.tobytes())
    assert validation.check(cbz(tmp_path / "o.cbz", {"001.jpg": page}), KEY, []).kind == "ok"


# ---------------------------------------------------------------- notes


def blank_page(shade):
    """Return a page of 1 shade at manga_page's default size (900 x 1300): blank, no width outlier, no duplicate."""
    return png(Image.new("RGB", (900, 1300), (shade, shade, shade)))


@budget(load="fs")
def test_blank_pages_are_noted_by_name_and_a_cover_named_one_is_left_out(tmp_path):
    pages = {"000_cover.png": blank_page(255), "001.jpg": jpeg(manga_page(seed=1)), "002.png": blank_page(254)}
    pages["003.png"] = blank_page(253)
    verdict = validation.check(cbz(tmp_path / "b.cbz", pages), KEY, [])
    assert verdict.kind == "ok"
    assert verdict.notes == ["blank pages: 002.png, 003.png"], "a blank page is noted; a cover is no page of its own"
    plain = validation.check(cbz(tmp_path / "p.cbz", {"001.jpg": jpeg(manga_page(seed=1))}), KEY, [])
    assert plain.notes == [], "no blank page, no note"


@budget(load="fs")
@pytest.mark.parametrize(
    ("width", "noted"), [(720, True), (1080, True), (810, False)], ids=["20 % narrower", "20 % wider", "10 % narrower"]
)
def test_a_page_far_from_the_median_width_is_noted(tmp_path, width, noted):
    pages = {f"00{i}.jpg": jpeg(manga_page(seed=i)) for i in (1, 2, 3)}
    pages["004.jpg"] = jpeg(manga_page((width, 1300), seed=4))
    pages["000_cover.jpg"] = jpeg(manga_page((600, 1300), seed=5))  # a cover-named page is left out
    verdict = validation.check(cbz(tmp_path / "w.cbz", pages), KEY, [])
    want = ["width outliers: 1 of 4 pages more than 15% from the median width 900"] if noted else []
    assert verdict.notes == want, "more than 15 % from the median width is noted, the cover not counted"


@budget(load="fs")
def test_a_download_of_only_a_cover_named_page_has_no_page_note(tmp_path):
    verdict = validation.check(cbz(tmp_path / "c.cbz", {"cover.jpg": jpeg(manga_page(seed=1))}), KEY, [])
    assert (verdict.kind, verdict.notes) == ("ok", []), "no page left to measure: no note, no error"


@budget(load="fs")
@pytest.mark.parametrize("capped", [True, False])
def test_a_short_capped_strip_says_its_length_cannot_be_trusted(tmp_path, monkeypatch, capped):
    def strip(seed, height):
        return {f"{i:03}.png": png(manga_page((100, height), seed=seed + i)) for i in range(1, 4)}

    series = [measured(tmp_path, (None, "", str(i)), strip(10 * i, 500), f"s{i}.cbz") for i in range(3)]
    if capped:
        monkeypatch.setattr(validation, "WEBP_MAX_SIDE", 150)  # the short chapter's pages reach the limit
    (note,) = validation.check(cbz(tmp_path / "short.cbz", strip(90, 150)), KEY, series).notes
    assert note.startswith("short: strip length 4500 is 30%")
    assert ("so the length cannot be trusted" in note) == capped, "only a page at the limit makes the length unsure"


@budget(load="fs")
@pytest.mark.parametrize(
    ("xml", "why"),
    [
        (b"<ComicInfo><Number>5</Num", "ComicInfo.xml does not parse"),
        (b"", "ComicInfo.xml does not parse"),
        (b'<?xml version="1.0" encoding="bogus"?><ComicInfo/>', "ComicInfo.xml does not parse"),
    ],
    ids=["broken", "empty", "bogus encoding"],
)
def test_a_comicinfo_that_does_not_parse_is_noted_and_kept(tmp_path, xml, why):
    path = cbz(tmp_path / "f.cbz", {"001.jpg": jpeg(manga_page(seed=1))}, comicinfo=xml)
    verdict = validation.check(path, KEY, [])
    assert verdict.kind == "ok", "its fields are ignored; the comicinfo stage writes a new one"
    (note,) = verdict.notes
    assert note.startswith(why)
    assert note.endswith("its fields are ignored")


@budget(load="fs")
def test_a_comicinfo_member_that_fails_its_crc_is_noted_and_kept(tmp_path):
    path = crc_bad_comicinfo(tmp_path / "f.cbz", {"001.jpg": jpeg(manga_page(seed=1))})
    verdict = validation.check(path, KEY, [])
    assert verdict.kind == "ok"
    (note,) = verdict.notes
    assert note.startswith("ComicInfo.xml cannot be read")


@budget(load="fs")
def test_a_comicinfo_with_schema_errors_only_is_not_noted(tmp_path):
    xml = b"<ComicInfo><Unknown>x</Unknown><Number>5</Number></ComicInfo>"
    verdict = validation.check(cbz(tmp_path / "f.cbz", {"001.jpg": jpeg(manga_page(seed=1))}, comicinfo=xml), KEY, [])
    assert (verdict.kind, verdict.notes) == ("ok", []), "it parses: schema errors are the comicinfo stage's"


@budget(load="fs")
def test_validation_check_opens_cbz_once(tmp_path, monkeypatch):
    xml = b"<ComicInfo><Number>5</Number><Title>Awaken</Title></ComicInfo>"
    path = cbz(tmp_path / "f.cbz", {"001.jpg": jpeg(manga_page(seed=1))}, comicinfo=xml)
    opens = 0
    real_zip = zipfile.ZipFile

    def spy_zip(file, *args, **kwargs):
        nonlocal opens
        if str(file) == str(path):
            opens += 1
        return real_zip(file, *args, **kwargs)

    monkeypatch.setattr(zipfile, "ZipFile", spy_zip)
    verdict = validation.check(path, KEY, [])
    assert verdict.kind == "ok"
    assert opens == 1, "validation.check opens the CBZ once for pages, measurement, and ComicInfo.xml"
    assert verdict.comicinfo_fields == {"Number": "5", "Title": "Awaken"}


@budget(load="fs")
def test_validation_check_preserves_pages_and_comicinfo_on_volume_error(tmp_path):
    xml = b"<ComicInfo><Number>5</Number><Title>Keep Me</Title></ComicInfo>"
    series = [measured(tmp_path, (None, "", str(i)), pages(seed=10 * i), f"s{i}.cbz") for i in (1, 2, 5)]
    path = cbz(tmp_path / "f.cbz", pages(seed=50), comicinfo=xml)

    def bad_volume(_p, _fields):
        msg = "volume 2.5 is not a whole number"
        raise volumes.VolumeError(msg)

    verdict = validation.check(path, KEY, series, bad_volume)
    assert verdict.kind == "human"
    assert "2.5" in verdict.reason
    assert len(verdict.pages) == 3, "measured pages preserved on VolumeError"
    assert verdict.comicinfo_fields == {"Number": "5", "Title": "Keep Me"}, "ComicInfo fields preserved on VolumeError"


# ---------------------------------------------------------------- HammingIndex and the published files' measurements


@budget(load="pure")
def test_hamming_index_matches_brute_force_at_exact_boundary():
    idx = validation.HammingIndex(validation.MISLABEL_HAMMING)
    base = 0x0123456789ABCDEF
    assert not idx.matches(base), "empty index matches nothing"
    idx.add(base, "f.cbz")
    idx.add(base, "f.cbz")  # duplicate add is idempotent
    assert idx.matches(base), "exact 0-bit match"
    # Flip 6 bits spread across distinct bands -> still within radius 6.
    six_bits = base ^ (1 << 0) ^ (1 << 10) ^ (1 << 20) ^ (1 << 30) ^ (1 << 40) ^ (1 << 55)
    assert (base ^ six_bits).bit_count() == 6
    assert idx.matches(six_bits), "6-bit difference matches at MISLABEL_HAMMING=6"
    # Flip 7 bits -> outside radius 6.
    seven_bits = six_bits ^ (1 << 63)
    assert (base ^ seven_bits).bit_count() == 7
    assert not idx.matches(seven_bits), "7-bit difference does not match at MISLABEL_HAMMING=6"

    # Random oracle against brute force (500 indexed x 100 queries, including near neighbors).
    rng = random.Random(42)
    pool = [rng.getrandbits(64) for _ in range(500)]
    rand_idx = validation.HammingIndex(validation.MISLABEL_HAMMING)
    for h in pool:
        rand_idx.add(h, "f.cbz")
    queries = [rng.getrandbits(64) for _ in range(50)]
    for i in range(50):
        target = pool[i * 10]
        bits = rng.sample(range(64), i % 9)  # 0..8 bit flips
        mask = 0
        for b in bits:
            mask |= 1 << b
        queries.append(target ^ mask)
    for q in queries:
        want = any((q ^ p).bit_count() <= validation.MISLABEL_HAMMING for p in pool)
        assert bool(rand_idx.matches(q)) == want, f"index disagrees with brute force on {q:#x}"


@budget(2.0, load="fs")
def test_measure_published_matches_measure_pages_and_skips_cover(tmp_path):
    members = {
        "000_cover.jpg": jpeg(manga_page((200, 300), seed=99)),
        "001.jpg": jpeg(manga_page((300, 420), seed=1)),
        "002.png": blank_page(255),
        "003.jpg": jpeg(manga_page((300, 500), seed=2)),
    }
    path = cbz(tmp_path / "lib.cbz", members)
    full = rewrite_covers.content_pages(images.measure_pages(path))
    light = images.measure_published(path, skip=rewrite_covers.is_cover)
    assert measures.summary(light)["page_phashes"] == measures.summary(full)["page_phashes"], (
        "light measurement produces the same non-blank pHashes as measure_pages"
    )
    assert measures.summary(light)["strip_length"] == measures.summary(full)["strip_length"], (
        "light measurement produces the same strip length as measure_pages (000_cover excluded)"
    )


@budget(5.0, load="db")
def test_validate_measures_and_persists_unmeasured_published_files_once(tmp_path, monkeypatch):
    world = World(tmp_path)
    world.kavita_series(
        "Solo Leveling",
        bulk=(
            ("Ch.1.cbz", "Grp_Chapter 1", "1"),
            ("Ch.2.cbz", "Grp_Chapter 2", "2"),
            ("Ch.3.cbz", "Grp_Chapter 3", "3"),
        ),
    )
    manga_id = world.manga("Solo Leveling")
    # Overwrite the 3 library CBZs with distinct real page sets so chapter 2's pages can be matched.
    folder = world.library / "Solo Leveling"
    for i, seed in ((1, 100), (2, 200), (3, 300)):
        cbz(folder / f"Ch.{i}.cbz", pages(n=3, seed=seed))

    # Download chapter 4 carrying chapter 2's exact pages -> must be caught as mislabelled on first validate.
    copy_bytes = cbz(tmp_path / "copy.cbz", pages(n=3, seed=200)).read_bytes()
    world.download(manga_id, "Chapter 4", data=copy_bytes)

    calls: list[str] = []
    real_measure = images.measure_published

    def spy_measure(path, *, skip=lambda _n: False):
        calls.append(path.name)
        return real_measure(path, skip=skip)

    monkeypatch.setattr(images, "measure_published", spy_measure)
    world.run(intake)

    assert sorted(calls) == ["Ch.1.cbz", "Ch.2.cbz", "Ch.3.cbz"], (
        "first validate measures every unmeasured published file of the series once"
    )
    rows = world.rows(
        "SELECT library_path, page_phashes, strip_length, pages_in FROM published_file ORDER BY library_path"
    )
    assert len(rows) == 3, "all 3 bulk published files exist"
    for _path, phashes, length, pages_in in rows:
        assert phashes is not None, "pHashes persisted on published_file"
        assert len(json.loads(phashes)) == 3, "all 3 non-blank page pHashes stored"
        assert length is not None, "strip_length persisted on published_file"
        assert length > 0, "strip_length is positive"
        assert pages_in is None, "pages_in stays NULL so library_copy still treats bulk rows as unstored originals"

    ((stage, status, reason),) = world.rows("SELECT stage, status, last_error FROM chapter")
    assert (stage, status) == ("validate", "needs_human"), "mislabelled download held at validate via R13 measures"
    assert reason is not None, "mislabelled hold records a reason"
    assert reason.startswith("mislabelled"), f"expected mislabelled reason, got {reason!r}"

    # Second validate on the same series: 0 calls to measure_published for already-measured files.
    calls.clear()
    fresh_bytes = cbz(tmp_path / "fresh.cbz", pages(n=3, seed=500)).read_bytes()
    world.download(manga_id, "Chapter 5", data=fresh_bytes)
    world.run(intake)
    assert calls == [], "subsequent validate performs 0 duplicate library CBZ reads"
    ((ch5_stage, ch5_status),) = world.rows("SELECT stage, status FROM chapter WHERE identity LIKE '%\"5\"%'")
    assert (ch5_stage, ch5_status) == ("junk", "ready"), "distinct chapter passes validate after R13 backfill"


@budget(5.0, load="db")
def test_a_cover_only_published_file_is_measured_once_and_counts_for_nothing(tmp_path, monkeypatch):
    world = World(tmp_path)
    bulk = tuple((f"Ch.{i}.cbz", f"Grp_Chapter {i}", str(i)) for i in range(1, 4))
    world.kavita_series("Solo Leveling", bulk=bulk)
    manga_id = world.manga("Solo Leveling")
    folder = world.library / "Solo Leveling"
    for i, seed in ((1, 100), (2, 200)):
        cbz(folder / f"Ch.{i}.cbz", pages(n=3, seed=seed))
    cbz(folder / "Ch.3.cbz", {"000_cover.jpg": jpeg(manga_page(size=(300, 420), seed=300))})
    calls: list[str] = []
    real_measure = images.measure_published

    def spy_measure(path, *, skip=lambda _n: False):
        calls.append(path.name)
        return real_measure(path, skip=skip)

    monkeypatch.setattr(images, "measure_published", spy_measure)
    # 2 files with content and 1 cover-only: fewer than validation.MIN_PUBLISHED count, so neither series check runs
    copy = pages(n=3, seed=200)  # chapter 2's pages: mislabelled, were the check run
    short = pages(n=1, seed=600)  # a third of the others' length: short, were the check run
    for n, members in ((4, copy), (5, short)):
        world.download(manga_id, f"Chapter {n}", data=cbz(tmp_path / f"{n}.cbz", members).read_bytes())
        world.run(intake)
    assert calls.count("Ch.3.cbz") == 1, "measured once: stored as none, never read again"
    assert world.rows(
        "SELECT page_phashes, strip_length FROM published_file WHERE library_path LIKE %s", "%Ch.3.cbz"
    ) == [("[]", 0)], "a file with no content page is stored as measured, with none"
    rows = world.rows("SELECT stage, status, notes FROM chapter ORDER BY id")
    assert [(stage, status) for stage, status, _ in rows] == [("junk", "ready")] * 2, "not held as mislabelled"
    assert not any("short" in (notes or "") for _, _, notes in rows), "not noted short"


@budget(5.0, load="db")
def test_validate_persists_completed_batches_before_propagating_share_error(tmp_path, monkeypatch):
    world = World(tmp_path)
    world.kavita_series(
        "Solo Leveling",
        bulk=(
            ("Ch.1.cbz", "Grp_Chapter 1", "1"),
            ("Ch.2.cbz", "Grp_Chapter 2", "2"),
            ("Ch.3.cbz", "Grp_Chapter 3", "3"),
        ),
    )
    manga_id = world.manga("Solo Leveling")
    folder = world.library / "Solo Leveling"
    for i, seed in ((1, 100), (2, 200), (3, 300)):
        cbz(folder / f"Ch.{i}.cbz", pages(n=2, seed=seed))
    world.download(manga_id, "Chapter 4", data=cbz(tmp_path / "ch4.cbz", pages(n=2, seed=50)).read_bytes())

    monkeypatch.setattr(validate_stage, "MEASURE_BATCH", 2)
    real_zip = zipfile.ZipFile
    lib_opens = 0

    def flaky_zip(file, *args, **kwargs):
        nonlocal lib_opens
        if str(file).startswith(str(folder)):
            lib_opens += 1
            if lib_opens == 3:
                raise OSError(errno.EIO, "share dropped")
        return real_zip(file, *args, **kwargs)

    monkeypatch.setattr(zipfile, "ZipFile", flaky_zip)
    world.run(intake)

    # First batch of 2 persisted even though the 3rd file raised a share error; chapter stays ready at 0 attempts.
    ((measured_count,),) = world.rows("SELECT count(*) FROM published_file WHERE page_phashes IS NOT NULL")
    assert measured_count == 2, "completed batch of 2 persisted before share error on 3rd file"
    ((stage, status, attempts),) = world.rows("SELECT stage, status, attempts FROM chapter")
    assert (stage, status, attempts) == ("validate", "ready", 0), (
        "share OSError inside measure_published propagates as Unreachable, not swallowed"
    )


@budget(5.0, load="db")
def test_validate_skips_missing_and_corrupt_published_files(tmp_path):
    world = World(tmp_path)
    world.kavita_series(
        "Solo Leveling",
        bulk=(
            ("Ch.1.cbz", "Grp_Chapter 1", "1"),
            ("Ch.2.cbz", "Grp_Chapter 2", "2"),
            ("Ch.3.cbz", "Grp_Chapter 3", "3"),
            ("Ch.4.cbz", "Grp_Chapter 4", "4"),
        ),
    )
    manga_id = world.manga("Solo Leveling")
    folder = world.library / "Solo Leveling"
    cbz(folder / "Ch.1.cbz", pages(n=2, seed=100))  # valid
    (folder / "Ch.2.cbz").unlink()  # missing on disk
    (folder / "Ch.3.cbz").write_bytes(b"not a zip at all")  # corrupt (BadZipFile)
    cbz(folder / "Ch.4.cbz", {"000_cover.jpg": jpeg(manga_page((200, 300), seed=9))})  # 0 content pages
    world.download(manga_id, "Chapter 5", data=cbz(tmp_path / "ch5.cbz", pages(n=2, seed=500)).read_bytes())

    world.run(intake)
    by_name = {
        path.rsplit("/", 1)[1]: (phashes is not None, length is not None)
        for path, phashes, length in world.rows("SELECT library_path, page_phashes, strip_length FROM published_file")
    }
    assert by_name == {
        "Ch.1.cbz": (True, True),
        "Ch.2.cbz": (False, False),
        "Ch.3.cbz": (False, False),
        "Ch.4.cbz": (True, True),
    }, "valid and cover-only files are stored (a cover-only one with none) while missing and corrupt ones are skipped"
    ((stage, status),) = world.rows("SELECT stage, status FROM chapter")
    assert (stage, status) == ("junk", "ready"), "unreadable older library files do not block new downloads"
    incidents = world.rows("SELECT kind, item_id, text, fix FROM notification WHERE kind = 'incident'")
    assert len(incidents) == 1, "only the corrupt file queues an incident (missing file does not)"
    _kind, item_id, text, fix = incidents[0]
    corrupt_id = world.rows("SELECT id FROM published_file WHERE library_path LIKE '%Ch.3.cbz'")[0][0]
    assert item_id == corrupt_id
    assert text == f"published file {corrupt_id} (library/Solo Leveling/Ch.3.cbz): unreadable"
    assert "0x" not in text
    assert "on the share" in fix
    assert f"file remove {corrupt_id} --yes" in fix


@budget(5.0, load="db")
def test_validate_skips_unreadable_published_file_once_per_run_and_deduplicates_incident(tmp_path, monkeypatch):
    world = World(tmp_path)
    world.kavita_series("Solo Leveling", bulk=(("Ch.1.cbz", "Grp_Chapter 1", "1"), ("Ch.2.cbz", "Grp_Chapter 2", "2")))
    manga_id = world.manga("Solo Leveling")
    folder = world.library / "Solo Leveling"
    cbz(folder / "Ch.1.cbz", pages(n=2, seed=100))
    (folder / "Ch.2.cbz").write_bytes(b"not a zip")
    world.download(manga_id, "Chapter 3", data=cbz(tmp_path / "ch3.cbz", pages(n=2, seed=300)).read_bytes())
    world.download(manga_id, "Chapter 4", data=cbz(tmp_path / "ch4.cbz", pages(n=2, seed=400)).read_bytes())
    calls: list[str] = []
    real_measure = images.measure_published

    def counting_measure(path, **kw):
        calls.append(Path(path).name)
        return real_measure(path, **kw)

    monkeypatch.setattr(images, "measure_published", counting_measure)
    world.run(intake)
    assert calls.count("Ch.2.cbz") == 1, f"corrupt published file should be read once per run, got {calls}"
    assert len(world.rows("SELECT id FROM notification WHERE kind = 'incident'")) == 1

    # Second run re-encounters Ch.2.cbz once and notification_once keeps 1 row.
    world.download(manga_id, "Chapter 5", data=cbz(tmp_path / "ch5.cbz", pages(n=2, seed=500)).read_bytes())
    calls.clear()
    world.run(intake)
    assert calls.count("Ch.2.cbz") == 1
    assert len(world.rows("SELECT id FROM notification WHERE kind = 'incident'")) == 1


@budget(5.0, load="db")
def test_validate_propagates_share_oserror_wrapped_in_badzipfile(tmp_path, monkeypatch):
    world = World(tmp_path)
    world.kavita_series("Solo Leveling", bulk=(("Ch.1.cbz", "Grp_Chapter 1", "1"),))
    manga_id = world.manga("Solo Leveling")
    cbz(world.library / "Solo Leveling" / "Ch.1.cbz", pages(n=2, seed=100))
    world.download(manga_id, "Chapter 2", data=cbz(tmp_path / "ch2.cbz", pages(n=2, seed=200)).read_bytes())

    real_open = io.open

    class _DroppedStream:
        def __init__(self, path):
            self.name = str(path)

        def seek(self, *_a):
            raise OSError(errno.EIO, "share dropped")

        def tell(self):
            return 0

        def read(self, *_a):
            raise OSError(errno.EIO, "share dropped")

        def close(self):
            pass

    def open_with_drop(file, mode="r", *args, **kwargs):
        if str(file).endswith("Ch.1.cbz") and mode == "rb":
            return _DroppedStream(file)
        return real_open(file, mode, *args, **kwargs)

    monkeypatch.setattr(io, "open", open_with_drop)
    world.run(intake)
    ((stage, status, attempts),) = world.rows("SELECT stage, status, attempts FROM chapter")
    assert (stage, status, attempts) == ("validate", "ready", 0), (
        "zipfile-wrapped share OSError must propagate as Unreachable('share')"
    )
    assert world.rows("SELECT id FROM notification WHERE kind = 'incident'") == []


@budget(5.0, load="db")
def test_validate_reports_pending_path_when_library_file_missing_and_pending_corrupt(tmp_path):
    world = World(tmp_path)
    world.kavita_series("Solo Leveling", bulk=(("Ch.1.cbz", "Grp_Chapter 1", "1"),))
    manga_id = world.manga("Solo Leveling")
    folder = world.library / "Solo Leveling"
    world.download(manga_id, "Chapter 2", data=cbz(tmp_path / "ch2.cbz", pages(n=2, seed=200)).read_bytes())
    world.run(intake)

    (folder / "Ch.1.cbz").unlink()
    pending_rel = "library/Solo Leveling/Ch.1.pending.cbz"
    (folder / "Ch.1.pending.cbz").write_bytes(b"not a zip")
    with closing(db.connect(world.cfg)) as conn, db.transaction(conn):
        conn.execute(
            """UPDATE published_file
            SET pending_path = %s, pending_staged = %s, pending_step = 0, page_phashes = NULL, strip_length = NULL""",
            (pending_rel, "staging/ch1.cbz"),
        )
    world.download(manga_id, "Chapter 3", data=cbz(tmp_path / "ch3.cbz", pages(n=2, seed=300)).read_bytes())

    world.run(intake)
    incidents = world.rows("SELECT item_id, text FROM notification WHERE kind = 'incident'")
    ((pf_id,),) = world.rows("SELECT id FROM published_file")
    assert incidents == [(pf_id, f"published file {pf_id} ({pending_rel}): unreadable")]


@budget(5.0, load="db")
def test_validate_skips_a_published_file_whose_stat_fails(tmp_path, monkeypatch):
    world = World(tmp_path)
    world.kavita_series("Solo Leveling", bulk=tuple((f"Ch.{i}.cbz", f"Grp_Chapter {i}", str(i)) for i in (1, 2)))
    manga_id = world.manga("Solo Leveling")
    folder = world.library / "Solo Leveling"
    for i in (1, 2):
        cbz(folder / f"Ch.{i}.cbz", pages(n=2, seed=100 * i))
    world.download(manga_id, "Chapter 3", data=cbz(tmp_path / "ch3.cbz", pages(n=2, seed=500)).read_bytes())
    real_exists = errors.exists

    def denied(path):
        if str(path).endswith("Ch.2.cbz"):
            raise PermissionError(errno.EACCES, "denied", str(path))
        return real_exists(path)

    monkeypatch.setattr(errors, "exists", denied)
    world.run(intake)
    by_name = {
        path.rsplit("/", 1)[1]: phashes is not None
        for path, phashes in world.rows("SELECT library_path, page_phashes FROM published_file")
    }
    assert by_name == {"Ch.1.cbz": True, "Ch.2.cbz": False}, "a file whose stat fails is skipped, the other stored"
    ((stage, status),) = world.rows("SELECT stage, status FROM chapter")
    assert (stage, status) == ("junk", "ready"), "a non-share stat error on a published file does not stop validate"


@budget(load="pure")
def test_hamming_index_matching_returns_all_files_within_radius():
    """HammingIndex tracks file labels per hash and returns every file within radius bits."""
    idx = validation.HammingIndex(validation.MISLABEL_HAMMING)
    h1 = 0x0123456789ABCDEF
    h2 = 0xFEDCBA9876543210
    idx.add(h1, "p0.cbz")
    idx.add(h1, "p1.cbz")
    idx.add(h2, "p1.cbz")
    assert idx.matches(h1) == {"p0.cbz", "p1.cbz"}, "shared hash returns every file that holds it"
    near_h2 = h2 ^ (1 << 0) ^ (1 << 15) ^ (1 << 40)
    assert idx.matches(near_h2) == {"p1.cbz"}, "within radius returns the matching file"
    assert idx.matches(0x0) == set(), "distant hash returns no files"


@budget(load="fs")
def test_mislabelled_reason_names_top_matched_file_and_count(tmp_path):
    """The mislabelled hold note names the published file with the most matched pages and its count."""
    small = (120, 160)
    series = [
        measured(tmp_path, (None, "", str(10 + i)), pages(seed=100 * (i + 1), size=small), f"p{i}.cbz")
        for i in range(3)
    ]
    p0 = pages(n=3, seed=100, size=small)
    p1 = pages(n=3, seed=200, size=small)
    mixed = {"001.jpg": p1["001.jpg"], "002.jpg": p1["002.jpg"], "003.jpg": p0["001.jpg"]}
    verdict = validation.check(cbz(tmp_path / "mixed.cbz", mixed), KEY, series)
    assert verdict.kind == "human"
    assert verdict.reason == (
        "mislabelled: 3 of 3 non-blank pages repeat pages of other published chapters (most: p1.cbz, 2 page(s))"
    ), "SPEC 'Validation': the note names the published file with the most matched pages and its count"


@budget(5.0, load="db")
def test_validate_stage_mislabelled_note_names_published_library_path(tmp_path):
    """End-to-end validate records the top matched published file's library_path and count on the held chapter."""
    world = World(tmp_path)
    world.kavita_series(
        "Solo Leveling",
        bulk=(
            ("Ch.1.cbz", "Grp_Chapter 1", "1"),
            ("Ch.2.cbz", "Grp_Chapter 2", "2"),
            ("Ch.3.cbz", "Grp_Chapter 3", "3"),
        ),
    )
    manga_id = world.manga("Solo Leveling")
    folder = world.library / "Solo Leveling"
    for i, seed in ((1, 100), (2, 200), (3, 300)):
        cbz(folder / f"Ch.{i}.cbz", pages(n=3, seed=seed))
    copy_bytes = cbz(tmp_path / "copy.cbz", pages(n=3, seed=200)).read_bytes()
    world.download(manga_id, "Chapter 4", data=copy_bytes)
    world.run(intake)
    ((reason,),) = world.rows("SELECT last_error FROM chapter")
    assert reason == (
        "mislabelled: 3 of 3 non-blank pages repeat pages of other published chapters"
        " (most: library/Solo Leveling/Ch.2.cbz, 3 page(s))"
    )


@budget(5.0, load="db")
@pytest.mark.parametrize("verdict_kind", ["ok", "human-rotated", "human-unknown"])
def test_validate_stores_content_digest_and_comicinfo_when_download_changed_after_discover(tmp_path, verdict_kind):
    """A download modified between discover and validate stores validate's digest and ComicInfo for ok and human."""
    world = World(tmp_path)
    world.kavita_series("Solo Leveling", bulk=(("Ch.1.cbz", "Grp_Chapter 1", "1"),))
    manga_id = world.manga("Solo Leveling")
    world.run(intake)  # baseline and metadata check settled
    old_members = {**pages(n=2, seed=10), "ComicInfo.xml": world_comicinfo(Number="2", Title="Before")}
    _, dl_path = world.download(manga_id, "Chapter 2", data=cbz(tmp_path / "old.cbz", old_members).read_bytes())
    with closing(db.connect(world.cfg)) as conn:
        ctx = world.context(conn, "intake")
        discovery.scan(ctx)
        ch = workflow.claim(ctx, ("discover",))
        assert ch is not None
        workflow.work(ctx, ch, discover_stage.run)
    old_digest = archive.digest_or_none(dl_path)
    assert world.rows("SELECT content_digest FROM chapter") == [(old_digest,)], "discover recorded the old digest"

    if verdict_kind == "ok":
        new_members = {**pages(n=2, seed=99), "ComicInfo.xml": world_comicinfo(Number="2", Title="After")}
    elif verdict_kind == "human-rotated":
        exif = Image.Exif()
        exif[274] = 6
        rotated = jpeg(manga_page(seed=99), exif=exif.tobytes())
        new_members = {"001.jpg": rotated, "ComicInfo.xml": world_comicinfo(Number="2", Title="After")}
    else:
        new_members = {"001.jpg": b"not-an-image-bytes", "ComicInfo.xml": world_comicinfo(Number="2", Title="After")}
    cbz(dl_path, new_members)
    new_digest = archive.digest_or_none(dl_path)
    assert new_digest != old_digest, "test setup: replacement bytes must yield a distinct digest"

    world.run(intake)
    ((stage, status, stored_digest, stored_ci),) = world.rows(
        "SELECT stage, status, content_digest, download_comicinfo FROM chapter"
    )
    want_stage, want_status = ("junk", "ready") if verdict_kind == "ok" else ("validate", "needs_human")
    assert (stage, status) == (want_stage, want_status)
    assert stored_digest == new_digest, "validate stores the validated download's content_digest"
    assert stored_ci.get("Title") == "After", "validate stores the validated download's ComicInfo fields"
