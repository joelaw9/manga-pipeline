"""CBZ archives (archive; SPEC "Bad downloads", "Publishing").

Kavita's cover rule, natural page order, page and ComicInfo members, sha1, the pages digest, and the store-mode writer
with its member replace and test.
"""

import errno
import hashlib
import os
import struct
import sys
import zipfile
from pathlib import Path

import pytest

from manga_pipeline import archive

from tests import pages as fx
from tests.timing import budget

# cover names (Kavita's Parser.CoverImageRegex)


@budget(load="pure")
@pytest.mark.parametrize(
    ("name", "want"),
    [
        ("cover.jpg", True),
        ("000_cover.avif", True),
        ("folder.png", True),
        ("Chapter 1/cover.webp", True),
        ("Chapter 1\\cover.webp", True),
        ("01-cover.jpg", True),
        ("!cover.jpg", True),
        ("001.jpg", False),
        ("covers.jpg", False),
        ("back_cover.jpg", False),
        ("backcover.jpg", False),
        ("(back cover).jpg", False),
        ("discover.png", False),
        ("coverage.jpg", False),
        ("cover/001.jpg", False),
    ],
    ids=str,
)
def test_kavita_cover_rule(name, want):
    assert archive.is_cover_name(name) is want, (
        "a page named cover / folder (whole word, any prefix but back) is the cover; only the file name counts"
    )


@budget(load="pure")
def test_volume_cover_stem_matches_kavitas_rule():
    assert archive.is_cover_name(archive.COVER_STEM + ".avif"), "the inserted volume cover page is Kavita's cover"


# natural order


@budget(load="pure")
def test_natural_order_matches_reader():
    assert sorted(["10.jpg", "2.jpg", "1.jpg", "000_cover.avif"], key=archive.natural_key) == [
        "000_cover.avif",
        "1.jpg",
        "2.jpg",
        "10.jpg",
    ], "unpadded names must not sort 1, 10, 2"


@budget(load="pure")
def test_extension_is_compared_last():
    assert sorted(["2.jpg", "1.5.JPG", "1.jpg", "1.png"], key=archive.natural_key) == [
        "1.jpg",
        "1.png",
        "1.5.JPG",
        "2.jpg",
    ], '"1.jpg" < "1.5.jpg" < "2.jpg": the extension is not part of the number, compared without case'


@budget(load="pure")
def test_decimal_chapter_files_sort_by_number():
    """Nise Seijo Kuso of the Year: split parts and break notices between the chapters."""
    names = [
        "Flaemes TL_Vol. 2, Ch. 10.1.cbz",
        "Flaemes TL_Vol. 2, Ch. 9.5_ Break Notice Illustration.cbz",
        "Flaemes TL_Vol. 2, Ch. 9.2.cbz",
        "Flaemes TL_Vol. 2, Ch. 9.1.cbz",
    ]
    assert sorted(names, key=archive.natural_key) == [
        "Flaemes TL_Vol. 2, Ch. 9.1.cbz",
        "Flaemes TL_Vol. 2, Ch. 9.2.cbz",
        "Flaemes TL_Vol. 2, Ch. 9.5_ Break Notice Illustration.cbz",
        "Flaemes TL_Vol. 2, Ch. 10.1.cbz",
    ], "decimal chapter files sort by number"


@budget(load="pure")
def test_folder_sorts_before_name():
    assert sorted(["b/1.jpg", "a/10.jpg", "a/9.jpg"], key=archive.natural_key) == ["a/9.jpg", "a/10.jpg", "b/1.jpg"], (
        "pages sort by folder first, then by number"
    )


# archive members


@budget(load="pure")
def test_archive_pages_are_images_in_reading_order_without_junk():
    names = [
        "10.jpg",
        "2.png",
        "ComicInfo.xml",
        "__MACOSX/._2.png",
        "__MACOSX/3.jpg",
        "._1.jpg",
        "Thumbs.db",
        "sub/",
        "notes.txt",
        "sub/1.5.webp",
        "4.JPEG",
    ]
    assert archive.archive_pages(names) == ["2.png", "4.JPEG", "10.jpg", "sub/1.5.webp"], (
        "image extensions only, natural order; directories, junk and ComicInfo.xml dropped"
    )


@budget(load="pure")
def test_archive_pages_keep_backslash_names_as_stored():
    assert archive.archive_pages(["b\\10.jpg", "b\\2.jpg"]) == ["b\\2.jpg", "b\\10.jpg"], (
        "backslash members are ordered as paths but returned unchanged"
    )


@budget(load="pure")
@pytest.mark.parametrize(
    ("names", "want"),
    [
        (["sub/ComicInfo.xml", "comicinfo.XML"], "comicinfo.XML"),
        (["sub/ComicInfo.xml"], "sub/ComicInfo.xml"),
        (["xComicInfo.xml", "__MACOSX/ComicInfo.xml"], None),
    ],
    ids=["root-first-any-case", "subfolder", "none"],
)
def test_comicinfo_member(names, want):
    assert archive.comicinfo_member(names) == want, (
        "the exact basename, any case, outside junk folders, at the root when there is one there"
    )


# sha1, pages digest, readers


@budget(load="pure")
def test_sha1_of_bytes():
    assert archive.sha1(b"abc") == "a9993e364706816aba3e25717850c26c9cd0d89d", 'the FIPS 180 test vector "abc"'


@pytest.fixture
def page_set():
    return {f"{i:03d}.jpg": fx.jpeg(fx.blob(i)) for i in (1, 2, 3)}


@budget(1.0, load="fs")  # the first page encode of a run pays Pillow's codec import (0.55 s measured)
def test_a_rezipped_copy_matches_by_pages_not_bytes(tmp_path, page_set):
    """A re-download Suwayomi re-zipped (deflated -> stored, ComicInfo rewritten)."""
    a = fx.cbz(tmp_path / "a.cbz", page_set, fx.suwayomi_comicinfo())
    b = fx.cbz(
        tmp_path / "b.cbz", page_set, fx.suwayomi_comicinfo(title="Chapter 1 (fixed)"), method=zipfile.ZIP_STORED
    )
    assert a.read_bytes() != b.read_bytes(), "precondition: the archives differ byte-wise"
    assert archive.pages_digest(a) == archive.pages_digest(b), "same images in the same order give the same digest"


@budget(load="fs")
def test_a_changed_page_changes_the_pages_digest(tmp_path, page_set):
    a = fx.cbz(tmp_path / "a.cbz", page_set, fx.suwayomi_comicinfo())
    c = fx.cbz(tmp_path / "c.cbz", dict(page_set, **{"003.jpg": fx.jpeg(fx.blob(9))}), fx.suwayomi_comicinfo())
    assert archive.pages_digest(a) != archive.pages_digest(c), "page 3 replaced by another image changes the digest"


@budget(load="fs")
def test_pages_digest_is_sha256_of_the_ordered_page_sha1s(tmp_path):
    cbz = fx.cbz(tmp_path / "a.cbz", {"10.jpg": b"ten", "2.jpg": b"two"}, b"<ComicInfo/>")
    want = hashlib.sha256(
        f"{hashlib.sha1(b'two', usedforsecurity=False).hexdigest()}\n"
        f"{hashlib.sha1(b'ten', usedforsecurity=False).hexdigest()}".encode()
    ).hexdigest()
    assert archive.pages_digest(cbz) == want, "sha256 of the page sha1s in reading order, newline-joined"


@budget(load="fs")
def test_pages_are_page_members_in_reading_order(tmp_path):
    cbz = fx.cbz(tmp_path / "a.cbz", {"10.jpg": b"ten", "2.jpg": b"two"}, b"<ComicInfo/>")
    assert archive.pages(cbz) == [("2.jpg", b"two"), ("10.jpg", b"ten")], "pages: (name, bytes) in reading order"


@budget(load="fs")
@pytest.mark.parametrize("comicinfo", [b"<ComicInfo/>", None], ids=["present", "absent"])
def test_read_comicinfo(tmp_path, comicinfo):
    cbz = fx.cbz(tmp_path / "a.cbz", {"1.jpg": b"one"}, comicinfo)
    assert archive.read_comicinfo(cbz) == comicinfo, "the ComicInfo.xml bytes, None when the archive has none"


# write, replace_member, test

MEMBERS = [("002.jpg", b"page two"), ("001.jpg", b"page one"), ("ComicInfo.xml", b"<ComicInfo/>")]


@budget(load="fs")
def test_write_is_byte_identical_for_the_same_members(tmp_path):
    a, b = tmp_path / "a.cbz", tmp_path / "b.cbz"
    archive.write(a, MEMBERS)
    archive.write(b, MEMBERS)
    assert a.read_bytes() == b.read_bytes(), "the same members give byte-identical archives"


@budget(load="fs")
def test_write_stores_members_in_the_given_order(tmp_path):
    dest = tmp_path / "a.cbz"
    size = archive.write(dest, MEMBERS)
    with zipfile.ZipFile(dest) as z:
        infos = z.infolist()
        assert [(i.filename, z.read(i)) for i in infos] == MEMBERS, "members are stored in the given order"
    assert {i.compress_type for i in infos} == {zipfile.ZIP_STORED}, "every member is stored, not deflated"
    assert size == dest.stat().st_size, "write returns the archive's size"


@budget(load="fs")
def test_write_leaves_no_part_file_and_replaces_dest(tmp_path):
    dest = tmp_path / "a.cbz"
    dest.write_bytes(b"old")
    archive.write(dest, MEMBERS)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.cbz"], "the .part file is renamed over dest"
    assert archive.pages(dest) == [("001.jpg", b"page one"), ("002.jpg", b"page two")], "dest holds the new members"


@budget(load="fs")
def test_a_write_that_fails_leaves_no_part_file_and_dest_untouched(tmp_path):
    def members():
        yield MEMBERS[0]
        raise OSError(errno.ENOSPC, "No space left on device")

    dest = tmp_path / "a.cbz"
    dest.write_bytes(b"old")
    with pytest.raises(OSError, match="No space left on device") as e:
        archive.write(dest, members())
    assert e.value.errno == errno.ENOSPC, "the write's own error reaches the caller"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.cbz"], "a failed write removes its .part file"
    assert dest.read_bytes() == b"old", "dest is left as it was"


@budget(load="fs")
def test_replace_member_replaces_without_case_and_stores_it_last(tmp_path):
    cbz = tmp_path / "a.cbz"
    archive.write(cbz, [("001.jpg", b"one"), ("comicinfo.XML", b"<old/>"), ("002.jpg", b"two")])
    size = archive.replace_member(cbz, "ComicInfo.xml", b"<new/>")
    with zipfile.ZipFile(cbz) as z:
        got = [(n, z.read(n)) for n in z.namelist()]
    assert got == [("001.jpg", b"one"), ("002.jpg", b"two"), ("ComicInfo.xml", b"<new/>")], (
        "the member is replaced whatever its case and stored last; the others keep their bytes and order"
    )
    assert size == cbz.stat().st_size, "replace_member returns the new size"


@budget(load="fs")
def test_replace_member_adds_a_missing_member(tmp_path):
    cbz = tmp_path / "a.cbz"
    archive.write(cbz, [("001.jpg", b"one")])
    archive.replace_member(cbz, "ComicInfo.xml", b"<new/>")
    assert archive.read_comicinfo(cbz) == b"<new/>", "a member the archive lacks is added last"


@budget(load="fs")
def test_test_refuses_a_size_mismatch(tmp_path):
    cbz = tmp_path / "a.cbz"
    size = archive.write(cbz, MEMBERS)
    with pytest.raises(OSError, match=f"is {size} bytes, expected {size + 1}"):
        archive.test(cbz, size + 1)


@budget(load="fs")
def test_test_refuses_a_crc_failure(tmp_path):
    cbz = tmp_path / "a.cbz"
    size = archive.write(cbz, [("001.jpg", b"page one")])
    data = cbz.read_bytes()
    cbz.write_bytes(data.replace(b"page one", b"page 0ne"))  # same size, member bytes no longer match their CRC
    with pytest.raises(zipfile.BadZipFile, match=r"001\.jpg"):
        archive.test(cbz, size)


@budget(load="fs")
def test_test_passes_a_sound_archive(tmp_path):
    cbz = tmp_path / "a.cbz"
    with zipfile.ZipFile(cbz, "w", compression=zipfile.ZIP_STORED) as z:
        for name, data in MEMBERS:
            z.writestr(name, data)
    archive.test(cbz, cbz.stat().st_size)


@budget(load="fs")
def test_read_comicinfo_zip_reads_case_insensitively_and_returns_none_when_absent(tmp_path):
    """read_comicinfo_zip returns ComicInfo bytes regardless of case and None when absent."""
    with_ci = tmp_path / "with.cbz"
    archive.write(with_ci, [("001.jpg", b"a"), ("comicinfo.xml", b"<ComicInfo/>")])
    with zipfile.ZipFile(with_ci) as z:
        assert archive.read_comicinfo_zip(z) == b"<ComicInfo/>"

    without_ci = tmp_path / "without.cbz"
    archive.write(without_ci, [("001.jpg", b"a")])
    with zipfile.ZipFile(without_ci) as z:
        assert archive.read_comicinfo_zip(z) is None


@budget(load="fs")
def test_verify_crcs_checks_matches_and_closes_handle_before_raising(tmp_path):
    """verify_crcs passes matching CRCs, raises exact message on mismatch/missing, and closes the file for unlink."""
    cbz = tmp_path / "v.cbz"
    archive.write(cbz, MEMBERS)
    with zipfile.ZipFile(cbz) as z:
        expected = [(i.filename, i.CRC) for i in z.infolist()]
        archive.verify_crcs_zip(z, expected, "should not fail")
        with pytest.raises(RuntimeError, match="bad zip crc"):
            archive.verify_crcs_zip(z, [("001.jpg", expected[0][1] ^ 1)], "bad zip crc")
        with pytest.raises(RuntimeError, match="missing zip member"):
            archive.verify_crcs_zip(z, [("999.jpg", 0)], "missing zip member")
    archive.verify_crcs(cbz, expected, "should not fail")

    with pytest.raises(RuntimeError, match="bad crc"):
        archive.verify_crcs(cbz, [("001.jpg", expected[0][1] ^ 1)], "bad crc")
    cbz.unlink()  # must succeed on Windows (archive handle already closed)
    assert not cbz.exists()

    cbz2 = tmp_path / "v2.cbz"
    archive.write(cbz2, MEMBERS)
    with pytest.raises(RuntimeError, match="missing member"):
        archive.verify_crcs(cbz2, [("999.jpg", 0)], "missing member")


@budget(load="fs")
def test_append_member_is_byte_identical_to_write_and_falls_back_when_present(tmp_path):
    pages_only = [(n, d) for n, d in MEMBERS if n.lower() != archive.COMICINFO.lower()]
    xml1 = b"<ComicInfo><Number>1</Number></ComicInfo>"
    xml2 = b"<ComicInfo><Number>2</Number></ComicInfo>"
    appended = tmp_path / "appended.cbz"
    oracle = tmp_path / "oracle.cbz"
    archive.write(appended, pages_only)
    size = archive.append_member(appended, archive.COMICINFO, xml1)
    archive.write(oracle, [*pages_only, (archive.COMICINFO, xml1)])
    assert size == oracle.stat().st_size
    assert appended.read_bytes() == oracle.read_bytes(), "append_member is byte-identical to archive.write"
    assert not (tmp_path / "appended.cbz.cd.bak").exists()
    assert not (tmp_path / "appended.cbz.cd.bak.part").exists()

    oracle2 = tmp_path / "oracle2.cbz"
    size2 = archive.append_member(appended, archive.COMICINFO, xml2)
    archive.write(oracle2, [*pages_only, (archive.COMICINFO, xml2)])
    assert size2 == oracle2.stat().st_size
    assert appended.read_bytes() == oracle2.read_bytes(), "repeat append falls back to replace_member"


@budget(load="fs")
def test_append_member_recovers_from_mid_append_crash_and_ignores_partial_backup(tmp_path):
    pages_only = [(n, d) for n, d in MEMBERS if n.lower() != archive.COMICINFO.lower()]
    xml = b"<ComicInfo><Number>3</Number></ComicInfo>"
    cbz = tmp_path / "crash.cbz"
    oracle = tmp_path / "oracle.cbz"
    archive.write(cbz, pages_only)
    archive.write(oracle, [*pages_only, (archive.COMICINFO, xml)])

    with zipfile.ZipFile(cbz, "r") as z:
        old_cd = z.start_dir
    raw = cbz.read_bytes()
    bak = tmp_path / "crash.cbz.cd.bak"
    bak.write_bytes(struct.pack("<Q", old_cd) + raw[old_cd:])
    # Simulate a crash mid-append that overwrote the central directory with truncated garbage
    cbz.write_bytes(raw[:old_cd] + b"PK\x03\x04truncated")

    size = archive.append_member(cbz, archive.COMICINFO, xml)
    assert size == oracle.stat().st_size
    assert cbz.read_bytes() == oracle.read_bytes(), "recovers original CD tail and completes append byte-identically"
    assert not bak.exists()

    # Partial .cd.bak.part from a crash before replacing .cd.bak must be ignored without truncating cbz
    cbz2 = tmp_path / "partial.cbz"
    archive.write(cbz2, pages_only)
    bak_part = tmp_path / "partial.cbz.cd.bak.part"
    bak_part.write_bytes(b"partial garbage")
    archive.append_member(cbz2, archive.COMICINFO, xml)
    assert cbz2.read_bytes() == oracle.read_bytes()
    assert not bak_part.exists()


@budget(load="fs")
def test_append_member_preserves_archive_with_comment(tmp_path):
    pages_only = [(n, d) for n, d in MEMBERS if n.lower() != archive.COMICINFO.lower()]
    cbz = tmp_path / "comment.cbz"
    with zipfile.ZipFile(cbz, "w", zipfile.ZIP_STORED) as z:
        for name, data in pages_only:
            z.writestr(name, data)
        z.comment = b"archive comment"
    xml = b"<ComicInfo><Number>4</Number></ComicInfo>"
    archive.append_member(cbz, archive.COMICINFO, xml)
    with zipfile.ZipFile(cbz, "r") as z:
        assert z.testzip() is None
        assert z.comment == b"archive comment"
        assert z.read(archive.COMICINFO) == xml
        assert [(n, z.read(n)) for n in archive.archive_pages(z.namelist())] == sorted(pages_only)


@budget(load="fs")
def test_stream_copy_copies_and_verifies_bytes(tmp_path):
    src = tmp_path / "src.cbz"
    dest = tmp_path / "dest.cbz"
    archive.write_local(src, MEMBERS)
    size = archive.stream_copy(src, dest)
    assert size == src.stat().st_size
    assert dest.read_bytes() == src.read_bytes()
    assert not (tmp_path / "dest.cbz.part").exists()


@budget(load="fs")
@pytest.mark.parametrize(
    ("mutate", "pattern"),
    [
        (lambda data: bytes([data[0] ^ 0xFF, *data[1:]]), "staged sha256 mismatch after copy"),
        (lambda data: data + b"\x00", "bytes, expected"),
    ],
    ids=["byte-flip", "byte-append"],
)
def test_stream_copy_real_verify_copy_catches_tampering(tmp_path, monkeypatch, mutate, pattern):
    src = tmp_path / "src.cbz"
    archive.write(src, MEMBERS)
    dest = tmp_path / "bad.cbz"
    part = tmp_path / "bad.cbz.part"
    real_stat = Path.stat
    tampered = False

    def tamper_on_verify(self, *args, **kwargs):
        nonlocal tampered
        if self == part and not tampered:
            tampered = True
            part.write_bytes(mutate(part.read_bytes()))
        return real_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", tamper_on_verify)
    with pytest.raises(OSError, match=pattern):
        archive.stream_copy(src, dest)
    assert not dest.exists(), "failed verification never replaces dest"
    assert not part.exists(), "failed verification unlinks .part"


@budget(load="fs")
def test_append_member_handles_zip64_and_crash_after_complete_append(tmp_path, monkeypatch):
    pages_only = [(n, d * 50) for n, d in MEMBERS if n.lower() != archive.COMICINFO.lower()]
    xml = b"<ComicInfo><Number>5</Number></ComicInfo>"
    monkeypatch.setattr(zipfile, "ZIP64_LIMIT", 100)
    cbz = tmp_path / "zip64.cbz"
    oracle = tmp_path / "oracle64.cbz"
    archive.write(cbz, pages_only)
    archive.write(oracle, [*pages_only, (archive.COMICINFO, xml)])

    with zipfile.ZipFile(cbz, "r") as z:
        old_cd = z.start_dir
    raw_before = cbz.read_bytes()
    # Crash after ZipFile("a") already appended ComicInfo.xml, leaving .cd.bak behind
    archive.append_member(cbz, archive.COMICINFO, xml)
    bak = tmp_path / "zip64.cbz.cd.bak"
    bak.write_bytes(struct.pack("<Q", old_cd) + raw_before[old_cd:])

    size = archive.append_member(cbz, archive.COMICINFO, xml)
    assert size == oracle.stat().st_size
    assert cbz.read_bytes() == oracle.read_bytes(), "ZIP64 crash recovery after complete append stays byte-identical"
    assert not bak.exists()


@budget(load="fs")
def test_replace_and_append_comicinfo_remove_subfolder_comicinfo(tmp_path):
    """replace_member and append_member remove subfolder ComicInfo.xml copies when writing root ComicInfo.xml."""
    old_xml = b"<ComicInfo><Series>Old</Series></ComicInfo>"
    new_xml = b"<ComicInfo><Series>New</Series></ComicInfo>"
    for mode in ("replace", "append"):
        cbz = tmp_path / f"{mode}.cbz"
        archive.write(
            cbz,
            [
                ("Chapter 1/ComicInfo.xml", old_xml),
                ("Chapter 1/001.jpg", MEMBERS[0][1]),
                ("__MACOSX/._ComicInfo.xml", b"junk"),
            ],
        )
        if mode == "replace":
            archive.replace_member(cbz, archive.COMICINFO, new_xml)
        else:
            archive.append_member(cbz, archive.COMICINFO, new_xml)
        with zipfile.ZipFile(cbz, "r") as z:
            ci_members = [n for n in z.namelist() if n.lower().endswith("comicinfo.xml") and not archive.is_junk(n)]
            assert ci_members == [archive.COMICINFO], f"{mode}: leftover subfolder ComicInfo.xml: {ci_members}"
            assert z.read(archive.COMICINFO) == new_xml
            assert "__MACOSX/._ComicInfo.xml" in z.namelist(), "junk member is untouched"


@budget(load="fs")
def test_write_fsyncs_part_before_replace(tmp_path, monkeypatch):
    """archive.write flushes and fsyncs the .part file before replacing dest."""
    dest = tmp_path / "out.cbz"
    events: list[str] = []
    real_fsync = os.fsync
    real_replace = Path.replace

    def track_fsync(fd):
        events.append("fsync")
        return real_fsync(fd)

    def track_replace(self, target):
        events.append("replace")
        return real_replace(self, target)

    monkeypatch.setattr(os, "fsync", track_fsync)
    monkeypatch.setattr(Path, "replace", track_replace)
    archive.write(dest, MEMBERS)
    assert "fsync" in events, "write must fsync the .part file"
    assert "replace" in events, "write must replace dest"
    assert events.index("fsync") < events.index("replace"), "file fsync must precede replace"


@budget(load="fs")
def test_stream_copy_fsyncs_part_before_replace(tmp_path, monkeypatch):
    """archive.stream_copy flushes and fsyncs the .part file before replacing dest."""
    src = tmp_path / "src.cbz"
    dest = tmp_path / "dest.cbz"
    archive.write_local(src, MEMBERS)
    events: list[str] = []
    real_fsync = os.fsync
    real_replace = Path.replace

    def track_fsync(fd):
        events.append("fsync")
        return real_fsync(fd)

    def track_replace(self, target):
        events.append("replace")
        return real_replace(self, target)

    monkeypatch.setattr(os, "fsync", track_fsync)
    monkeypatch.setattr(Path, "replace", track_replace)
    archive.stream_copy(src, dest)
    assert "fsync" in events, "stream_copy must fsync the .part file"
    assert "replace" in events, "stream_copy must replace dest"
    assert events.index("fsync") < events.index("replace"), "file fsync must precede replace"


@budget(load="fs")
def test_write_tests_part_before_replacing_existing_target(tmp_path, monkeypatch):
    """archive.write tests .part before replacing dest, leaving an existing dest untouched on failure."""
    dest = tmp_path / "existing.cbz"
    dest.write_bytes(b"original-good-target")

    def fail_test(_cbz, _size):
        msg = "corrupt archive"
        raise zipfile.BadZipFile(msg)

    monkeypatch.setattr(archive, "test", fail_test)
    with pytest.raises(zipfile.BadZipFile, match="corrupt archive"):
        archive.write(dest, MEMBERS)
    assert dest.read_bytes() == b"original-good-target", "failed test must leave existing dest untouched"
    assert not (tmp_path / "existing.cbz.part").exists(), "failed test must remove .part"


@budget(load="fs")
def test_stream_copy_verifies_part_before_replacing_existing_target(tmp_path, monkeypatch):
    """archive.stream_copy verifies .part before replacing dest, leaving an existing dest untouched on failure."""
    src = tmp_path / "src.cbz"
    dest = tmp_path / "existing.cbz"
    part = tmp_path / "existing.cbz.part"
    archive.write_local(src, MEMBERS)
    dest.write_bytes(b"original-good-target")
    real_stat = Path.stat
    tampered = False

    def tamper_on_verify(self, *args, **kwargs):
        nonlocal tampered
        if self == part and not tampered:
            tampered = True
            data = part.read_bytes()
            part.write_bytes(bytes([data[0] ^ 0xFF, *data[1:]]))
        return real_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", tamper_on_verify)
    with pytest.raises(OSError, match="staged sha256 mismatch after copy"):
        archive.stream_copy(src, dest)
    assert dest.read_bytes() == b"original-good-target", "failed verify must leave existing dest untouched"
    assert not part.exists(), "failed verify must remove .part"


@budget(load="fs")
def test_fsync_dir_syncs_and_closes_on_posix_and_is_noop_on_windows(tmp_path, monkeypatch):
    """archive.fsync_dir opens, fsyncs, and closes the directory fd on POSIX, and is a no-op on Windows."""
    calls: list[tuple[str, object]] = []

    def fake_open(path, flags):
        calls.append(("open", (Path(path), flags)))
        return 77

    def fake_fsync(fd):
        calls.append(("fsync", fd))

    def fake_close(fd):
        calls.append(("close", fd))

    monkeypatch.setattr(os, "open", fake_open)
    monkeypatch.setattr(os, "fsync", fake_fsync)
    monkeypatch.setattr(os, "close", fake_close)

    monkeypatch.setattr(sys, "platform", "win32")
    archive.fsync_dir(tmp_path)
    assert calls == [], "fsync_dir must be a no-op on Windows"

    monkeypatch.setattr(sys, "platform", "linux")
    archive.fsync_dir(tmp_path)
    assert calls == [("open", (tmp_path, os.O_RDONLY)), ("fsync", 77), ("close", 77)], (
        "fsync_dir opens, fsyncs, and closes the directory on POSIX"
    )

    calls.clear()

    def failing_fsync(fd):
        calls.append(("fsync", fd))
        raise OSError(errno.EIO, "io error")

    monkeypatch.setattr(os, "fsync", failing_fsync)
    with pytest.raises(OSError, match="io error"):
        archive.fsync_dir(tmp_path)
    assert calls == [("open", (tmp_path, os.O_RDONLY)), ("fsync", 77), ("close", 77)], (
        "fsync_dir closes the fd even when os.fsync raises"
    )


def _track_posix_dir_fsync(monkeypatch, folder: Path) -> list[tuple[str, Path]]:
    """Patch POSIX platform and os/Path hooks to record replace and parent-folder fsync events."""
    events: list[tuple[str, Path]] = []
    real_platform = sys.platform
    real_replace = Path.replace
    real_open = os.open
    real_fsync = os.fsync
    real_close = os.close
    dir_fds: set[int] = set()

    def track_replace(self, target):
        events.append(("replace", Path(target)))
        return real_replace(self, target)

    def track_open(path, flags, *args, **kwargs):
        if Path(path) == folder:
            fd = 9001 if real_platform == "win32" else real_open(path, flags, *args, **kwargs)
            dir_fds.add(fd)
            return fd
        return real_open(path, flags, *args, **kwargs)

    def track_fsync(fd):
        if fd in dir_fds:
            events.append(("dir_fsync", folder))
            if real_platform != "win32":
                real_fsync(fd)
            return
        real_fsync(fd)

    def track_close(fd):
        if fd in dir_fds:
            dir_fds.discard(fd)
            if real_platform != "win32":
                real_close(fd)
            return
        real_close(fd)

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(Path, "replace", track_replace)
    monkeypatch.setattr(os, "open", track_open)
    monkeypatch.setattr(os, "fsync", track_fsync)
    monkeypatch.setattr(os, "close", track_close)
    return events


@budget(load="fs")
@pytest.mark.parametrize("mode", ["write", "stream_copy"])
def test_write_and_stream_copy_fsync_parent_folder_after_replace(tmp_path, monkeypatch, mode):
    """archive.write and stream_copy fsync the parent folder on POSIX after replacing dest."""
    src = tmp_path / "src.cbz"
    if mode == "stream_copy":
        archive.write_local(src, MEMBERS)
    dest = tmp_path / f"{mode}.cbz"
    events = _track_posix_dir_fsync(monkeypatch, tmp_path)
    if mode == "write":
        archive.write(dest, MEMBERS)
    else:
        archive.stream_copy(src, dest)
    assert events == [("replace", dest), ("dir_fsync", tmp_path)], (
        f"{mode} must fsync the parent folder after replacing dest on POSIX"
    )


@budget(load="fs")
def test_zero_page_archive_has_no_digest(tmp_path):
    """A 0-page CBZ returns None for its content digest across every digest helper."""
    empty = fx.cbz(tmp_path / "empty.cbz", {}, b"<ComicInfo/>")
    assert archive.sha1s_digest([]) is None, "empty sha1 list has no digest"
    assert archive.pages_digest(empty) is None, "0-page CBZ has no digest"
    assert archive.digest_or_none(empty) is None, "digest_or_none returns None for 0-page CBZ"
    digest, ci_bytes, ci_error = archive.inspect_discover(empty)
    assert digest is None, "inspect_discover returns None digest for 0-page CBZ"
    assert ci_bytes == b"<ComicInfo/>"
    assert ci_error is None


@budget(load="fs")
def test_write_local_skips_fsync(tmp_path, monkeypatch):
    """archive.write_local writes disposable scratch CBZs without calling os.fsync."""
    dest = tmp_path / "scratch.cbz"
    synced: list[int] = []
    monkeypatch.setattr(os, "fsync", synced.append)
    size = archive.write_local(dest, MEMBERS)
    assert size == dest.stat().st_size
    assert synced == [], "write_local must not fsync disposable scratch CBZs"


@budget(load="fs")
def test_append_member_fsyncs_parent_folder_after_backup_replace(tmp_path, monkeypatch):
    """archive.append_member fsyncs the parent folder on POSIX after renaming .cd.bak.part to .cd.bak."""
    pages_only = [(n, d) for n, d in MEMBERS if n.lower() != archive.COMICINFO.lower()]
    cbz = tmp_path / "append_dir.cbz"
    archive.write(cbz, pages_only)
    events = _track_posix_dir_fsync(monkeypatch, tmp_path)
    archive.append_member(cbz, archive.COMICINFO, b"<ComicInfo/>")
    assert events == [("replace", cbz.with_name(cbz.name + ".cd.bak")), ("dir_fsync", tmp_path)], (
        "append_member must fsync the parent folder after placing .cd.bak on POSIX"
    )


@budget(load="fs")
def test_place_new_links_recovers_same_inode_and_refuses_collision(tmp_path):
    """place_new hard-links without overwriting, recovers when staged and target share an inode, and rejects clashes."""
    src_dir = tmp_path / "staging"
    dst_dir = tmp_path / "library"
    src_dir.mkdir()
    dst_dir.mkdir()

    # 1. Fresh placement creates target and removes staged
    staged = src_dir / "ch1.cbz"
    target = dst_dir / "Ch.1.cbz"
    staged.write_bytes(b"chapter-1")
    archive.place_new(staged, target)
    assert not staged.exists()
    assert target.read_bytes() == b"chapter-1"

    # 2. Retry after crash between os.link and staged.unlink recovers cleanly
    staged2 = src_dir / "ch2.cbz"
    target2 = dst_dir / "Ch.2.cbz"
    staged2.write_bytes(b"chapter-2")
    os.link(staged2, target2)
    archive.place_new(staged2, target2)
    assert not staged2.exists()
    assert target2.read_bytes() == b"chapter-2"

    # 3. Genuine collision with distinct inode raises FileExistsError leaving both intact
    staged3 = src_dir / "ch3.cbz"
    target3 = dst_dir / "Ch.3.cbz"
    staged3.write_bytes(b"new-chapter-3")
    target3.write_bytes(b"existing-chapter-3")
    with pytest.raises(FileExistsError):
        archive.place_new(staged3, target3)
    assert staged3.read_bytes() == b"new-chapter-3"
    assert target3.read_bytes() == b"existing-chapter-3"
