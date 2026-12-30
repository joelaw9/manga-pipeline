"""CBZ archives (SPEC "Bad downloads", "Publishing").

Which members are pages and in what order, the content digest, and the deterministic store-mode writer.

A file on the share is written as <name>.part, fsynced and tested, then renamed over its target (and the parent folder
fsynced on POSIX), so a reader never sees half a file and a failed write leaves any existing target untouched.
"""

import hashlib
import os
import re
import shutil
import struct
import sys
import zipfile
import zlib
from collections.abc import Iterable, Sequence
from pathlib import Path, PurePosixPath

from manga_pipeline import errors

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp", ".avif", ".jxl"}
JUNK_NAMES = {".ds_store", "thumbs.db", "desktop.ini"}
JUNK_DIRS = {"__macosx"}
COMICINFO = "ComicInfo.xml"
COVER_STEM = "000_cover"  # the volume cover page (convert.covers inserts it)
FIXED_TIME = (1980, 1, 1, 0, 0, 0)  # every member's date: the same members give byte-identical archives
# What reading an archive that is broken, truncated, CRC-bad or encrypted raises (SPEC "Validation"): such a download
# is a bad download, not a failure of the stage reading it.
UNREADABLE = (zipfile.BadZipFile, zlib.error, EOFError, NotImplementedError, RuntimeError, ValueError, struct.error)
# Kavita's Parser.CoverImageRegex: a page named like this is the archive's cover
COVER_NAME = re.compile(
    r"(?<!back[\s_-])(?<!\(back )(?<!back)(?:^|[^a-zA-Z0-9])(!?cover|folder)(?![a-zA-Z0-9]|s\b)", re.IGNORECASE
)


def is_cover_name(name: str) -> bool:
    """Return whether Kavita would treat this page as the archive's cover (cover.jpg, 000_cover.png, folder.png)."""
    return bool(COVER_NAME.search(PurePosixPath(name.replace("\\", "/")).name))


def natural_key(path: str) -> list[int | str]:
    """Return the natural sort key over a full archive path (matches Kavita's page ordering).

    The extension is compared last, so "1.jpg" < "1.5.jpg" < "2.jpg".
    """
    folder, _, name = path.rpartition("/")
    stem, dot, ext = name.rpartition(".")
    if not dot:
        stem, ext = name, ""
    base = f"{folder}/{stem}" if folder else stem
    return [int(t) if t.isdecimal() else t.lower() for t in re.split(r"(\d+)", base)] + [ext.lower()]


def is_junk(name: str) -> bool:
    """Return whether an archive member is junk: a junk file name (Thumbs.db), under __MACOSX/, or a ._* file."""
    p = PurePosixPath(name.replace("\\", "/"))
    return (
        p.name.lower() in JUNK_NAMES
        or any(part.lower() in JUNK_DIRS for part in p.parts[:-1])
        or p.name.startswith("._")
    )


def _posix(name: str) -> str:
    return name.replace("\\", "/")


def archive_pages(names: Iterable[str]) -> list[str]:
    """Return an archive's page members (names as stored) in natural reading order.

    Image extensions only; directories, junk (__MACOSX/, ._*, Thumbs.db) and ComicInfo.xml dropped. Every reader of an
    archive's pages uses this, so page indexes agree everywhere.
    """
    pages = [
        n
        for n in names
        if not n.endswith("/") and not is_junk(n) and PurePosixPath(_posix(n)).suffix.lower() in IMAGE_EXTS
    ]
    return sorted(pages, key=lambda n: natural_key(_posix(n)))


def is_comicinfo(name: str) -> bool:
    """Return whether an archive member is ComicInfo.xml (exact basename, any case, not junk or a directory)."""
    posix = _posix(name)
    return not posix.endswith("/") and PurePosixPath(posix).name.lower() == COMICINFO.lower() and not is_junk(name)


def same_member(member: str, name: str) -> bool:
    """Return whether member matches name: any non-junk ComicInfo.xml for ComicInfo.xml, else case-insensitive."""
    if name.lower() == COMICINFO.lower():
        return is_comicinfo(member)
    return member.lower() == name.lower()


def comicinfo_member(names: Iterable[str]) -> str | None:
    """Return the archive's ComicInfo.xml member (exact basename, any case, not under junk like __MACOSX/).

    Prefers one at the root; None if absent.
    """
    hits = [n for n in names if is_comicinfo(n)]
    return next((n for n in hits if "/" not in _posix(n)), hits[0] if hits else None)


def sha1(data: bytes) -> str:
    """Return the hex sha1 digest of data."""
    return hashlib.sha1(data, usedforsecurity=False).hexdigest()


def pages_digest(cbz: Path) -> str | None:
    r"""Return the content digest (SPEC "Bad downloads"): sha256 of the ordered page sha1 list, "\n"-joined.

    None when the archive holds no pages (same value as an unreadable archive). Frozen: the `pages_digest` of
    `.optimizer.json` records and the stored content digests compare with it.
    """
    with zipfile.ZipFile(cbz) as z:
        return sha1s_digest([sha1(z.read(n)) for n in archive_pages(z.namelist())])


def sha1s_digest(sha1s: list[str]) -> str | None:
    r"""Return the content digest of pages by their ordered sha1s: sha256 of the list, "\n"-joined, or None if empty."""
    if not sha1s:
        return None
    return hashlib.sha256("\n".join(sha1s).encode()).hexdigest()


def digest_or_none(cbz: Path) -> str | None:
    """pages_digest, or None for an archive that cannot be read or is gone."""
    try:
        return pages_digest(cbz)
    except (*UNREADABLE, FileNotFoundError) as e:
        if errors.dropped_share(e):
            raise
        return None


def read_comicinfo_zip(z: zipfile.ZipFile) -> bytes | None:
    """Return the bytes of the open archive's ComicInfo.xml, or None when it has none."""
    member = comicinfo_member(z.namelist())
    return None if member is None else z.read(member)


def read_comicinfo(cbz: Path) -> bytes | None:
    """Return the bytes of the archive's ComicInfo.xml, or None when it has none."""
    with zipfile.ZipFile(cbz) as z:
        return read_comicinfo_zip(z)


def verify_crcs_zip(z: zipfile.ZipFile, expected: Iterable[tuple[str, int]], message: str) -> None:
    """Raise RuntimeError(message) unless every (name, crc) pair in expected matches the open archive's CRC."""
    got = {i.filename: i.CRC for i in z.infolist()}
    if any(got.get(name) != crc for name, crc in expected):
        raise RuntimeError(message)


def verify_crcs(cbz: Path, expected: Iterable[tuple[str, int]], message: str) -> None:
    """Raise RuntimeError(message) unless every (name, crc) pair in expected matches cbz; closes cbz before raising."""
    with zipfile.ZipFile(cbz) as z:
        verify_crcs_zip(z, expected, message)


_COPY_CHUNK = 1024 * 1024  # 1 MiB sequential stream buffer for staging copy & verification
_EOCD_MIN_SIZE = 22
_EOCD_SIG = b"PK\x05\x06"
_OFFSET_HDR = struct.Struct("<Q")


def _zip_info(name: str) -> zipfile.ZipInfo:
    info = zipfile.ZipInfo(name, FIXED_TIME)
    info.compress_type = zipfile.ZIP_STORED
    info.create_system = 0
    info.external_attr = 0
    return info


def fsync_dir(path: Path) -> None:
    """Flush directory entries of path to disk on POSIX; no-op on Windows."""
    if sys.platform == "win32":
        return
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _write_zip(dest: Path, members: Iterable[tuple[str, bytes]], *, sync: bool = True) -> int:
    with dest.open("wb") as f:
        with zipfile.ZipFile(f, "w", zipfile.ZIP_STORED) as z:
            for name, data in members:
                z.writestr(_zip_info(name), data)
        if sync:
            f.flush()
            os.fsync(f.fileno())
    return dest.stat().st_size


def write_local(dest: Path, members: Iterable[tuple[str, bytes]]) -> int:
    """Write a store-mode CBZ in local scratch directly (caller runs post-check before streaming to staging)."""
    return _write_zip(Path(dest), members, sync=False)


def write(dest: Path, members: Iterable[tuple[str, bytes]]) -> int:
    """Write a store-mode CBZ of members ([(name, bytes)], stored in that order) at dest; return dest's size.

    Fixed date, attributes and system, so the same members give byte-identical archives. Written, fsynced and tested as
    dest.part, then renamed over dest (and the parent folder fsynced on POSIX); a write or test that raises removes
    dest.part and leaves any existing dest untouched.
    """
    dest = Path(dest)
    part = dest.with_name(dest.name + ".part")
    try:
        size = _write_zip(part, members)
        test(part, size)
        part.replace(dest)
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    fsync_dir(dest.parent)
    return size


def _verify_copy(dest: Path, expected_size: int, expected_sha256: str) -> None:
    actual_size = dest.stat().st_size
    if actual_size != expected_size:
        msg = f"{dest} is {actual_size} bytes, expected {expected_size}"
        raise OSError(msg)
    actual = hashlib.sha256()
    with dest.open("rb") as f:
        while chunk := f.read(_COPY_CHUNK):
            actual.update(chunk)
    if actual.hexdigest() != expected_sha256:
        msg = f"{dest}: staged sha256 mismatch after copy"
        raise OSError(msg)


def stream_copy(src: Path, dest: Path) -> int:
    """Stream src to dest via dest.part, verifying dest.part by size and SHA-256 before renaming; return dest's size.

    Flushes and fsyncs dest.part before verification, then fsyncs dest's parent folder on POSIX after renaming.
    """
    src, dest = Path(src), Path(dest)
    part = dest.with_name(dest.name + ".part")
    expected = hashlib.sha256()
    size = 0
    try:
        with src.open("rb") as inp, part.open("wb") as out:
            while chunk := inp.read(_COPY_CHUNK):
                out.write(chunk)
                expected.update(chunk)
                size += len(chunk)
            out.flush()
            os.fsync(out.fileno())
        _verify_copy(part, size, expected.hexdigest())
        part.replace(dest)
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    fsync_dir(dest.parent)
    return size


def pages(cbz: Path) -> list[tuple[str, bytes]]:
    """[(name, bytes)] of an archive's pages in reading order (archive_pages), bytes untouched."""
    with zipfile.ZipFile(cbz) as z:
        return [(n, z.read(n)) for n in archive_pages(z.namelist())]


def _unreadable_comicinfo(error: Exception) -> str:
    return f"ComicInfo.xml cannot be read: {type(error).__name__}: {error}"


def inspect(cbz: Path) -> tuple[list[tuple[str, bytes]], bytes | None, str | None]:
    """Open cbz once and return (page members, ComicInfo.xml bytes or None, ComicInfo read error or None).

    Raises UNREADABLE when the archive or any page member cannot be read; an unreadable ComicInfo.xml member is
    returned as (None, error) so validation can still judge the pages.
    """
    with zipfile.ZipFile(cbz) as z:
        members = [(n, z.read(n)) for n in archive_pages(z.namelist())]
        try:
            ci_bytes = read_comicinfo_zip(z)
            ci_error = None
        except UNREADABLE as e:
            ci_bytes = None
            ci_error = _unreadable_comicinfo(e)
    return members, ci_bytes, ci_error


def inspect_discover(cbz: Path) -> tuple[str | None, bytes | None, str | None]:
    """Open cbz once for discover and return (content_digest or None, ComicInfo.xml bytes or None, read error or None).

    An unreadable archive returns (None, None, read error); an archive whose ComicInfo.xml reads but whose page
    members fail to read still returns its ComicInfo.xml bytes with digest=None so validate can judge it.
    """
    try:
        z = zipfile.ZipFile(cbz)
    except UNREADABLE as e:
        return None, None, _unreadable_comicinfo(e)
    with z:
        try:
            ci_bytes = read_comicinfo_zip(z)
            ci_error = None
        except UNREADABLE as e:
            ci_bytes = None
            ci_error = _unreadable_comicinfo(e)
        try:
            digest: str | None = sha1s_digest([sha1(z.read(n)) for n in archive_pages(z.namelist())])
        except UNREADABLE:
            digest = None
    return digest, ci_bytes, ci_error


def replace_member(cbz: Path, name: str, data: bytes) -> int:
    """Rewrite cbz with member `name` stored last with data; return the new size.

    Replaces any member matching same_member (for ComicInfo.xml, any non-junk ComicInfo.xml at any depth; otherwise
    case-insensitive full path); every other member keeps its bytes and order. Through write, so a crash leaves the old
    archive whole.
    """
    with zipfile.ZipFile(cbz) as z:
        members = [(n, z.read(n)) for n in z.namelist() if not same_member(n, name)]
    return write(cbz, [*members, (name, data)])


def _recover_append(cbz: Path, bak: Path, bak_part: Path) -> None:
    """Restore cbz's original Central Directory tail from a prior crashed append, and remove leftover backup files."""
    bak_part.unlink(missing_ok=True)
    if not errors.exists(bak):
        return
    raw = bak.read_bytes()
    if len(raw) < _OFFSET_HDR.size + _EOCD_MIN_SIZE:
        msg = f"{bak}: truncated central-directory backup ({len(raw)} bytes)"
        raise OSError(msg)
    (old_cd_offset,) = _OFFSET_HDR.unpack_from(raw)
    tail = raw[_OFFSET_HDR.size :]
    if _EOCD_SIG not in tail or old_cd_offset > cbz.stat().st_size:
        msg = f"{bak}: invalid central-directory backup for {cbz}"
        raise OSError(msg)
    with cbz.open("r+b") as f:
        f.seek(old_cd_offset)
        f.truncate(old_cd_offset)
        f.write(tail)
        f.flush()
        os.fsync(f.fileno())
    bak.unlink(missing_ok=True)


def append_member(cbz: Path, name: str, data: bytes) -> int:
    """Append store-mode member `name` to cbz in place with crash-safe Central Directory backup; return new size.

    Produces a byte-identical archive to write([*existing, (name, data)]). If any member matches same_member (for
    ComicInfo.xml, any non-junk ComicInfo.xml at any depth; otherwise case-insensitive full path), falls back to
    replace_member. A crash mid-append leaves <cbz>.cd.bak so the next call restores the original tail before
    appending again.
    """
    cbz = Path(cbz)
    bak = cbz.with_name(cbz.name + ".cd.bak")
    bak_part = cbz.with_name(cbz.name + ".cd.bak.part")
    _recover_append(cbz, bak, bak_part)
    tail = b""
    with cbz.open("rb") as f:
        with zipfile.ZipFile(f, "r") as z:
            exists = any(same_member(n, name) for n in z.namelist())
            old_cd_offset = z.start_dir
        if not exists:
            f.seek(old_cd_offset)
            tail = f.read()
    if exists:
        return replace_member(cbz, name, data)
    try:
        with bak_part.open("wb") as out:
            out.write(_OFFSET_HDR.pack(old_cd_offset))
            out.write(tail)
            out.flush()
            os.fsync(out.fileno())
        bak_part.replace(bak)
        fsync_dir(bak.parent)
    except BaseException:
        bak_part.unlink(missing_ok=True)
        raise
    with cbz.open("r+b") as f:
        with zipfile.ZipFile(f, "a", zipfile.ZIP_STORED) as z:
            z.writestr(_zip_info(name), data)
        f.flush()
        os.fsync(f.fileno())
    size = cbz.stat().st_size
    with zipfile.ZipFile(cbz, "r") as z:
        if z.read(name) != data:
            msg = f"{cbz}: appended member {name} failed verification"
            raise zipfile.BadZipFile(msg)
    bak.unlink(missing_ok=True)
    return size


def test(cbz: Path, size: int) -> None:
    """Raise when cbz is not `size` bytes or fails the zip test (a CRC or a member it cannot read)."""
    actual = cbz.stat().st_size
    if actual != size:
        msg = f"{cbz} is {actual} bytes, expected {size}"
        raise OSError(msg)
    with zipfile.ZipFile(cbz) as z:
        bad = z.testzip()
    if bad is not None:
        msg = f"{cbz}: member {bad} fails its CRC"
        raise zipfile.BadZipFile(msg)


def write_page_files(pages: Sequence[tuple[str, bytes]], work: Path) -> list[Path]:
    """Empty `work` and write `(name, data)` pages as `{i:04d}{suffix.lower()}`; return the written paths."""
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    paths: list[Path] = []
    for i, (name, data) in enumerate(pages):
        path = work / f"{i:04d}{Path(name).suffix.lower()}"
        path.write_bytes(data)
        paths.append(path)
    return paths


def place_new(staged: Path, target: Path) -> None:
    """Place staged at new library path target without overwriting an existing file; crash-safe on retry."""
    if staged.resolve() == target.resolve():
        msg = f"place_new source and target are the same path: {target}"
        raise ValueError(msg)
    try:
        os.link(staged, target)
    except FileExistsError as e:
        if not os.path.samestat(os.lstat(staged), os.lstat(target)):
            raise FileExistsError(e.errno, e.strerror, str(target)) from None
    fsync_dir(target.parent)
    staged.unlink()
    fsync_dir(staged.parent)
