"""Refusals and share errors at the edges of state and the parts (SPEC "State", "Parts").

A database holding old-form paths is refused, a series folder outside paths.library needs a human, a Windows machine
skips names Windows cannot use, a dropped SMB share is not "a file already gone", and junk review records an
unreachable share.
"""

import errno
import os
import shutil
from contextlib import closing

import pytest

from manga_pipeline import archive, config, db, discovery, errors, kavita_link, retention, workflow
from manga_pipeline.junk import question_store, review_run

from tests import base_cfg
from tests.builders import WinFileNotFoundError, add_chapter, add_series, adopted, one, share_paths, site_cfg
from tests.timing import budget
from tests.world import World


@budget(load="db", seconds=3)
def test_a_database_holding_old_absolute_paths_is_refused(tmp_path, monkeypatch):
    cfg = site_cfg(tmp_path, built=False)
    before = tmp_path / "schema"
    shutil.copytree(
        db.SCHEMA, before, ignore=lambda _, names: [n for n in names if n >= "0118" or n == "0043_concurrency.sql"]
    )
    with monkeypatch.context() as m:
        m.setattr(db, "SCHEMA", before)
        with closing(db.connect(cfg)) as conn:  # a database an older version built and filled
            series_id = add_series(conn, "S")
            with db.transaction(conn):
                conn.execute("UPDATE series SET folder = '/mnt/share/library/S' WHERE id = %s", (series_id,))
    with pytest.raises(db.SchemaError, match=r"stored by an older version.*build a new database"):
        db.connect(cfg)


@budget(load="db", seconds=3)
def test_a_series_folder_outside_the_library_needs_a_human(tmp_path):
    """A Kavita series under a non-library share root (/kavita/staging) hits kavita_link.library_folder."""
    world = World(tmp_path)
    lib_id = world.cfg["kavita"]["library_id"]
    world.kavita.library_folders[lib_id] = "/kavita/staging"
    outside = config.abs_path(world.cfg["paths"]["staging"]) / "Elsewhere"
    outside.mkdir(parents=True, exist_ok=True)
    (outside / "Ch.1.cbz").write_bytes(b"PK\x05\x06" + b"\x00" * 18)
    world.kavita.add_series("Elsewhere", "Elsewhere", library_id=lib_id)
    world.download(world.manga("Elsewhere"), "Chapter 2")
    with closing(db.connect(world.cfg)) as conn:
        discovery.scan(world.context(conn, "intake"))
    ((status, reason, folder),) = world.rows("SELECT status, status_reason, folder FROM series")
    assert status == "needs_human", "held with the folder named"
    assert folder is None, "held with the folder named"
    assert "not under paths.library" in reason, f"expected kavita_link.library_folder rejection, got: {reason!r}"


@budget(load="db")
@pytest.mark.parametrize(
    ("paths", "windows_takes"),
    [
        (("library/Plain", "downloads/mangas/Src (EN)/Plain/Chapter 1.cbz", None), True),
        (("library/Re:Zero", "downloads/mangas/Src (EN)/Re_Zero/Chapter 1.cbz", None), False),
        (("library/Who Am I?", "downloads/mangas/Src (EN)/Who Am I_/Chapter 1.cbz", None), False),
        (("library/Trailing.", "downloads/mangas/Src (EN)/Trailing/Chapter 1.cbz", None), False),
        (("library/Plain", 'downloads/mangas/Src (EN)/Plain/Ch "1".cbz', None), False),
        (("library/Plain", None, "library/Plain/Ch 1?.cbz"), False),
    ],
)
def test_a_windows_machine_skips_names_windows_cannot_use(tmp_path, monkeypatch, paths, windows_takes):
    folder, download, library_path = paths
    cfg = site_cfg(tmp_path)
    with closing(db.connect(cfg)) as conn:
        series_id = add_series(conn, "S")
        with db.transaction(conn):
            conn.execute("UPDATE series SET folder = %s WHERE id = %s", (folder, series_id))
        cid = add_chapter(conn, series_id, "c1", "junk", download_path=download, number=1)
        if library_path is not None:
            with db.transaction(conn):
                fid = db.one_row(
                    conn,
                    """INSERT INTO published_file (series_id, library_path, identity, origin, state)
                    VALUES (%s, %s, '["chapter",null,null,"1",""]', 'library', 'confirmed') RETURNING id""",
                    (series_id, library_path),
                )[0]
                conn.execute("UPDATE chapter SET published_file_id = %s WHERE id = %s", (fid, cid))
        ctx = workflow.context(cfg, conn, "process")
        monkeypatch.setattr(workflow, "_is_windows", lambda: True)
        assert (workflow.claim(ctx, ("junk",)) is not None) == windows_takes
        monkeypatch.setattr(workflow, "_is_windows", lambda: False)
        if not windows_takes:
            assert workflow.claim(ctx, ("junk",)) is not None, "a Linux machine works it"


@budget(load="fs")
def test_a_dropped_smb_share_is_not_a_file_already_gone(tmp_path, monkeypatch):
    present = tmp_path / "a.cbz"
    present.write_bytes(b"x")
    assert errors.exists(present)
    assert not errors.exists(tmp_path / "gone.cbz")

    def dropped(_path, *_a, **_k):
        error = WinFileNotFoundError(errno.ENOENT, "The network name cannot be found")
        error.winerror = 67
        raise error

    cfg = site_cfg(tmp_path, built=False)
    monkeypatch.setattr(os, "stat", dropped)
    with pytest.raises(workflow.Unreachable), workflow.share_errors():
        errors.exists(present)
    with pytest.raises(workflow.Unreachable), workflow.share_errors():  # put aside, never "already gone"
        retention.put(cfg, present)
    monkeypatch.setattr(archive, "pages_digest", dropped)
    with pytest.raises(workflow.Unreachable), workflow.share_errors():  # a digest, never "unreadable"
        archive.digest_or_none(present)


@budget(load="db")
def test_junk_review_records_an_unreachable_share_and_exits_quietly(tmp_path, monkeypatch):
    cfg = adopted(tmp_path)

    def unreachable(_cfg, _conn):
        raise OSError(errno.EIO, "share gone")

    monkeypatch.setattr(question_store, "cleanup", unreachable)
    with closing(db.connect(cfg)) as conn:
        review_run.run(cfg, conn)
        result = one(conn, "SELECT value FROM meta WHERE key = 'junk-review.last_result'")
    assert result == "unreachable: share"


@budget(load="pure")
def test_a_path_with_a_parent_step_is_never_stored(tmp_path):
    cfg = share_paths(base_cfg(), tmp_path / "share")
    with pytest.raises(config.PathError, match=r"'\.\.'"):
        config.to_stored(cfg, tmp_path / "share" / "library" / ".." / "elsewhere")


@budget(load="pure")
@pytest.mark.parametrize("root", ["staging", None])
def test_a_series_folder_under_another_root_or_none_is_refused(tmp_path, root):
    cfg = share_paths(base_cfg(), tmp_path / "share")
    folder = tmp_path / "share" / root / "S" if root else tmp_path / "elsewhere" / "S"
    with pytest.raises(config.PathError):
        kavita_link.library_folder(cfg, folder)
    assert kavita_link.library_folder(cfg, tmp_path / "share" / "library" / "S") == "library/S", "the library is stored"
