"""retention: removed downloads go through the retention folder and leave it after the period (SPEC "Publishing")."""

import io
import json
import os
import time
import zipfile
from contextlib import closing
from pathlib import Path

import pytest

from manga_pipeline import archive, config, db, retention

from tests.builders import add_series, site_cfg
from tests.timing import budget
from tests.world import cbz


def a_download(cfg, source="Src (EN)", title="Title", name="ch1.cbz"):
    path = config.abs_path(cfg["paths"]["downloads"]) / "mangas" / source / title / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"cbz")
    return path


def with_days(cfg: config.Config, days) -> config.Config:
    return {**cfg, "export": {**cfg["export"], "retention_days": days}}


@budget(load="fs")
def test_put_moves_the_download_under_its_source_and_title_and_touches_it(tmp_path):
    cfg = with_days(site_cfg(tmp_path), 7)
    download = a_download(cfg)
    os.utime(download, (1, 1))
    moved = retention.put(cfg, download)
    kept = config.abs_path(cfg["paths"]["retention"]) / "Src (EN)" / "Title" / "ch1.cbz"
    assert moved == kept, "put says where it kept the download"
    assert not download.exists(), "the download is moved, not copied"
    assert kept.read_bytes() == b"cbz", "the download is moved, not copied"
    assert kept.stat().st_mtime > time.time() - 60, "the period runs from the move"


@budget(load="fs")
def test_put_keeps_every_download_of_1_name(tmp_path):
    cfg = with_days(site_cfg(tmp_path), 7)
    for content in (b"first", b"second", b"third"):
        download = a_download(cfg)
        download.write_bytes(content)
        retention.put(cfg, download)
    folder = config.abs_path(cfg["paths"]["retention"]) / "Src (EN)" / "Title"
    assert {p.name: p.read_bytes() for p in folder.iterdir()} == {
        "ch1.cbz": b"first",
        "ch1 (2).cbz": b"second",
        "ch1 (3).cbz": b"third",
    }, "a later rejected download of the same name never replaces an earlier one"


@budget(load="fs")
def test_put_with_period_0_deletes_and_a_missing_download_counts_as_removed(tmp_path):
    cfg = with_days(site_cfg(tmp_path), 0)
    download = a_download(cfg)
    assert retention.put(cfg, download) is None, "deleted: kept nowhere"
    assert not download.exists()
    assert not any(config.abs_path(cfg["paths"]["retention"]).iterdir()), "period 0 keeps nothing"
    assert retention.put(cfg, download) is None  # gone already: a crash after the delete, before the outcome


@budget(load="fs")
def test_purge_deletes_only_files_past_the_period_and_their_emptied_folders(tmp_path):
    cfg = with_days(site_cfg(tmp_path), 7)
    old, new = a_download(cfg, title="Old"), a_download(cfg, title="New")
    retention.put(cfg, old)
    retention.put(cfg, new)
    root = config.abs_path(cfg["paths"]["retention"])
    stale = root / "Src (EN)" / "Old" / "ch1.cbz"
    old = time.time() - 8 * 86400
    os.utime(stale, (old, old))
    assert retention.purge(cfg) == 1
    assert not (root / "Src (EN)" / "Old").exists(), "an emptied folder goes too"
    assert (root / "Src (EN)" / "New" / "ch1.cbz").exists(), "a file inside its period stays"
    assert root.exists(), "the retention folder itself stays"


def page_cbz(page):
    """Return a 1-page CBZ holding page (bytes)."""
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as z:
        z.writestr("001.png", page)
    return data.getvalue()


@budget(load="fs")
def test_find_returns_the_kept_file_of_a_download_by_its_content_digest(tmp_path):
    cfg = with_days(site_cfg(tmp_path), 7)
    for page in (b"first", b"second"):
        download = a_download(cfg)
        download.write_bytes(page_cbz(page))
        retention.put(cfg, download)
    second = archive.pages_digest(config.abs_path(cfg["paths"]["retention"]) / "Src (EN)" / "Title" / "ch1 (2).cbz")
    assert second is not None, "a CBZ with pages has a content digest"
    kept = retention.find(cfg, download, second)
    assert kept is not None, "a download kept under a taken name is found by its pages"
    assert kept.name == "ch1 (2).cbz", "a download kept under a taken name is found by its pages"
    assert retention.find(cfg, download, "c" * 64) is None, "no kept file has those pages"


@budget(load="fs")
def test_kept_finds_a_download_put_aside_before_a_crash_by_its_content_digest(tmp_path):
    cfg = with_days(site_cfg(tmp_path), 7)
    download = a_download(cfg)
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as z:
        z.writestr("001.png", b"page")
    download.write_bytes(data.getvalue())
    digest = archive.pages_digest(download)
    assert digest is not None, "a CBZ with pages has a content digest"
    moved = retention.put(cfg, download)  # the move done; the crash before its outcome was recorded
    assert retention.kept(cfg, download, digest) == moved, "the retry finds the kept file by its pages"
    assert retention.kept(cfg, download, "0" * 64) is None, "never another download of its name"


@budget(load="fs")
def test_put_library_keeps_every_version_of_1_name_and_respects_zero_days(tmp_path):
    """put_library numbers colliding versions (2), (3) under library-files/ and returns None at 0 days."""
    cfg = with_days(site_cfg(tmp_path), 7)
    lib_file = config.abs_path(cfg["paths"]["library"]) / "Alpha" / "Ch.1.cbz"
    lib_file.parent.mkdir(parents=True, exist_ok=True)
    for content in (b"v1", b"v2", b"v3"):
        tmp_file = lib_file.with_suffix(".cbz.new")
        tmp_file.write_bytes(content)
        tmp_file.replace(lib_file)
        retention.put_library(cfg, lib_file)
    folder = config.abs_path(cfg["paths"]["retention"]) / "library-files" / "Alpha"
    assert {p.name: p.read_bytes() for p in folder.iterdir()} == {
        "Ch.1.cbz": b"v1",
        "Ch.1 (2).cbz": b"v2",
        "Ch.1 (3).cbz": b"v3",
    }, "each replaced library version keeps its own collision-numbered link"
    assert retention.put_library(with_days(cfg, 0), lib_file) is None, "period 0 links nothing"


@budget(load="fs")
def test_purge_skips_protected_paths(tmp_path):
    cfg = with_days(site_cfg(tmp_path), 7)
    kept_download = a_download(cfg, title="Protected")
    stale_download = a_download(cfg, title="Expired")
    protected = retention.put(cfg, kept_download)
    expired = retention.put(cfg, stale_download)
    assert protected is not None
    assert expired is not None
    old = time.time() - 8 * 86400
    os.utime(protected, (old, old))
    os.utime(expired, (old, old))
    assert retention.purge(cfg, protected={protected}) == 1
    assert protected.exists(), "a protected retention file is never purged"
    assert not expired.exists(), "an unprotected expired file is purged"


@budget(load="db")
def test_protected_paths_includes_pending_previous_and_purge_preserves_it(tmp_path):
    cfg = with_days(site_cfg(tmp_path), 7)
    lib_file = config.abs_path(cfg["paths"]["library"]) / "Alpha" / "Ch.1.cbz"
    lib_file.parent.mkdir(parents=True, exist_ok=True)
    lib_file.write_bytes(b"old-version")
    kept = retention.put_library(cfg, lib_file)
    assert kept is not None
    old = time.time() - 30 * 86400
    os.utime(kept, (old, old))
    with closing(db.connect(cfg)) as conn:
        sid = add_series(conn, "Alpha")
        with db.transaction(conn):
            conn.execute(
                """INSERT INTO published_file (
                    library_path, series_id, identity, state, origin,
                    pending_path, pending_staged, pending_step, pending_previous
                ) VALUES (
                    'library/Alpha/Ch.1.cbz', %s, '["",null,null,1,""]', 'confirmed', 'pipeline',
                    'library/Alpha/Ch.1.cbz', 'staging/s.cbz', 2, %s
                )""",
                (sid, config.to_stored(cfg, kept)),
            )
        protected = retention.protected_paths(cfg, conn)
        assert kept in protected
        assert retention.purge(cfg, protected=protected) == 0
    assert kept.exists(), "pending_previous is preserved past retention_days until finish settles"


@budget(load="db")
@pytest.mark.parametrize("exact", [True, False])
def test_an_original_waiting_for_an_exact_paint_is_not_purged(tmp_path, exact):
    cfg = with_days(site_cfg(tmp_path), 7)
    with closing(db.connect(cfg)) as conn:
        sid = add_series(conn, "Alpha")
        with db.transaction(conn):
            fid = db.one_row(
                conn,
                """INSERT INTO published_file (library_path, series_id, identity, state, origin, original)
                VALUES ('library/Alpha/Ch.1.cbz', %s, '["",null,null,1,""]', 'confirmed', 'pipeline',
                    'retention/Src/Alpha/c1.cbz') RETURNING id""",
                (sid,),
            )[0]
            geometry = {"kind": "paint", "fill": None, "shape": True, "solid": True, "infill": True}
            decision = db.one_row(
                conn,
                """INSERT INTO decision (series_key, nature, determiner, decided_at, found_by, geometry)
                VALUES ('Alpha', 'junk', 'human', 'now', 'search', %s) RETURNING id""",
                (json.dumps({**geometry, "exact": True} if exact else geometry),),
            )[0]
            conn.execute("INSERT INTO reach VALUES (%s, %s, 'now')", (fid, decision))
        assert retention.protected_stored(conn) == ({"retention/Src/Alpha/c1.cbz"} if exact else set())


@budget(load="fs")
def test_kept_moves_or_finds_on_retry_and_returns_none_at_zero_days(tmp_path):
    """Checks retention.kept moves a download, finds it on retry at retention_days=1, and returns None at 0."""
    cfg1 = with_days(site_cfg(tmp_path), 1)
    dl = a_download(cfg1, name="ch1.cbz")
    dl.write_bytes(cbz(pages=2, seed="kept-test"))
    digest = archive.digest_or_none(dl)
    assert digest is not None

    moved = retention.kept(cfg1, dl, digest)
    assert moved is not None
    assert moved.exists()
    assert not dl.exists()

    # Retry after crash (download already gone) still finds the retained file at retention_days=1
    assert retention.kept(cfg1, dl, digest) == moved

    # At retention_days=0, kept returns None even when a matching file is in retention
    cfg0 = with_days(cfg1, 0)
    assert retention.kept(cfg0, dl, digest) is None


@budget(load="fs")
def test_purge_uses_now_exact_cutoff_removes_nested_dirs_counts_all_and_keeps_root(tmp_path):
    """Verifies purge honors now and exact cutoff, removes nested empty dirs, counts deletions, and keeps root."""
    cfg = with_days(site_cfg(tmp_path), 2)
    root = config.abs_path(cfg["paths"]["retention"])
    now = 1_700_000_000.0
    cutoff = now - 2 * retention.DAY

    nested = root / "src" / "title"
    nested.mkdir(parents=True, exist_ok=True)
    f1, f2 = nested / "a.cbz", nested / "b.cbz"
    f1.write_bytes(b"1")
    f2.write_bytes(b"2")
    os.utime(f1, (cutoff - 1, cutoff - 1))
    os.utime(f2, (cutoff - 1, cutoff - 1))

    keep_dir = root / "src" / "keep"
    keep_dir.mkdir(parents=True, exist_ok=True)
    exact = keep_dir / "exact.cbz"
    exact.write_bytes(b"e")
    os.utime(exact, (cutoff, cutoff))

    # Mix protected and expired files in the same folder so protected skip must continue, not break
    mix_dir = root / "mix"
    mix_dir.mkdir(parents=True, exist_ok=True)
    prot_a, exp_m, prot_z = mix_dir / "a_prot.cbz", mix_dir / "m_exp.cbz", mix_dir / "z_prot.cbz"
    for p in (prot_a, exp_m, prot_z):
        p.write_bytes(b"x")
        os.utime(p, (cutoff - 10, cutoff - 10))

    deleted = retention.purge(cfg, now=now, protected={prot_a, prot_z})
    assert deleted == 3
    assert not nested.exists(), "nested empty directory removed bottom-up"
    assert exact.exists(), "file at exact cutoff mtime is kept"
    assert prot_a.exists()
    assert prot_z.exists()
    assert not exp_m.exists(), "unprotected expired file after protected file is still deleted"

    # Purging remaining files leaves root itself intact and removes all empty parents
    os.utime(exact, (cutoff - 1, cutoff - 1))
    assert retention.purge(cfg, now=now) == 3
    assert root.exists(), "retention root directory itself is never removed"
    assert list(root.iterdir()) == []


@budget(load="fs")
def test_purge_propagates_walk_oserror(tmp_path, monkeypatch):
    """Ensures retention.purge passes on_error=_raise to Path.walk so unreadable folders raise."""
    cfg = with_days(site_cfg(tmp_path), 7)
    config.abs_path(cfg["paths"]["retention"]).mkdir(parents=True, exist_ok=True)

    def failing_walk(_self, *, on_error=None, **_kwargs):
        if on_error is not None:
            on_error(PermissionError("denied"))
        return iter(())

    monkeypatch.setattr(Path, "walk", failing_walk)
    with pytest.raises(PermissionError, match="denied"):
        retention.purge(cfg)
