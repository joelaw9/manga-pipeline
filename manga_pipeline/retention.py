"""The retention folder (SPEC "Publishing"): every download the pipeline removes goes through here.

`put` moves a download to <paths.retention>/<source>/<title>/<file> (a taken name: the first free
"<stem> (<n>)<suffix>") and touches it, or deletes it when
export.retention_days is 0; `purge` deletes what is older than the period. Both are safe to run again after a crash.
`kept` puts a download and returns where it is kept.
"""

import errno
import glob
import logging
import os
import time
from collections.abc import Collection
from pathlib import Path
from typing import NoReturn

from manga_pipeline import archive, config, db, errors

log = logging.getLogger(__name__)
DAY = 86400


def put(cfg: config.Config, download: Path) -> Path | None:
    """Remove a download (a Path under <paths.downloads>/mangas) the retention way; return where it was moved.

    A download already gone counts as removed (a crash after the move, before its outcome was recorded): None, as for
    one deleted at export.retention_days 0.
    """
    if not errors.exists(download):
        log.info("retention: %s is already gone", download)
        return None
    if cfg["export"]["retention_days"] == 0:
        download.unlink()
        log.info("retention: deleted %s", download)
        return None
    folder = _folder(cfg, download)
    folder.mkdir(parents=True, exist_ok=True)
    target = _unique_target(folder, download)
    os.utime(download)  # the period runs from the move, not from the download; touched first, so a crash keeps it
    download.replace(target)
    log.info("retention: moved %s to %s", download, target)
    return target


def kept(cfg: config.Config, download: Path, content_digest: str) -> Path | None:
    """Put a download the retention way; return where it is kept.

    Where put moved it; else, gone already (a retry after a crash past the move), the kept file with this content
    digest; None when export.retention_days is 0 (deleted) or none is found.
    """
    target = put(cfg, download)
    if target is not None or cfg["export"]["retention_days"] == 0:
        return target
    return find(cfg, download, content_digest)


def find(cfg: config.Config, download: Path, content_digest: str) -> Path | None:
    """Return the file put kept a download as: its name or a taken "<stem> (<n>)<suffix>" with this content digest.

    None when no such file is kept (gone, purged, or an archive that cannot be read).
    """
    folder = _folder(cfg, download)
    if not errors.exists(folder):
        return None
    taken = sorted(folder.glob(f"{glob.escape(download.stem)} (*){glob.escape(download.suffix)}"))
    kept = (p for p in [folder / download.name, *taken] if errors.exists(p))
    return next((p for p in kept if archive.digest_or_none(p) == content_digest), None)


def _unique_target(folder: Path, source: Path) -> Path:
    """Return folder / source.name, or '<stem> (<n>)<suffix>' when earlier copies already exist."""
    target, n = folder / source.name, 1
    while errors.exists(target):
        n += 1
        target = folder / f"{source.stem} ({n}){source.suffix}"
    return target


def _folder(cfg: config.Config, download: Path) -> Path:
    """Return where put keeps a download: <paths.retention>/<source>/<title>/."""
    return config.abs_path(cfg["paths"]["retention"]) / download.parent.parent.name / download.parent.name


def put_library(cfg: config.Config, file: Path) -> Path | None:
    """Keep a library file about to be replaced (SPEC "Retroactive updates") the retention way; return the link.

    The way is a hard link to it under <paths.retention>/library-files/<its folder below the library root>/ (a free
    "(n)" name, as put picks), its retention period starting now; the library keeps the file until the replace.
    Nothing (None) when export.retention_days is 0.
    """
    if cfg["export"]["retention_days"] == 0:
        return None
    root = config.abs_path(cfg["paths"]["library"])
    folder = config.abs_path(cfg["paths"]["retention"]) / "library-files" / file.parent.relative_to(root)
    folder.mkdir(parents=True, exist_ok=True)
    target = _unique_target(folder, file)
    os.link(file, target)
    os.utime(target)  # 1 inode with the library file until the replace: the period runs from now
    log.info("retention: kept %s as %s", file, target)
    return target


def protected_stored(conn: db.Connection) -> set[str]:
    """Return stored retention paths still referenced by open rebuilds, queued restores or pending rewrites.

    Also the original of a file an exact paint (junk/badges.py) waits to reach: it could not be undone without it.
    """
    rows = conn.execute(
        """SELECT f.original FROM chapter c JOIN published_file f ON f.id = c.published_file_id
        WHERE c.status <> 'done' AND f.original IS NOT NULL
            AND starts_with(coalesce(c.download_path, ''), %s) AND f.origin <> 'library'
        UNION
        SELECT previous FROM published_file
        WHERE pending_path IS NOT NULL AND pending_copy->>'restore' = 'true' AND previous IS NOT NULL
        UNION
        SELECT pending_previous FROM published_file
        WHERE pending_path IS NOT NULL AND pending_previous IS NOT NULL
        UNION
        SELECT f.original FROM reach r JOIN published_file f ON f.id = r.published_file_id
        JOIN decision d ON d.id = r.decision_id
        WHERE f.original IS NOT NULL AND d.found_by = 'search' AND d.geometry::jsonb @> '{"exact": true}'""",
        (f"staging/{config.LINK_FOLDER}/",),
    ).fetchall()
    return {str(row[0]) for row in rows}


def protected_paths(cfg: config.Config, conn: db.Connection) -> set[Path]:
    """Return local retention paths still referenced by open rebuilds, queued restores, or pending rewrites."""
    return {config.to_local(cfg, stored) for stored in protected_stored(conn)}


def purge(cfg: config.Config, now: float | None = None, *, protected: Collection[Path] = ()) -> int:
    """Delete retained files older than export.retention_days by modification time, and the folders that leaves empty.

    Paths in `protected` are skipped even when past retention_days. Returns how many files were deleted. A folder that
    cannot be read raises.
    """
    root = config.abs_path(cfg["paths"]["retention"])
    cutoff = (time.time() if now is None else now) - cfg["export"]["retention_days"] * DAY
    keep = set(protected)
    deleted = 0
    for folder, _, files in root.walk(top_down=False, on_error=_raise):
        for name in files:
            path = folder / name
            if path.is_dir() or path in keep:  # a link to a folder, or a file still referenced by open work
                continue
            if path.stat().st_mtime < cutoff:
                path.unlink()
                deleted += 1
        if folder != root and not any(folder.iterdir()):
            try:
                folder.rmdir()
            except OSError as e:
                if e.errno != errno.ENOTEMPTY:  # a put into it since the listing keeps it
                    raise
    if deleted:
        log.info("retention: deleted %d file(s) past %d day(s)", deleted, cfg["export"]["retention_days"])
    return deleted


def _raise(error: OSError) -> NoReturn:
    raise error
