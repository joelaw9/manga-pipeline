"""Queue Weeb Central's official copies of published fan chapters (SPEC "Source review", Official copies).

Weeb Central names a fan upload's download `Unknown_<chapter>` and an official one `Official_<chapter>` (its chapter's
scanlator), and replaces a fan upload with the official one once that is out. For each series a review takes
(`source_review.in_scope`, held by Kavita) linked to a Weeb Central manga in Suwayomi's library, each confirmed
published file whose download was a fan upload is matched to the manga's stored chapter list (never fetched) as
`source replace` matches it; a match whose scanlator is `Official` is listed, unless the file has a chosen copy
(`source replace --take`: a person's choice, which a replace without --take would clear) or the series has a chapter
row of an official copy of that key (in flight, or judged at junk: a later run does not queue it again). The database
is read in 1 snapshot, closed before Suwayomi is asked. Then, unless --dry-run, `source replace SERIES MANGA --file
ID... --yes` runs per series as a command (its locks, preflight and checks), without --take: the better-copy rule
decides at junk. A replace that cannot run (exit 3, a lock held; exit 4, preflight or database) stops the run there:
the series left wait for the next run. While the automation is paused (`state pause`) it does nothing.

Usage, from the project root: python -m scripts.queue_official_copies [--dry-run] [--config PATH]
Exit 0 done or paused, 1 a `source replace` failed (the other series still run), 2 Weeb Central is not installed in
Suwayomi, 3 or 4 as the `source replace` that stopped the run exited.
"""

import argparse
import io
import subprocess
import sys
from collections.abc import Callable, Sequence
from typing import NamedTuple

from manga_pipeline import config, db, names, pause, redownload, settings, source_review, validation
from manga_pipeline.clients import suwayomi
from manga_pipeline.replies.suwayomi import Chapter

SOURCE = "Weeb Central (EN)"
FAN_PREFIX = "Unknown_"  # a fan upload's download name (its scanlator, "Unknown")
OFFICIAL = "Official"  # an official upload's scanlator
OFFICIAL_KEY = "official"  # its scanlator key in an identity (names.identity)
STOPS = (3, 4)  # a replace that could not run: a lock held, preflight or database


class Series(NamedTuple):
    """A series to match: its Weeb Central manga, confirmed published files and its chapters' identities."""

    series_id: int
    manga_id: int
    name: str
    rows: list[db.Row]
    chapters: list[str]


class Found(NamedTuple):
    """A series' published fan files that its Weeb Central manga now lists as official."""

    series_id: int
    manga_id: int
    name: str
    file_ids: list[int]


def official_matches(rows: Sequence[db.Row], listed: Sequence[Chapter], chapters: Sequence[str]) -> list[int]:
    """Return the ids of the fan files among rows (a series' confirmed published files) whose match is official.

    Left out: a file with a chosen copy (take_chapter), and a file whose chapter key has a chapter row (chapters: the
    series' chapter identities) of an official copy.
    """
    tried = {validation.chapter_key(i) for i in chapters if names.read_identity(i)[0] == OFFICIAL_KEY}
    ref = source_review.reference(rows)
    found: list[int] = []
    for r in rows:
        if not (r["source_name"] or "").startswith(FAN_PREFIX) or r["take_chapter"] is not None:
            continue
        if validation.chapter_key(r["identity"]) in tried:
            continue
        hit = redownload.pick_chapter(r["identity"], source_review.number(r["identity"]) or 0.0, ref, listed)
        if hit is not None and (hit["scanlator"] or "").strip() == OFFICIAL:
            found.append(r["id"])
    return found


def read(cfg: config.Config, library: set[int]) -> list[Series] | str:
    """Return the series to match (library: the Weeb Central manga in Suwayomi's library), or the pause's text."""
    with db.read_only_snapshot(cfg) as conn:
        held = pause.paused(conn)
        if held is not None:
            return held
        links = conn.execute(
            "SELECT m.manga_id, s.* FROM suwayomi_manga m JOIN series s ON s.id = m.series_id "
            "WHERE s.status = 'ok' AND s.kavita_series_id IS NOT NULL ORDER BY s.id"
        ).fetchall()
        out: list[Series] = []
        for link in links:
            if link["manga_id"] not in library or not source_review.in_scope(cfg, link):
                continue
            rows = source_review.published(conn, link["id"])
            if not any((r["source_name"] or "").startswith(FAN_PREFIX) for r in rows):
                continue
            chapters = conn.execute("SELECT identity FROM chapter WHERE series_id = %s", (link["id"],)).fetchall()
            out.append(Series(link["id"], link["manga_id"], link["name"], rows, [c["identity"] for c in chapters]))
    return out


def scan(cfg: config.Config, suwa: suwayomi.Suwayomi) -> list[Found] | str:
    """Return every series with fan files to replace, or the pause's text; SystemExit 2 without Weeb Central."""
    source_ids = {s["id"] for s in suwa.sources() if s["displayName"] == SOURCE}
    if not source_ids:
        sys.stderr.write(f"{SOURCE} is not installed in Suwayomi\n")
        raise SystemExit(2)
    series = read(cfg, {m["id"] for m in suwa.library_manga() if m["sourceId"] in source_ids})
    if isinstance(series, str):
        return series
    out: list[Found] = []
    for s in series:
        ids = official_matches(s.rows, suwa.chapters(s.manga_id), s.chapters)
        if ids:
            out.append(Found(s.series_id, s.manga_id, s.name, ids))
    return out


def replace(found: Found, config_path: str | None) -> int:
    """Run `source replace` for 1 series; print its output (its errors on a failure); return its exit code."""
    cmd = [sys.executable, "-m", "manga_pipeline.cli"]
    if config_path is not None:
        cmd += ["--config", config_path]
    cmd += ["source", "replace", str(found.series_id), str(found.manga_id), "--yes"]
    for file_id in found.file_ids:
        cmd += ["--file", str(file_id)]
    done = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
    sys.stdout.write(f"series {found.series_id}: exit {done.returncode}\n{done.stdout}")
    if done.returncode != 0:
        sys.stderr.write(done.stderr)
    sys.stdout.flush()
    return done.returncode


def queue_all(found: Sequence[Found], run: Callable[[Found], int]) -> int:
    """Run each series' replace; return the exit code (STOPS: stopped there; the rest wait for the next run)."""
    failed: list[int] = []
    for f in found:
        code = run(f)
        if code in STOPS:
            sys.stderr.write(f"stopped at series {f.series_id} (exit {code}): the series left wait for the next run\n")
            return code
        if code != 0:
            failed.append(f.series_id)
    if failed:
        sys.stderr.write(f"source replace failed for series {', '.join(map(str, failed))}\n")
        return 1
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Scan, print what was found, and queue it unless --dry-run."""
    for stream in (sys.stdout, sys.stderr):  # series names print on any console, redirected or not
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Queue Weeb Central's official copies of published fan chapters.")
    parser.add_argument("--dry-run", action="store_true", help="list what would be queued; queue nothing")
    parser.add_argument("--config", help="config file (default: config.yaml)")
    args = parser.parse_args(argv)
    dry_run: bool = args.dry_run
    config_path: str | None = args.config
    cfg = settings.load(config.load_machine(config_path))
    found = scan(cfg, suwayomi.from_config(cfg))
    if isinstance(found, str):
        sys.stdout.write(f"automation paused since {found}: nothing done\n")
        return 0
    for f in found:
        sys.stdout.write(f"series {f.series_id} manga {f.manga_id} {f.name}: {len(f.file_ids)} files\n")
    sys.stdout.write(f"{sum(len(f.file_ids) for f in found)} files in {len(found)} series\n")
    sys.stdout.flush()
    if dry_run:
        return 0
    return queue_all(found, lambda f: replace(f, config_path))


if __name__ == "__main__":
    sys.exit(main())
