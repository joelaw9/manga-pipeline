"""Queue Weeb Central's official copies of published fan chapters (SPEC "Source review", step 6: `source replace`).

Weeb Central names a fan upload's download `Unknown_<chapter>` and an official one `Official_<chapter>` (its chapter's
scanlator), and replaces a fan upload with the official one once that is out. For each series in scope linked to a
Weeb Central manga in Suwayomi's library, each confirmed published file whose download was a fan upload is matched to
the manga's stored chapter list (never fetched; Suwayomi's updater keeps it) as `source replace` matches it; a match
whose scanlator is `Official` is listed, unless an official copy of that chapter was handled already (judged at
junk: a later run does not queue a dropped copy again). Then, unless --dry-run, `source replace SERIES MANGA
--file ID... --yes` runs per series as a command (its locks, preflight and checks), without --take: the better-copy
rule decides at junk.

Usage, from the project root: python -m scripts.queue_official_copies [--dry-run] [--config PATH]
Exit 0 done, 1 a `source replace` failed (the other series still run), 2 Weeb Central is not installed in Suwayomi.
"""

import argparse
import subprocess
import sys
from collections.abc import Sequence
from typing import NamedTuple

from manga_pipeline import config, db, names, redownload, source_review, validation, workflow
from manga_pipeline.clients import suwayomi
from manga_pipeline.replies.suwayomi import Chapter

SOURCE = "Weeb Central (EN)"
FAN_PREFIX = "Unknown_"  # a fan upload's download name (its scanlator, "Unknown")
OFFICIAL = "Official"  # an official upload's scanlator
OFFICIAL_KEY = "official"  # its scanlator key in an identity (names.identity)


class Found(NamedTuple):
    """A series' published fan files that its Weeb Central manga now lists as official."""

    series_id: int
    manga_id: int
    name: str
    file_ids: list[int]


def official_matches(rows: Sequence[db.Row], listed: Sequence[Chapter], tried: Sequence[str]) -> list[int]:
    """Return the ids of the fan files among rows (a series' confirmed published files) whose match is official.

    tried: the identities of the series' handled chapters; a file whose chapter key has a handled official copy is left
    out (that copy was judged already: a duplicate, rejected or dropped), so a later run does not queue it again.
    """
    done = {validation.chapter_key(i) for i in tried if names.read_identity(i)[0] == OFFICIAL_KEY}
    ref = source_review.reference(rows)
    found: list[int] = []
    for r in rows:
        if not (r["source_name"] or "").startswith(FAN_PREFIX) or validation.chapter_key(r["identity"]) in done:
            continue
        hit = redownload.pick_chapter(r["identity"], source_review.number(r["identity"]) or 0.0, ref, listed)
        if hit is not None and (hit["scanlator"] or "").strip() == OFFICIAL:
            found.append(r["id"])
    return found


def scan(cfg: config.Config, suwa: suwayomi.Suwayomi) -> list[Found]:
    """Return every series with fan files to replace; SystemExit 2 when Weeb Central is not installed."""
    source_ids = {s["id"] for s in suwa.sources() if s["displayName"] == SOURCE}
    if not source_ids:
        sys.stderr.write(f"{SOURCE} is not installed in Suwayomi\n")
        raise SystemExit(2)
    library = {m["id"] for m in suwa.library_manga() if m["sourceId"] in source_ids}
    out: list[Found] = []
    with db.read_only_snapshot(cfg) as conn:
        links = conn.execute(
            "SELECT m.series_id, m.manga_id, s.name, s.kavita_library_id FROM suwayomi_manga m "
            "JOIN series s ON s.id = m.series_id WHERE s.status = 'ok' ORDER BY m.series_id"
        ).fetchall()
        for link in links:
            if link["manga_id"] not in library or not workflow.in_scope(cfg, [link["name"]], link["kavita_library_id"]):
                continue
            rows = source_review.published(conn, link["series_id"])
            if not any((r["source_name"] or "").startswith(FAN_PREFIX) for r in rows):
                continue
            tried = [
                h["identity"]
                for h in conn.execute("SELECT identity FROM handled_chapter WHERE series_id = %s", (link["series_id"],))
            ]
            ids = official_matches(rows, suwa.chapters(link["manga_id"]), tried)
            if ids:
                out.append(Found(link["series_id"], link["manga_id"], link["name"], ids))
    return out


def replace(found: Found, config_path: str | None) -> bool:
    """Run `source replace` for 1 series; print its last line; return whether it succeeded."""
    cmd = [sys.executable, "-m", "manga_pipeline.cli"]
    if config_path is not None:
        cmd += ["--config", config_path]
    cmd += ["source", "replace", str(found.series_id), str(found.manga_id), "--yes"]
    for file_id in found.file_ids:
        cmd += ["--file", str(file_id)]
    done = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
    lines = (done.stdout + done.stderr).strip().splitlines()
    sys.stdout.write(f"  series {found.series_id}: exit {done.returncode}: {lines[-1] if lines else '-'}\n")
    sys.stdout.flush()
    return done.returncode == 0


def main(argv: Sequence[str] | None = None) -> int:
    """Scan, print what was found, and queue it unless --dry-run."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--dry-run", action="store_true", help="list what would be queued; queue nothing")
    parser.add_argument("--config", help="config file (default: config.yaml)")
    args = parser.parse_args(argv)
    dry_run: bool = args.dry_run
    config_path: str | None = args.config
    cfg = config.load(config_path)
    found = scan(cfg, suwayomi.from_config(cfg))
    for f in found:
        sys.stdout.write(f"series {f.series_id} manga {f.manga_id} {f.name}: {len(f.file_ids)} files\n")
    sys.stdout.write(f"{sum(len(f.file_ids) for f in found)} files in {len(found)} series\n")
    sys.stdout.flush()
    if dry_run:
        return 0
    failed = [f.series_id for f in found if not replace(f, config_path)]
    if failed:
        sys.stderr.write(f"source replace failed for series {', '.join(map(str, failed))}\n")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
