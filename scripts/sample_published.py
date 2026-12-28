"""Randomly sample confirmed published files for visual review.

Read-only (`db.read_only_snapshot`). Uses `np.random.default_rng(seed)` for deterministic sampling and writes output
via `sys.stdout.write`.

Usage, from the project root:
    python -m scripts.sample_published [--since ISO] [--until ISO] [--count N] [--seed N]
        [--config PATH] [--set KEY=VALUE]
"""

import argparse
import sys
from typing import NamedTuple

import numpy as np

from manga_pipeline import config, db, settings


class SampleRow(NamedTuple):
    """1 confirmed published file summarized for visual inspection."""

    file_id: int
    series_name: str
    library_path: str
    junk: float | None
    pages_in: int | None
    pages_out: int | None
    dossier_id: int | None
    decided_at: str | None
    resolutions: str


def _fetch_candidates(
    conn: db.Connection,
    *,
    since: str | None,
    until: str | None,
) -> list[SampleRow]:
    rows = conn.execute(
        """SELECT pf.id, s.name, pf.library_path, pf.junk, pf.pages_in, pf.pages_out,
                  pf.junk_dossier, ds.decided_at,
                  coalesce(
                      (SELECT string_agg(sub.label, ', ' ORDER BY sub.resolution)
                       FROM (
                           SELECT ju.resolution,
                                  coalesce(ju.resolution, 'none') || '=' || count(*) AS label
                           FROM judged_unit ju
                           WHERE ju.dossier_id = pf.junk_dossier
                           GROUP BY ju.resolution
                       ) sub),
                      'none'
                  ) AS resolutions
        FROM published_file pf
        JOIN series s ON s.id = pf.series_id
        LEFT JOIN dossier ds ON ds.id = pf.junk_dossier
        WHERE pf.state = 'confirmed'
          AND (%s::text IS NULL OR coalesce(ds.decided_at, pf.indexed_since) >= %s::text)
          AND (%s::text IS NULL OR coalesce(ds.decided_at, pf.indexed_since) <= %s::text)
        ORDER BY pf.id""",
        (since, since, until, until),
    ).fetchall()
    return [
        SampleRow(
            file_id=int(r[0]),
            series_name=str(r[1]),
            library_path=str(r[2]),
            junk=None if r[3] is None else float(r[3]),
            pages_in=None if r[4] is None else int(r[4]),
            pages_out=None if r[5] is None else int(r[5]),
            dossier_id=None if r[6] is None else int(r[6]),
            decided_at=None if r[7] is None else str(r[7]),
            resolutions=str(r[8]),
        )
        for r in rows
    ]


def sample_rows(rows: list[SampleRow], *, count: int, seed: int | None) -> list[SampleRow]:
    """Return up to `count` rows sampled uniformly without replacement using `np.random.default_rng`."""
    if count <= 0:
        msg = f"count must be positive, got {count}"
        raise ValueError(msg)
    if not rows:
        return []
    n = min(count, len(rows))
    rng = np.random.default_rng(seed)
    indices = sorted(int(i) for i in rng.choice(len(rows), size=n, replace=False).tolist())
    return [rows[i] for i in indices]


def _format_row(row: SampleRow) -> str:
    junk_txt = "n/a" if row.junk is None else f"{row.junk:.3f}"
    pages_in = "n/a" if row.pages_in is None else str(row.pages_in)
    pages_out = "n/a" if row.pages_out is None else str(row.pages_out)
    dos_txt = "none" if row.dossier_id is None else f"{row.dossier_id} ({row.decided_at or 'unknown'})"
    return (
        f"file={row.file_id} series={row.series_name!r} path={row.library_path!r} "
        f"junk={junk_txt} pages={pages_in}->{pages_out} dossier={dos_txt} units=[{row.resolutions}]\n"
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for `scripts.sample_published`."""
    parser = argparse.ArgumentParser(description="Sample confirmed published files for visual review.")
    parser.add_argument("--config", help="config file (default: config.yaml)")
    parser.add_argument("--set", dest="sets", action="append", default=[], help="config override KEY=VALUE")
    parser.add_argument("--since", default=None, help="filter dossier decided_at >= ISO")
    parser.add_argument("--until", default=None, help="filter dossier decided_at <= ISO")
    parser.add_argument("--count", type=int, default=20, help="number of files to sample (default: 20)")
    parser.add_argument("--seed", type=int, default=None, help="optional RNG seed for reproducible sampling")
    args = parser.parse_args(argv)

    if args.count <= 0:
        sys.stderr.write(f"--count must be positive, got {args.count}\n")
        return 2
    try:
        cfg = settings.load(config.load_machine(args.config, sets=args.sets), args.sets)
    except config.ConfigError as e:
        sys.stderr.write(f"{e}\n")
        return 2

    with db.read_only_snapshot(cfg) as conn:
        candidates = _fetch_candidates(conn, since=args.since, until=args.until)
    picked = sample_rows(candidates, count=args.count, seed=args.seed)
    sys.stdout.write(f"Sampled {len(picked)} of {len(candidates)} confirmed published file(s):\n")
    for row in picked:
        sys.stdout.write(_format_row(row))
    return 0


if __name__ == "__main__":
    sys.exit(main())
