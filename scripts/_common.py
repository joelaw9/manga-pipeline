"""Shared CLI and exclusive-lock helpers for maintenance and cutover scripts."""

import argparse
import sys
from collections.abc import Callable, Sequence
from contextlib import closing
from typing import Protocol

from manga_pipeline import config, db, lock


class CutoverWork(Protocol):
    """Callable signature of a cutover script's run(conn, *, dry_run) function."""

    def __call__(self, conn: db.Connection, *, dry_run: bool) -> list[str]:
        """Run the cutover step and return the lines to print."""
        ...


def run_exclusive(cfg: config.Config, work: Callable[[db.Connection], int]) -> int:
    """Open the database, hold lock.EXCLUSIVE, and run work(conn); exit 3 on LockHeld."""
    with closing(db.open_database(cfg, builds=False)) as conn:
        try:
            with lock.held(conn, cfg, (), lock.EXCLUSIVE):
                return work(conn)
        except lock.LockHeld as e:
            sys.stderr.write(f"error: {e}\n")
            return 3


def parse_cutover(description: str, argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse standard --dry-run and --config arguments for a cutover script."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--dry-run", action="store_true", help="count only; write nothing")
    parser.add_argument("--config", help="config file (default: config.yaml)")
    return parser.parse_args(argv)


def run_cutover(description: str, work: CutoverWork, argv: Sequence[str] | None = None) -> int:
    """Parse cutover args, run work under lock.EXCLUSIVE, print its lines, and return exit code."""
    args = parse_cutover(description, argv)
    cfg = config.init(args.config)

    def _run(conn: db.Connection) -> int:
        lines = work(conn, dry_run=args.dry_run)
        sys.stdout.write("".join(f"{line}\n" for line in lines))
        return 0

    return run_exclusive(cfg, _run)


def clear_junk_scan_candidates(conn: db.Connection, chapter_ids: Sequence[int]) -> None:
    """Clear recorded candidates and bundles on junk_scan for chapter_ids inside the caller's transaction."""
    db.require_transaction(conn, "clear_junk_scan_candidates")
    conn.execute(
        "UPDATE junk_scan SET candidates = '[]', bundles = '[]' WHERE chapter_id = ANY(%s)", (list(chapter_ids),)
    )
