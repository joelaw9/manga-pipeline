"""Recompute `published_file.junk` for pipeline strip files using `strip.junk_of` (SPEC "Library copies").

One-off post-deploy migration for audit finding gen 1.1: `stages/publish.py` previously divided strip removed rows by
the all-page median width instead of the strip target width (`strip.junk_width` over `strip.content_indexes`).

Runs under `lock.IDLE` exclusive so no pipeline part writes meanwhile. `--out FILE` recomputes every pipeline strip
`published_file` whose `junk_chapter` still has its `chapter_edit` and `page` rows (counting and reporting any skipped
rows explicitly), writes every changed row's old and new value to `FILE` (never overwriting an existing file), and
updates the database in 1 transaction. `--dry-run` computes and prints without writing. `--restore FILE` verifies every
recorded `(id, junk_chapter, new)` still matches the current row and writes the `old` values back in 1 transaction.

Usage, from the project root:
python -m scripts.recompute_strip_junk --out FILE [--config PATH]
python -m scripts.recompute_strip_junk --dry-run [--config PATH]
python -m scripts.recompute_strip_junk --restore FILE [--config PATH]
Exit 0 on success, 2 refused (existing/unwritable --out, bad/missing --restore, or missing/changed row), 3 when a part
holds the lock, 4 when the database cannot be opened.
"""

import argparse
import io
import json
import math
import sys
from collections.abc import Sequence
from contextlib import closing
from pathlib import Path
from typing import NamedTuple, TypedDict

from manga_pipeline import config, db, lock, page_store, strip
from manga_pipeline.convert import plan
from manga_pipeline.replies import Json

CHUNK = 1000  # chapters fetched from `page` per query


class Change(TypedDict):
    """One published_file row whose recomputed strip junk differs from its stored value."""

    id: int
    library_path: str
    junk_chapter: int
    old: float | None
    new: float


class Skipped(TypedDict):
    """Counts of pipeline strip published_file rows that could not be recomputed."""

    no_junk_chapter: int
    missing_edit: int
    missing_pages: int


class Report(TypedDict):
    """The JSON record written by `--out` and read back by `--restore`."""

    checked: int
    changed: int
    skipped: Skipped
    changes: list[Change]


class RestoreEntry(NamedTuple):
    """One validated `(file_id, junk_chapter, old, new)` entry read from a `--restore` file."""

    file_id: int
    junk_chapter: int
    old: float | None
    new: float


class RefusedError(Exception):
    """Raised when the requested output or restore file or database state cannot be applied (exit 2)."""


def check_out(out: Path) -> None:
    """Raise RefusedError when `out` already exists or its parent folder does not exist."""
    if out.exists():
        msg = f"{out} already exists: never overwritten"
        raise RefusedError(msg)
    if not out.parent.is_dir():
        msg = f"{out.parent} is not a folder"
        raise RefusedError(msg)


def _finite_number(value: Json, label: str) -> float:
    """Validate that `value` is a finite int or float (not bool) and return it as float."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        msg = f"{label} must be a finite number, got {value!r}"
        raise RefusedError(msg)
    return float(value)


def _parse_entry(item: Json, index: int) -> RestoreEntry:
    """Validate 1 entry of a `--restore` file's `changes` list."""
    if not isinstance(item, dict):
        msg = f"changes[{index}] is not an object"
        raise RefusedError(msg)
    fid = item.get("id")
    if type(fid) is not int:
        msg = f"changes[{index}].id must be an integer, got {fid!r}"
        raise RefusedError(msg)
    jcid = item.get("junk_chapter")
    if type(jcid) is not int:
        msg = f"changes[{index}].junk_chapter must be an integer, got {jcid!r}"
        raise RefusedError(msg)
    if "old" not in item:
        msg = f"changes[{index}] lacks 'old'"
        raise RefusedError(msg)
    raw_old = item["old"]
    old = None if raw_old is None else _finite_number(raw_old, f"changes[{index}].old")
    if "new" not in item:
        msg = f"changes[{index}] lacks 'new'"
        raise RefusedError(msg)
    new = _finite_number(item["new"], f"changes[{index}].new")
    return RestoreEntry(fid, jcid, old, new)


def read_restore(path: Path) -> list[RestoreEntry]:
    """Read and validate every `(id, junk_chapter, old, new)` entry from a JSON file written by `--out`."""
    if not path.is_file():
        msg = f"{path} is not a file"
        raise RefusedError(msg)
    try:
        raw: Json = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as e:
        msg = f"{path}: cannot read JSON: {e}"
        raise RefusedError(msg) from None
    if not isinstance(raw, dict):
        msg = f"{path}: root must be a JSON object"
        raise RefusedError(msg)
    changes = raw.get("changes")
    if not isinstance(changes, list):
        msg = f"{path}: 'changes' must be a list"
        raise RefusedError(msg)
    entries: list[RestoreEntry] = []
    seen: set[int] = set()
    for i, item in enumerate(changes):
        entry = _parse_entry(item, i)
        if entry.file_id in seen:
            msg = f"{path}: duplicate published_file id {entry.file_id}"
            raise RefusedError(msg)
        seen.add(entry.file_id)
        entries.append(entry)
    return entries


def compute(conn: db.Connection) -> Report:
    """Compute `published_file.junk` changes and skipped counts for every pipeline strip file."""
    rows = conn.execute(
        """SELECT f.id, f.library_path, f.junk, f.junk_chapter, e.edit
        FROM published_file f
        JOIN series_conversion sc ON sc.series_id = f.series_id
        LEFT JOIN chapter_edit e ON e.chapter_id = f.junk_chapter
        WHERE f.origin = 'pipeline' AND sc.layout = 'strip'
        ORDER BY f.id"""
    ).fetchall()
    skipped: Skipped = {"no_junk_chapter": 0, "missing_edit": 0, "missing_pages": 0}
    ready: list[db.Row] = []
    for row in rows:
        if row["junk_chapter"] is None:
            skipped["no_junk_chapter"] += 1
        elif row["edit"] is None:
            skipped["missing_edit"] += 1
        else:
            ready.append(row)
    checked = 0
    changes: list[Change] = []
    for start in range(0, len(ready), CHUNK):
        batch = ready[start : start + CHUNK]
        pages_by_chapter = page_store.load_many(conn, [r["junk_chapter"] for r in batch])
        for row in batch:
            pages = list(pages_by_chapter[row["junk_chapter"]].values())
            if not pages:
                skipped["missing_pages"] += 1
                continue
            checked += 1
            edit = plan.check_edit(row["edit"])
            new_junk = strip.junk_of(edit, "strip", pages)
            old_junk: float | None = row["junk"]
            if old_junk != new_junk:
                changes.append(
                    {
                        "id": row["id"],
                        "library_path": row["library_path"],
                        "junk_chapter": row["junk_chapter"],
                        "old": old_junk,
                        "new": new_junk,
                    }
                )
    return {"checked": checked, "changed": len(changes), "skipped": skipped, "changes": changes}


def _write_report(out: Path, report: Report) -> None:
    """Write `report` as UTF-8 JSON to `out` atomically through a `.part` sibling; RefusedError on OSError."""
    part = out.with_name(out.name + ".part")
    try:
        part.write_bytes((json.dumps(report, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
        part.replace(out)
    except OSError as e:
        part.unlink(missing_ok=True)
        msg = f"{out}: cannot write output file: {e}"
        raise RefusedError(msg) from None
    except BaseException:
        part.unlink(missing_ok=True)
        raise


def apply(conn: db.Connection, out: Path) -> Report:
    """Recompute pipeline strip junk, write the change record to `out`, and update `published_file` in 1 transaction."""
    check_out(out)
    report = compute(conn)
    _write_report(out, report)
    if report["changes"]:
        with db.transaction(conn):
            db.executemany(
                conn,
                "UPDATE published_file SET junk = %s WHERE id = %s",
                [(c["new"], c["id"]) for c in report["changes"]],
            )
    return report


def restore(conn: db.Connection, entries: Sequence[RestoreEntry]) -> int:
    """Restore each `(file_id, old)` junk value in 1 transaction; RefusedError if any row is missing or changed."""
    if not entries:
        return 0
    ids = [e.file_id for e in entries]
    with db.transaction(conn):
        current = {
            r["id"]: (r["junk_chapter"], r["junk"])
            for r in conn.execute("SELECT id, junk_chapter, junk FROM published_file WHERE id = ANY(%s)", (ids,))
        }
        missing = sorted(set(ids) - set(current))
        if missing:
            msg = f"published_file id(s) not found: {missing}"
            raise RefusedError(msg)
        drifted = [e.file_id for e in entries if current[e.file_id] != (e.junk_chapter, e.new)]
        if drifted:
            msg = f"published_file id(s) changed since recompute: {drifted}"
            raise RefusedError(msg)
        db.executemany(
            conn,
            "UPDATE published_file SET junk = %s WHERE id = %s",
            [(e.old, e.file_id) for e in entries],
        )
    return len(entries)


def _summary_text(report: Report) -> str:
    """Return the human-readable summary of checked, changed, and skipped pipeline strip rows."""
    s = report["skipped"]
    total_skipped = s["no_junk_chapter"] + s["missing_edit"] + s["missing_pages"]
    return (
        f"checked: {report['checked']}; changed: {report['changed']}; skipped: {total_skipped} "
        f"(no_junk_chapter={s['no_junk_chapter']}, missing_edit={s['missing_edit']}, "
        f"missing_pages={s['missing_pages']})"
    )


def parse(argv: list[str] | None) -> argparse.Namespace:
    """Return the script's parsed CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Recompute published_file.junk for pipeline strip files using strip.junk_of."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path, help="write changed rows (old and new values) as JSON to FILE and update DB")
    mode.add_argument("--dry-run", action="store_true", help="compute and print summary; write nothing")
    mode.add_argument("--restore", type=Path, help="restore old junk values from a JSON FILE written by --out")
    parser.add_argument("--config", help="config file (default: config.yaml)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run the recompute, dry run, or restore under `lock.IDLE` exclusive."""
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(encoding="utf-8")
    args = parse(argv)
    out_path: Path | None = args.out
    restore_path: Path | None = args.restore
    cfg = config.load(args.config)
    try:
        entries: list[RestoreEntry] = []
        if out_path is not None:
            check_out(out_path)
        elif restore_path is not None:
            entries = read_restore(restore_path)
        with closing(db.open_database(cfg, builds=False)) as conn, lock.held(conn, cfg, (), lock.EXCLUSIVE):
            if restore_path is not None:
                count = restore(conn, entries)
                sys.stdout.write(f"restored: {count} (from {restore_path})\n")
            elif out_path is not None:
                report = apply(conn, out_path)
                sys.stdout.write(f"{_summary_text(report)}; written: {out_path}\n")
            else:
                report = compute(conn)
                sys.stdout.write(f"{_summary_text(report)} (dry run)\n")
    except RefusedError as e:
        sys.stderr.write(f"refused: {e}\n")
        return 2
    except lock.LockHeld as e:
        sys.stderr.write(f"error: {e}\n")
        return 3
    except (db.CannotConnectError, db.NoDatabaseError) as e:
        sys.stderr.write(f"error: {e}\n")
        return 4
    return 0


if __name__ == "__main__":
    sys.exit(main())
