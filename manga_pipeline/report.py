"""The report command (SPEC "CLI", R23): library savings, convert stats, flags, and format breakdown.

Reads optional before/after JSON snapshots written by `scripts/library_snapshot.py` and a read-only PostgreSQL
snapshot. Read-only: takes no lock and never creates, migrates or writes the database.
"""

import json
from collections import Counter
from contextlib import closing
from pathlib import Path
from typing import TypedDict, cast

from manga_pipeline import config, db, status, workflow
from manga_pipeline.db import sql
from manga_pipeline.stages import convert

GIB = 1024**3
MIB = 1024**2
KIB = 1024
FORMAT_PAIR = 2


class SnapshotFile(TypedDict):
    """1 file entry in a library_snapshot.py JSON file."""

    id: int
    origin: str
    bytes: int | None
    error: str | None


class SnapshotSummary(TypedDict):
    """The summary mapping in a library_snapshot.py JSON file."""

    rows_read: int
    files_read: int
    errors: dict[str, int]
    bytes: dict[str, int]
    formats: dict[str, dict[str, list[int]]]


class SnapshotData(TypedDict):
    """Validated subset of a library_snapshot.py JSON snapshot."""

    paused: str
    series: list[int] | None
    summary: SnapshotSummary
    files: list[SnapshotFile]


def fmt_bytes(n: int) -> str:
    """Return a signed human-readable size alongside the exact byte count (e.g. '1.50 MiB (1,572,864 B)')."""
    sign = "-" if n < 0 else ""
    a = abs(n)
    if a >= GIB:
        human = f"{a / GIB:.2f} GiB"
    elif a >= MIB:
        human = f"{a / MIB:.2f} MiB"
    elif a >= KIB:
        human = f"{a / KIB:.2f} KiB"
    else:
        return f"{sign}{a:,} B"
    return f"{sign}{human} ({sign}{a:,} B)"


def _pct(saved: int, total: int) -> str:
    return f"{saved / total:.2%}" if total > 0 else "n/a"


def _check_dict(value: object, label: str) -> dict[str, object]:
    if not isinstance(value, dict):
        msg = f"{label}: expected JSON object"
        raise workflow.Refused(msg)
    mapping = cast("dict[object, object]", value)
    return {str(k): v for k, v in mapping.items()}


def _check_list(value: object, label: str) -> list[object]:
    if not isinstance(value, list):
        msg = f"{label}: expected JSON list"
        raise workflow.Refused(msg)
    return cast("list[object]", value)


def _check_int(value: object, label: str, *, non_negative: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        msg = f"{label}: expected integer"
        raise workflow.Refused(msg)
    if non_negative and value < 0:
        msg = f"{label}: expected non-negative integer"
        raise workflow.Refused(msg)
    return value


def _parse_series_scope(raw: object, path: Path) -> list[int] | None:
    if raw is None:
        return None
    items = _check_list(raw, f"{path} series")
    return [_check_int(x, f"{path} series[]") for x in items]


def _parse_formats(raw: object, path: Path) -> dict[str, dict[str, list[int]]]:
    formats_raw = _check_dict(raw, f"{path} summary.formats")
    formats: dict[str, dict[str, list[int]]] = {}
    for origin, orig_fmts in formats_raw.items():
        origin_map = _check_dict(orig_fmts, f"{path} summary.formats.{origin}")
        formats[origin] = {}
        for fmt, pair_raw in origin_map.items():
            pair = _check_list(pair_raw, f"{path} summary.formats.{origin}.{fmt}")
            if len(pair) != FORMAT_PAIR:
                msg = f"{path} summary.formats.{origin}.{fmt}: expected [pages, bytes]"
                raise workflow.Refused(msg)
            formats[origin][fmt] = [
                _check_int(pair[0], f"{path} {fmt} pages", non_negative=True),
                _check_int(pair[1], f"{path} {fmt} bytes", non_negative=True),
            ]
    return formats


def _parse_files(raw: object, path: Path) -> list[SnapshotFile]:
    files_raw = _check_list(raw, f"{path} files")
    files: list[SnapshotFile] = []
    seen: set[int] = set()
    for entry in files_raw:
        item = _check_dict(entry, f"{path} file entry")
        fid = _check_int(item.get("id"), f"{path} file.id")
        if fid in seen:
            msg = f"{path}: duplicate file id {fid}"
            raise workflow.Refused(msg)
        seen.add(fid)
        origin = item.get("origin")
        if not isinstance(origin, str) or not origin:
            msg = f"{path} file {fid}: missing non-empty 'origin'"
            raise workflow.Refused(msg)
        b_raw = item.get("bytes")
        err_raw = item.get("error")
        b = None if b_raw is None else _check_int(b_raw, f"{path} file {fid} bytes", non_negative=True)
        err = None if err_raw is None else str(err_raw)
        if (b is None) != (err is not None):
            msg = f"{path} file {fid}: bytes and error must be mutually exclusive"
            raise workflow.Refused(msg)
        files.append({"id": fid, "origin": origin, "bytes": b, "error": err})
    return files


def load_snapshot(path: Path) -> SnapshotData:
    """Read and validate a library_snapshot.py JSON file, raising workflow.Refused on missing or malformed input."""
    try:
        raw: object = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as e:
        msg = f"cannot read snapshot {path}: {e}"
        raise workflow.Refused(msg) from None
    root = _check_dict(raw, str(path))
    paused = root.get("paused")
    if not isinstance(paused, str):
        msg = f"{path}: missing 'paused' string"
        raise workflow.Refused(msg)
    summary_raw = _check_dict(root.get("summary"), f"{path} summary")
    bytes_raw = _check_dict(summary_raw.get("bytes"), f"{path} summary.bytes")
    errors_raw = _check_dict(summary_raw.get("errors"), f"{path} summary.errors")
    return {
        "paused": paused,
        "series": _parse_series_scope(root.get("series"), path),
        "summary": {
            "rows_read": _check_int(summary_raw.get("rows_read"), f"{path} summary.rows_read", non_negative=True),
            "files_read": _check_int(summary_raw.get("files_read"), f"{path} summary.files_read", non_negative=True),
            "errors": {
                k: _check_int(v, f"{path} summary.errors.{k}", non_negative=True) for k, v in errors_raw.items()
            },
            "bytes": {k: _check_int(v, f"{path} summary.bytes.{k}", non_negative=True) for k, v in bytes_raw.items()},
            "formats": _parse_formats(summary_raw.get("formats"), path),
        },
        "files": _parse_files(root.get("files"), path),
    }


def _aggregate_formats(summary: SnapshotSummary) -> dict[str, tuple[int, int]]:
    """Sum {format: (pages, bytes)} across all origins in a snapshot summary."""
    pages: Counter[str] = Counter()
    total: Counter[str] = Counter()
    for orig_fmts in summary["formats"].values():
        for fmt, (p, b) in orig_fmts.items():
            pages[fmt] += p
            total[fmt] += b
    return {fmt: (pages[fmt], total[fmt]) for fmt in sorted(pages)}


def _fmt_errors(errors: dict[str, int]) -> str:
    return ", ".join(f"{k}={v:,}" for k, v in sorted(errors.items()))


def _single_snapshot_lines(label: str, snap: SnapshotData) -> list[str]:
    s = snap["summary"]
    total = sum(s["bytes"].values())
    scope = "" if snap["series"] is None else f", series={sorted(snap['series'])}"
    lines = [
        f"Snapshot ({label}, paused {snap['paused']}{scope}):",
        f"  files: {s['files_read']:,} / {s['rows_read']:,} read, total {fmt_bytes(total)}",
    ]
    if s["errors"]:
        lines.append(f"  errors: {_fmt_errors(s['errors'])}")
    lines.extend(f"  origin {origin:<10} {fmt_bytes(b)}" for origin, b in sorted(s["bytes"].items()))
    fmts = _aggregate_formats(s)
    if fmts:
        lines.append("  formats (pages, uncompressed bytes):")
        lines.extend(f"    {fmt:<14} {p:>8,} pages  {fmt_bytes(b)}" for fmt, (p, b) in fmts.items())
    return lines


def _check_matching_scope(before: SnapshotData, after: SnapshotData) -> None:
    b_scope = None if before["series"] is None else frozenset(before["series"])
    a_scope = None if after["series"] is None else frozenset(after["series"])
    if b_scope != a_scope:
        msg = (
            f"cannot compare snapshots with different series scopes: before={before['series']}, after={after['series']}"
        )
        raise workflow.Refused(msg)


def _file_delta_lines(before: SnapshotData, after: SnapshotData) -> list[str]:
    b_all = {f["id"]: f["bytes"] for f in before["files"]}
    a_all = {f["id"]: f["bytes"] for f in after["files"]}
    shared = b_all.keys() & a_all.keys()
    matched = [i for i in shared if b_all[i] is not None and a_all[i] is not None]
    lines: list[str] = []
    if matched:
        mb = sum(b_all[i] or 0 for i in matched)
        ma = sum(a_all[i] or 0 for i in matched)
        ms = mb - ma
        lines.append(
            f"  matched ({len(matched):,} files): {fmt_bytes(mb)} -> {fmt_bytes(ma)}, "
            f"saved {fmt_bytes(ms)} ({_pct(ms, mb)})"
        )
    added, removed = len(a_all.keys() - b_all.keys()), len(b_all.keys() - a_all.keys())
    if added or removed:
        lines.append(f"  file set delta: +{added:,} added, -{removed:,} removed")
    lost = sum(1 for i in shared if b_all[i] is not None and a_all[i] is None)
    regained = sum(1 for i in shared if b_all[i] is None and a_all[i] is not None)
    if lost or regained:
        lines.append(f"  readability changed: {lost:,} became unreadable, {regained:,} became readable")
    return lines


def _diff_snapshot_lines(before: SnapshotData, after: SnapshotData) -> list[str]:
    _check_matching_scope(before, after)
    bs, as_ = before["summary"], after["summary"]
    b_total, a_total = sum(bs["bytes"].values()), sum(as_["bytes"].values())
    saved = b_total - a_total
    lines = [
        f"Library snapshot comparison ({before['paused']} -> {after['paused']}):",
        f"  total before: {fmt_bytes(b_total)} ({bs['files_read']:,} / {bs['rows_read']:,} files read)",
        f"  total after:  {fmt_bytes(a_total)} ({as_['files_read']:,} / {as_['rows_read']:,} files read)",
        f"  net saved:    {fmt_bytes(saved)} ({_pct(saved, b_total)})",
    ]
    if bs["errors"] or as_["errors"]:
        b_err = _fmt_errors(bs["errors"]) or "none"
        a_err = _fmt_errors(as_["errors"]) or "none"
        lines.append(f"  errors:       before ({b_err}) -> after ({a_err})")
    lines.extend(_file_delta_lines(before, after))
    origins = sorted(set(bs["bytes"]) | set(as_["bytes"]))
    if origins:
        lines.append("  by origin:")
        for origin in origins:
            ob, oa = bs["bytes"].get(origin, 0), as_["bytes"].get(origin, 0)
            lines.append(f"    {origin:<10} {fmt_bytes(ob)} -> {fmt_bytes(oa)} (delta {fmt_bytes(oa - ob)})")
    b_fmts, a_fmts = _aggregate_formats(bs), _aggregate_formats(as_)
    all_fmts = sorted(set(b_fmts) | set(a_fmts))
    if all_fmts:
        lines.append("  by page format (pages, uncompressed bytes):")
        for fmt in all_fmts:
            bp, bb = b_fmts.get(fmt, (0, 0))
            ap, ab = a_fmts.get(fmt, (0, 0))
            lines.append(f"    {fmt:<14} {bp:>8,} -> {ap:>8,} pages  ({fmt_bytes(bb)} -> {fmt_bytes(ab)})")
    return lines


def snapshot_lines(before: SnapshotData | None, after: SnapshotData | None) -> list[str]:
    """Return report lines for 0, 1, or 2 library snapshots."""
    if before is not None and after is not None:
        return _diff_snapshot_lines(before, after)
    if before is not None:
        return _single_snapshot_lines("before", before)
    if after is not None:
        return _single_snapshot_lines("after", after)
    return []


def _fmt_sized(n: int, sized: int, total: int) -> str:
    if sized == 0:
        return "size unrecorded"
    if sized < n:
        return f"{fmt_bytes(total)} ({n - sized:,} unsized)"
    return fmt_bytes(total)


def _published_lines(conn: db.Connection) -> list[str]:
    rows = conn.execute(
        """SELECT origin, state, count(*) AS n, count(size) AS sized, COALESCE(sum(size), 0) AS total
        FROM published_file GROUP BY origin, state ORDER BY origin, state"""
    ).fetchall()
    lines = ["Published files (database):"]
    if not rows:
        return [*lines, "  none"]
    grand_n = sum(int(r["n"]) for r in rows)
    grand_sized = sum(int(r["sized"]) for r in rows)
    grand_bytes = sum(int(r["total"]) for r in rows)
    lines.extend(
        f"  {r['origin']:<10} {r['state']:<12} {int(r['n']):>7,} files  "
        f"{_fmt_sized(int(r['n']), int(r['sized']), int(r['total']))}"
        for r in rows
    )
    lines.append(f"  {'total':<23} {grand_n:>7,} files  {_fmt_sized(grand_n, grand_sized, grand_bytes)}")
    return lines


def _tally_convert(
    data: convert.ConvertResult,
    routes: Counter[str],
    outcomes: Counter[str],
    flags: Counter[str],
) -> tuple[int, int]:
    routes[data["route"] or "none"] += 1
    outcomes[data["outcome"]] += 1
    if data["avif_rejected"]:
        flags["avif_rejected"] += 1
    if data["cover_skipped"]:
        flags["cover_skipped"] += 1
    if data["reshape"]:
        flags["reshaped"] += 1
    if data["blanked"]:
        flags["blanked"] += 1
    if data.get("lifted"):
        flags["lifted"] += 1
    if data["dropped"]:
        flags["dropped_pages"] += len(data["dropped"])
    return data["bytes_in"], data["bytes_out"]


def _convert_lines(conn: db.Connection) -> list[str]:
    query = sql.SQL(
        """SELECT convert_result FROM chapter
        WHERE kind = 'download'
          AND status = 'done'
          AND stage IN ('publish', 'confirm')
          AND convert_result IS NOT NULL
          AND {not_dropped}
        """
    ).format(not_dropped=workflow.NOT_DROPPED)
    rows = conn.execute(query).fetchall()
    lines = ["Conversions (done chapters):"]
    if not rows:
        return [*lines, "  none"]
    bytes_in = bytes_out = 0
    routes: Counter[str] = Counter()
    outcomes: Counter[str] = Counter()
    flags: Counter[str] = Counter()
    for (raw,) in rows:
        b_in, b_out = _tally_convert(convert.read_result(str(raw)), routes, outcomes, flags)
        bytes_in += b_in
        bytes_out += b_out
    saved = bytes_in - bytes_out
    lines.append(f"  chapters: {len(rows):,}")
    lines.append(
        f"  bytes:    {fmt_bytes(bytes_in)} -> {fmt_bytes(bytes_out)}, "
        f"saved {fmt_bytes(saved)} ({_pct(saved, bytes_in)})"
    )
    lines.append(f"  routes:   {', '.join(f'{k}={v:,}' for k, v in sorted(routes.items()))}")
    lines.append(f"  outcomes: {', '.join(f'{k}={v:,}' for k, v in sorted(outcomes.items()))}")
    if flags:
        lines.append(f"  flags:    {', '.join(f'{k}={v:,}' for k, v in sorted(flags.items()))}")
    return lines


def _worklist_lines(conn: db.Connection) -> list[str]:
    lines = ["Worklist and notes summary:"]
    human_rows = conn.execute(
        "SELECT stage, count(*) AS n FROM chapter WHERE status = 'needs_human' GROUP BY stage ORDER BY stage"
    ).fetchall()
    wait_rows = conn.execute(
        "SELECT waiting_on, count(*) AS n FROM chapter WHERE status = 'waiting' GROUP BY waiting_on ORDER BY waiting_on"
    ).fetchall()
    note_counts: Counter[str] = Counter()
    for (raw,) in conn.execute("SELECT notes FROM chapter WHERE notes IS NOT NULL"):
        for note in workflow.read_notes(raw):
            prefix = note.split(":", 1)[0].strip() if ":" in note else note[:40]
            note_counts[prefix] += 1
    human_str = ", ".join(f"{r['stage']}={r['n']:,}" for r in human_rows) or "none"
    wait_str = ", ".join(f"{r['waiting_on']}={r['n']:,}" for r in wait_rows) or "none"
    lines.append(f"  needs_human: {human_str}")
    lines.append(f"  waiting:     {wait_str}")
    if note_counts:
        lines.append("  notes:")
        lines.extend(f"    {prefix}: {count:,}" for prefix, count in note_counts.most_common())
    else:
        lines.append("  notes: none")
    return lines


def db_lines(conn: db.Connection) -> list[str]:
    """Return report lines read from 1 repeatable-read PostgreSQL snapshot."""
    with conn.transaction():
        junk_lines = status.junk_dossier_lines(conn, "Junk dossiers (current published files):", thousands=True)
        return [*_published_lines(conn), *_convert_lines(conn), *junk_lines, *_worklist_lines(conn)]


def run(cfg: config.Config, *, before: Path | None = None, after: Path | None = None) -> list[str]:
    """Return the full report lines (optional snapshots + read-only database summary)."""
    before_snap = None if before is None else load_snapshot(before)
    after_snap = None if after is None else load_snapshot(after)
    lines = snapshot_lines(before_snap, after_snap)
    if not db.built(cfg):
        return [*lines, f"no database {cfg['database']['name']}: no run has built it yet"]
    with closing(db.read_only(cfg)) as conn:
        return [*lines, *db_lines(conn)]
