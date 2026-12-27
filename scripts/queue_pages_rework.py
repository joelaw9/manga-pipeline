"""Queue retention-safe Phase 2 `pages`-layout glued-card reworks and rebuilds.

Mirrors `export._drain_one_reach` eligibility (`confirmed`, `origin != 'library'`, `series.status = 'ok'`,
`workflow.SCOPE`, `NOT rewrite.BUSY`) with unlocked per-file queueing via `conversions.rebuild_for_reach` (when an
on-disk original exists) or `rework.queue`. Supports cross-batch `--since` idempotency and either `--series` or
`--files-json` (accepting `[{"file_id": int}]` or `{"series_widths": {"<sid>": [w_bucket, ...]}}`).
"""

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import NamedTuple, TypeIs, cast

from manga_pipeline import config, conversions, db, rework, rewrite, workflow
from manga_pipeline.db import sql

WIDTH_BUCKET = 50


class TargetSpec(NamedTuple):
    """Parsed batch selection from `--series` or `--files-json`."""

    file_ids: tuple[int, ...] | None
    series_widths: Mapping[int, frozenset[int]] | None
    series_ids: tuple[int, ...] | None


def width_bucket(median_page_width: int) -> int:
    """Round `median_page_width` to the nearest `WIDTH_BUCKET` (50 px)."""
    return round(median_page_width / WIDTH_BUCKET) * WIDTH_BUCKET


def _parse_int_field(val: object, label: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        msg = f"{label} must be an integer, got {val!r}"
        raise ValueError(msg)
    return val


def _is_str_dict(val: object) -> TypeIs[dict[str, object]]:
    return isinstance(val, dict) and all(isinstance(k, str) for k in cast("dict[object, object]", val))


def _is_obj_list(val: object) -> TypeIs[list[object]]:
    return isinstance(val, list)


def _parse_file_id_list(raw: list[object], files_json: Path) -> TargetSpec:
    fids: list[int] = []
    for idx, item in enumerate(raw):
        if not _is_str_dict(item) or "file_id" not in item:
            msg = f"{files_json}: entry {idx} must be an object with integer 'file_id'"
            raise ValueError(msg)
        fids.append(_parse_int_field(item["file_id"], f"{files_json}[{idx}].file_id"))
    return TargetSpec(tuple(dict.fromkeys(fids)), None, None)


def _parse_series_widths(sw_raw: object, files_json: Path) -> TargetSpec:
    if not _is_str_dict(sw_raw):
        msg = f"{files_json}: series_widths must be a mapping"
        raise ValueError(msg)
    widths: dict[int, frozenset[int]] = {}
    for k, vals in sw_raw.items():
        if not k.isdigit():
            msg = f"{files_json}: series_widths key {k!r} must be a decimal series id string"
            raise ValueError(msg)
        if not _is_obj_list(vals):
            msg = f"{files_json}: series_widths[{k!r}] must be a list of width buckets"
            raise ValueError(msg)
        widths[int(k)] = frozenset(_parse_int_field(v, f"{files_json}.series_widths[{k!r}]") for v in vals)
    return TargetSpec(None, widths, None)


def load_target_spec(
    *,
    series_ids: Sequence[int] | None,
    files_json: Path | None,
) -> TargetSpec:
    """Load target files or series-width buckets from CLI flags (mutually exclusive)."""
    if (series_ids is None) == (files_json is None):
        msg = "pass exactly one of --series or --files-json"
        raise ValueError(msg)
    if series_ids is not None:
        return TargetSpec(None, None, tuple(dict.fromkeys(series_ids)))
    if files_json is None:
        msg = "missing --files-json path"
        raise ValueError(msg)
    raw: object = json.loads(files_json.read_text(encoding="utf-8"))
    if _is_obj_list(raw):
        return _parse_file_id_list(raw, files_json)
    if _is_str_dict(raw) and "series_widths" in raw:
        return _parse_series_widths(raw["series_widths"], files_json)
    msg = f"{files_json}: expected [{'file_id': int}, ...] or {{'series_widths': {{'<sid>': [int, ...]}}}}"
    raise ValueError(msg)


def _has_open_cj_kept(conn: db.Connection, dossier_id: int | None) -> bool:
    if dossier_id is None:
        return False
    row = conn.execute(
        """SELECT 1 FROM judged_unit
        WHERE dossier_id = %s AND nature = 'contains junk' AND resolution = 'kept'
        LIMIT 1""",
        (dossier_id,),
    ).fetchone()
    return row is not None


def select_candidates(
    conn: db.Connection,
    cfg: config.Config,
    spec: TargetSpec,
    since: str,
) -> list[db.Row]:
    """Return eligible, non-busy, non-`since`-processed confirmed `published_file` rows matching `spec`."""
    where_parts: list[sql.Composable] = [
        sql.SQL("p.state = 'confirmed'"),
        sql.SQL("p.origin <> 'library'"),
        sql.SQL("s.status = 'ok'"),
        workflow.SCOPE,
        sql.SQL("NOT {busy}").format(busy=rewrite.BUSY.format(p=sql.Identifier("p"))),
        sql.SQL(
            "NOT (p.junk_dossier IS NOT NULL AND EXISTS ("
            "SELECT 1 FROM dossier d WHERE d.id = p.junk_dossier AND d.decided_at >= %(since)s))"
        ),
        sql.SQL(
            "NOT EXISTS (SELECT 1 FROM chapter c WHERE c.published_file_id = p.id AND c.discovered_at >= %(since)s)"
        ),
    ]
    params: dict[str, object] = {**workflow.scope_params(cfg), "since": since}
    if spec.file_ids is not None:
        if not spec.file_ids:
            return []
        where_parts.append(sql.SQL("p.id = ANY(%(file_ids)s)"))
        params["file_ids"] = list(spec.file_ids)
    elif spec.series_ids is not None:
        if not spec.series_ids:
            return []
        where_parts.append(sql.SQL("s.id = ANY(%(series_ids)s)"))
        params["series_ids"] = list(spec.series_ids)
    elif spec.series_widths is not None:
        if not spec.series_widths:
            return []
        where_parts.append(sql.SQL("s.id = ANY(%(series_ids)s)"))
        params["series_ids"] = sorted(spec.series_widths)

    query = sql.SQL(
        """SELECT p.id, p.series_id, p.state, p.origin, p.original, p.source_name,
                  p.joined_parts, p.library_path, p.median_page_width, p.junk_dossier,
                  s.name AS series_name
           FROM published_file p
           JOIN series s ON s.id = p.series_id
           WHERE {where}
           ORDER BY s.id, p.id"""
    ).format(where=sql.SQL(" AND ").join(where_parts))
    rows = conn.execute(query, params).fetchall()
    if spec.series_widths is None:
        return rows
    kept: list[db.Row] = []
    for row in rows:
        sid = int(row["series_id"])
        wanted = spec.series_widths.get(sid, frozenset())
        mw = row["median_page_width"]
        if mw is None or width_bucket(int(mw)) in wanted or _has_open_cj_kept(conn, row["junk_dossier"]):
            kept.append(row)
    return kept


def _dry_run_candidates(cfg: config.Config, candidates: Sequence[db.Row]) -> tuple[int, int, int]:
    rebuilds = sum(1 for r in candidates if rework.has_on_disk_original(cfg, r))
    for r in candidates:
        route = "rebuild" if rework.has_on_disk_original(cfg, r) else "rework"
        sys.stdout.write(f"dry-run: file {r['id']} (series {r['series_id']}): {route}\n")
    return rebuilds, len(candidates) - rebuilds, 0


def _try_queue_rebuild(
    cfg: config.Config,
    conn: db.Connection,
    fid: int,
    cap: int,
    chapters_cache: dict[int, dict[str, list[db.Row]]],
) -> str:
    def _noop(_c: db.Connection, _file_id: int) -> None:
        return None

    status, why = conversions.rebuild_for_reach(
        cfg, conn, fid, conversions.ReachRebuildOpts(cap, _noop, chapters_cache)
    )
    if status == "unrebuildable":
        sys.stderr.write(f"file {fid}: unrebuildable ({why}); falling back to rework\n")
    return status


class _QueueState:
    def __init__(self, cap: int, conn: db.Connection) -> None:
        self.cap = cap
        self.rebuild_full = (
            db.one_row(conn, sql.SQL("SELECT count(*) FROM chapter WHERE {}").format(conversions.OPEN))[0] >= cap
        )
        self.rework_full = rewrite.in_flight_count(conn) >= cap
        self.chapters_cache: dict[int, dict[str, list[db.Row]]] = {}


def _queue_one_candidate(
    cfg: config.Config,
    conn: db.Connection,
    row: db.Row,
    qstate: _QueueState,
) -> str:
    """Queue 1 candidate; return `'rebuilt'|'reworked'|'skipped'`."""
    fid = int(row["id"])
    if rework.has_on_disk_original(cfg, row):
        if qstate.rebuild_full:
            return "skipped"
        status = _try_queue_rebuild(cfg, conn, fid, qstate.cap, qstate.chapters_cache)
        if status == "queued":
            return "rebuilt"
        if status == "cap":
            qstate.rebuild_full = True
        if status in ("cap", "skip"):
            return "skipped"
    if qstate.rework_full:
        return "skipped"
    if rework.queue(cfg, conn, [fid], rework.QueueOptions(cap=qstate.cap)):
        return "reworked"
    if rewrite.in_flight_count(conn) >= qstate.cap:
        qstate.rework_full = True
    return "skipped"


def _queue_candidates(
    cfg: config.Config,
    conn: db.Connection,
    candidates: Sequence[db.Row],
    cap: int,
    *,
    dry_run: bool,
) -> tuple[int, int, int]:
    if dry_run:
        return _dry_run_candidates(cfg, candidates)
    qstate = _QueueState(cap, conn)
    counts = {"rebuilt": 0, "reworked": 0, "skipped": 0}
    for row in candidates:
        counts[_queue_one_candidate(cfg, conn, row, qstate)] += 1
    return counts["rebuilt"], counts["reworked"], counts["skipped"]


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for `scripts.queue_pages_rework`."""
    parser = argparse.ArgumentParser(description="Queue retention-safe pages glued-card reworks/rebuilds.")
    parser.add_argument("--config", type=Path, default=None, help="Path to config.yaml (default: project config).")
    parser.add_argument("--since", required=True, help="ISO timestamp for cross-batch idempotency.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--series", nargs="+", type=int, help="Series ids to queue.")
    group.add_argument("--files-json", type=Path, help="JSON list of {file_id} or {series_widths: {sid: [w...]}}.")
    parser.add_argument("--cap", type=int, default=None, help="Max in-flight rewrites/rebuilds (default config).")
    parser.add_argument("--dry-run", action="store_true", help="List candidates and routes without queueing.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for `python -m scripts.queue_pages_rework`."""
    args = parse_args(argv)
    try:
        spec = load_target_spec(series_ids=args.series, files_json=args.files_json)
    except ValueError as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 2
    cfg = config.load(args.config)
    cap = int(cfg["export"]["rewrites_open"]) if args.cap is None else int(args.cap)
    if cap <= 0:
        sys.stdout.write("cap <= 0: nothing queued\n")
        return 0
    with db.open_database(cfg, builds=False) as conn:
        candidates = select_candidates(conn, cfg, spec, str(args.since))
        rebuilt, reworked, skipped = _queue_candidates(cfg, conn, candidates, cap, dry_run=bool(args.dry_run))
    mode = "dry-run" if args.dry_run else "queued"
    sys.stdout.write(
        f"{mode}: {len(candidates)} candidate(s), {rebuilt} rebuild(s), {reworked} rework(s), {skipped} skipped\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
