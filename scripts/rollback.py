"""Rollback script: return the database to the state a program that reads the legacy junk tables runs on.

Run while paused, from a checkout that reads the decision store, before the other program is deployed.
Holds `lock.IDLE` exclusive on non-`--dry-run` invocations, writes 0 rows to legacy `junk_*` or `chapter_edit`,
lists window decisions and published files (excluding journal replay acts),
drops open rework and window rebuild chapters, rewinds remaining in-flight downloads via `cutover.apply_inflight_rule`,
retires `junk-resolve` owner keys if present, and records `meta['junk_redesign.rolled_back_at']`.

Usage, from the project root:
    python -m scripts.rollback [--since ISO] [--report-out FILE] [--dry-run] [--config PATH] [--set KEY=VALUE]
"""

import argparse
import json
import sys
from contextlib import closing
from pathlib import Path
from typing import NamedTuple

from manga_pipeline import config, conversions, db, lock, pause, settings, state, workflow
from manga_pipeline.db import sql
from scripts import cutover


class _RollbackReport(NamedTuple):
    dry_run: bool
    cutover_at: str
    window_decisions: list[dict[str, object]]
    window_files: list[dict[str, object]]
    dropped_ids: tuple[int, ...]
    unlinked_paths: tuple[str, ...]
    inflight: cutover.InflightReport
    retired_resolve_owner: bool


def _write_json_atomic(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    try:
        part.write_bytes((json.dumps(data, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
        part.replace(path)
    except BaseException:
        part.unlink(missing_ok=True)
        raise


def _check_preconditions(conn: db.Connection) -> None:
    if pause.paused(conn) is None:
        msg = "automation is not paused: run `state pause` first"
        raise cutover.CutoverRefusedError(msg)
    waiting = pause.waiting(conn)
    if waiting:
        msg = f"{waiting} scheduled run(s) still hold lock.AUTOMATION"
        raise cutover.CutoverRefusedError(msg)
    if db.one_row(conn, sql.SQL("SELECT {}").format(lock.held_sql(sql.Literal("junk-resolve"))))[0]:
        msg = "junk-resolve run lock is still held"
        raise cutover.CutoverRefusedError(msg)
    claimed = int(db.one_row(conn, "SELECT count(*) FROM chapter WHERE status = 'claimed'")[0])
    if claimed:
        msg = f"{claimed} chapter(s) are still claimed"
        raise cutover.CutoverRefusedError(msg)
    pending = int(db.one_row(conn, "SELECT count(*) FROM published_file WHERE pending_path IS NOT NULL")[0])
    if pending:
        msg = f"{pending} published file(s) still have pending_path set"
        raise cutover.CutoverRefusedError(msg)
    non_rework_sql = sql.SQL(
        "SELECT count(*) FROM chapter WHERE kind = 'rewrite' AND NOT {rework} AND status <> 'done'"
    ).format(rework=workflow.REWORK.format(c=sql.Identifier("chapter")))
    non_rework = int(db.one_row(conn, non_rework_sql)[0])
    if non_rework:
        msg = f"{non_rework} open non-rework rewrite chapter(s) remain"
        raise cutover.CutoverRefusedError(msg)


def _window_decisions(conn: db.Connection, cutover_at: str) -> list[dict[str, object]]:
    rows = conn.execute(
        """SELECT d.id, d.series_key, d.nature, d.determiner, d.decided_at, d.retired_by, d.superseded_by
        FROM decision d
        WHERE d.decided_at >= %s
           OR EXISTS (
               SELECT 1 FROM act_row ar
               JOIN act a ON a.id = ar.act
               WHERE ar.decision = d.id AND a.at >= %s AND a.command <> 'junk journal replay'
           )
        ORDER BY d.id""",
        (cutover_at, cutover_at),
    ).fetchall()
    return [
        {
            "id": int(r[0]),
            "series_key": str(r[1]),
            "nature": str(r[2]),
            "determiner": str(r[3]),
            "decided_at": str(r[4]),
            "retired_by": None if r[5] is None else int(r[5]),
            "superseded_by": None if r[6] is None else int(r[6]),
        }
        for r in rows
    ]


def _window_files(conn: db.Connection, cutover_at: str) -> list[dict[str, object]]:
    rows = conn.execute(
        """SELECT pf.id, pf.series_id, pf.library_path, pf.junk_dossier, pf.junk_chapter
        FROM published_file pf
        LEFT JOIN dossier ds ON ds.id = pf.junk_dossier
        WHERE (ds.id IS NOT NULL AND ds.decided_at >= %s)
           OR (pf.junk_dossier IS NOT NULL AND pf.junk_chapter IS NULL)
        ORDER BY pf.id""",
        (cutover_at,),
    ).fetchall()
    return [
        {
            "id": int(r[0]),
            "series_id": int(r[1]),
            "library_path": str(r[2]),
            "junk_dossier": None if r[3] is None else int(r[3]),
            "junk_chapter": None if r[4] is None else int(r[4]),
        }
        for r in rows
    ]


def _drop_candidates(conn: db.Connection, cutover_at: str) -> list[db.Row]:
    query = sql.SQL(
        """SELECT id, staged_path FROM chapter
        WHERE status <> 'done' AND (({rework}) OR ({rebuild} AND discovered_at >= %s))
        ORDER BY id"""
    ).format(
        rework=workflow.REWORK.format(c=sql.Identifier("chapter")),
        rebuild=workflow.REBUILD.format(c=sql.Identifier("chapter")),
    )
    return conn.execute(query, (cutover_at,)).fetchall()


def _drop_chapters(
    cfg: config.Config, conn: db.Connection, rows: list[db.Row]
) -> tuple[tuple[int, ...], tuple[str, ...]]:
    ids = tuple(int(r["id"]) for r in rows)
    staged_paths = tuple(str(r["staged_path"]) for r in rows if r["staged_path"])
    if not ids:
        return ids, staged_paths
    id_list = list(ids)
    with db.transaction(conn):
        now = db.now(conn)
        conn.execute(
            """UPDATE chapter
            SET status = 'done', waiting_on = NULL, wait_data = NULL, claimed_by = NULL,
                redownload = NULL, retry_after = NULL, last_error = 'dropped: rollback',
                notes = NULL, staged_path = NULL, staged_size = NULL, updated_at = %s
            WHERE id = ANY(%s)""",
            (now, id_list),
        )
        conn.execute("DELETE FROM scan WHERE chapter_id = ANY(%s)", (id_list,))
        conn.execute("DELETE FROM offer WHERE chapter_id = ANY(%s)", (id_list,))
    for stored in staged_paths:
        config.to_local(cfg, stored).unlink(missing_ok=True)
    conversions.clean_links(cfg, conn)
    return ids, staged_paths


def _has_resolve_owner_keys(conn: db.Connection) -> bool:
    keys = [f"junk-resolve.{suffix}" for suffix in state.OWNER_KEYS]
    return conn.execute("SELECT 1 FROM meta WHERE key = ANY(%s) LIMIT 1", (keys,)).fetchone() is not None


def _run_rollback(cfg: config.Config, conn: db.Connection, args: argparse.Namespace) -> _RollbackReport:
    _check_preconditions(conn)
    cutover_at: str | None = args.since or workflow.get_meta(conn, cutover.CUTOVER_META)
    if not cutover_at:
        msg = f"missing --since and meta[{cutover.CUTOVER_META!r}]"
        raise cutover.CutoverRefusedError(msg)

    dry_run = bool(args.dry_run)
    win_decisions = _window_decisions(conn, cutover_at)
    win_files = _window_files(conn, cutover_at)
    to_drop = _drop_candidates(conn, cutover_at)
    # Preconditions 6 & 7 validate remaining open download chapters (excluding to_drop) before mutating anything.
    drop_ids = {int(r["id"]) for r in to_drop}
    inflight_preview = cutover.apply_inflight_rule(cfg, conn, direction="rollback", dry_run=True, exclude_ids=drop_ids)

    if dry_run:
        return _RollbackReport(
            dry_run=True,
            cutover_at=cutover_at,
            window_decisions=win_decisions,
            window_files=win_files,
            dropped_ids=tuple(int(r["id"]) for r in to_drop),
            unlinked_paths=tuple(str(r["staged_path"]) for r in to_drop if r["staged_path"]),
            inflight=inflight_preview,
            retired_resolve_owner=False,
        )

    dropped_ids, unlinked_paths = _drop_chapters(cfg, conn, to_drop)
    inflight = cutover.apply_inflight_rule(cfg, conn, direction="rollback", dry_run=False)
    retired = False
    if _has_resolve_owner_keys(conn):
        state.retire_owner(conn, "junk-resolve")
        retired = True
    with db.transaction(conn):
        conn.execute(
            "INSERT INTO meta (key, value) VALUES (%s, %s) ON CONFLICT (key) DO NOTHING",
            (cutover.ROLLED_BACK_META, db.now(conn)),
        )
    return _RollbackReport(
        dry_run=False,
        cutover_at=cutover_at,
        window_decisions=win_decisions,
        window_files=win_files,
        dropped_ids=dropped_ids,
        unlinked_paths=unlinked_paths,
        inflight=inflight,
        retired_resolve_owner=retired,
    )


def _report_dict(report: _RollbackReport) -> dict[str, object]:
    return {
        "dry_run": report.dry_run,
        "cutover_at": report.cutover_at,
        "window_decisions": report.window_decisions,
        "window_files": report.window_files,
        "dropped_ids": list(report.dropped_ids),
        "unlinked_paths": list(report.unlinked_paths),
        "inflight_before": report.inflight.before,
        "inflight_after": report.inflight.after,
        "rewound_ids": list(report.inflight.rewound_ids),
        "untouched_ids": list(report.inflight.untouched_ids),
        "keep_moved_ids": list(report.inflight.keep_moved_ids),
        "took_file_undone_ids": list(report.inflight.took_file_undone_ids),
        "retired_resolve_owner": report.retired_resolve_owner,
    }


def _format_report(report: _RollbackReport) -> str:
    mode = "DRY RUN" if report.dry_run else "DONE"
    lines = [
        f"Rollback {mode} (cutover_at={report.cutover_at}):",
        f"  window_decisions: {len(report.window_decisions)}",
        f"  window_files: {len(report.window_files)}",
        f"  dropped_rework_or_rebuild: {len(report.dropped_ids)}",
        f"  retired_resolve_owner: {report.retired_resolve_owner}",
        (
            f"  inflight: before={report.inflight.before} after={report.inflight.after} "
            f"rewound={len(report.inflight.rewound_ids)} untouched={len(report.inflight.untouched_ids)} "
            f"keep_moved={len(report.inflight.keep_moved_ids)} "
            f"took_file_undone={len(report.inflight.took_file_undone_ids)}"
        ),
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for `scripts.rollback`."""
    parser = argparse.ArgumentParser(description="Roll back live state before redeploying pre-merge main.")
    parser.add_argument("--config", help="config file (default: config.yaml)")
    parser.add_argument("--set", dest="sets", action="append", default=[], help="config override KEY=VALUE")
    parser.add_argument("--since", default=None, help="override cutover_at ISO timestamp")
    parser.add_argument("--report-out", type=Path, default=None, help="write JSON rollback report to FILE")
    parser.add_argument("--dry-run", action="store_true", help="check preconditions and print report without writing")
    args = parser.parse_args(argv)

    try:
        cfg = settings.load(config.load_machine(args.config, sets=args.sets), args.sets)
    except config.ConfigError as e:
        sys.stderr.write(f"{e}\n")
        return 2

    try:
        with closing(db.connect(cfg)) as conn:
            if args.dry_run:
                report = _run_rollback(cfg, conn, args)
            else:
                with lock.held(conn, (), idle=lock.EXCLUSIVE):
                    report = _run_rollback(cfg, conn, args)
    except (lock.LockHeld, cutover.CutoverRefusedError) as e:
        sys.stderr.write(f"rollback refused: {e}\n")
        return 2

    if args.report_out is not None:
        _write_json_atomic(args.report_out, _report_dict(report))
    sys.stdout.write(_format_report(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
