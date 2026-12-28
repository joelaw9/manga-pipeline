"""Cutover script: snapshot the legacy junk tables and switch live state to the decision store.

Idempotent and crash-rerunnable; writes 0 rows to legacy `junk_*` or `chapter_edit`. Holds `lock.IDLE` exclusive on
non-`--dry-run` invocations so manual CLI commands cannot overlap cutover.

Usage, from the project root:
    python -m scripts.cutover snapshot --out FILE [--config PATH] [--set KEY=VALUE]
    python -m scripts.cutover run --snapshot FILE --journal FILE --decided-src DIR
        [--decided-dst DIR] [--baseline-at ISO] [--skip-embeddings] [--dry-run] [--config PATH] [--set KEY=VALUE]
"""

import argparse
import json
import sys
from collections import Counter
from collections.abc import Collection
from contextlib import closing
from pathlib import Path, PurePosixPath
from typing import Literal, NamedTuple, TypeIs

from manga_pipeline import config, db, lock, pause, preflight, settings, workflow
from manga_pipeline.convert import plan
from manga_pipeline.junk import ml_embeddings, question_store
from scripts import convert_decisions, junk_journal

CONVERTED_META = "junk_redesign.converted_at"
CUTOVER_META = "junk_redesign.cutover_at"
ROLLED_BACK_META = "junk_redesign.rolled_back_at"
_EMBED_IO_WORKERS = 12
_JUNK_HOLD_PREFIXES = (
    "junk candidate ",
    "junk question ",
    "junk offer cannot apply:",
    "junk removal would leave ",
    "junk decision ",
    "junk stage failed",
    "RapidOCR returned NUL byte on ",
    "propose failed to converge within ",
)
_NON_JUNK_PREFIXES = (
    "chapter take chose ",
    "a better copy of the published ",
    "overrides ",
)
_NON_JUNK_EXACT = frozenset({"the series' volume basis is its override file, and it has none"})
_RESET_CHAPTER_SQL = """UPDATE chapter
SET stage = 'junk', status = 'ready', waiting_on = NULL, wait_data = NULL, claimed_by = NULL,
    attempts = 0, retry_after = NULL, last_error = NULL, staged_path = NULL, staged_size = NULL,
    library_path = NULL, convert_result = NULL, output_pages = NULL,
    comicinfo_series = NULL, comicinfo_volume = NULL, comicinfo_number = NULL,
    comicinfo_title = NULL, comicinfo_date = NULL, naming_kind = NULL,
    naming_volume_source = NULL, naming_unedited = NULL, junk_decided_at = NULL,
    junk_candidates = NULL, junk_new_series = NULL, updated_at = %s
WHERE id = ANY(%s)"""
_BACKFILL_PREV_SQL = """UPDATE published_file
SET previous_values = jsonb_set(previous_values, '{before,junk_dossier}', 'null'::jsonb)
WHERE jsonb_typeof(previous_values -> 'before') = 'object'
  AND NOT (previous_values -> 'before' ? 'junk_dossier')"""


class CutoverRefusedError(RuntimeError):
    """Raised when a cutover or rollback precondition fails before mutating anything."""


class UnknownHoldError(CutoverRefusedError):
    """Raised when a `junk/needs_human` chapter carries an unrecognized `last_error`."""


class InflightReport(NamedTuple):
    """Summary of open download chapters inspected and updated by `apply_inflight_rule`."""

    direction: Literal["cutover", "rollback"]
    before: dict[str, int]
    rewound_ids: tuple[int, ...]
    untouched_ids: tuple[int, ...]
    keep_moved_ids: tuple[int, ...]
    took_file_undone_ids: tuple[int, ...]
    unlinked_paths: tuple[str, ...]
    after: dict[str, int]


class _SnapshotTable(NamedTuple):
    max_id: int
    row_count: int


class _Snapshot(NamedTuple):
    taken_at: str
    junk_act: _SnapshotTable
    junk_decision: _SnapshotTable


class _RunReport(NamedTuple):
    dry_run: bool
    converted: convert_decisions.ConversionReport | None
    replayed: junk_journal.ReplayReport | None
    embeddings_inserted: int
    previous_values_updated: int
    inflight: InflightReport


def _read_table_landmark(conn: db.Connection, table: Literal["junk_act", "junk_decision"]) -> _SnapshotTable:
    if table == "junk_act":
        row = db.one_row(conn, "SELECT coalesce(max(id), 0), count(*) FROM junk_act")
    else:
        row = db.one_row(conn, "SELECT coalesce(max(id), 0), count(*) FROM junk_decision")
    return _SnapshotTable(max_id=int(row[0]), row_count=int(row[1]))


def take_snapshot(conn: db.Connection) -> dict[str, object]:
    """Read `(max_id, count)` for `junk_act` and `junk_decision` plus server time."""
    act = _read_table_landmark(conn, "junk_act")
    dec = _read_table_landmark(conn, "junk_decision")
    return {
        "taken_at": db.now(conn),
        "junk_act": {"max_id": act.max_id, "count": act.row_count},
        "junk_decision": {"max_id": dec.max_id, "count": dec.row_count},
    }


def _write_json_atomic(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    try:
        part.write_bytes((json.dumps(data, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
        part.replace(path)
    except BaseException:
        part.unlink(missing_ok=True)
        raise


def _is_dict(raw: object) -> TypeIs[dict[object, object]]:
    return isinstance(raw, dict)


def _parse_table_landmark(raw: object, name: str) -> _SnapshotTable:
    if not _is_dict(raw):
        msg = f"snapshot.{name}: expected JSON object"
        raise CutoverRefusedError(msg)
    max_id = raw.get("max_id")
    count = raw.get("count")
    if type(max_id) is not int or type(count) is not int:
        msg = f"snapshot.{name}: max_id and count must be integers"
        raise CutoverRefusedError(msg)
    return _SnapshotTable(max_id=max_id, row_count=count)


def _load_snapshot(path: Path) -> _Snapshot:
    raw: object = json.loads(path.read_text(encoding="utf-8"))
    if not _is_dict(raw):
        msg = f"snapshot file {path}: expected JSON object"
        raise CutoverRefusedError(msg)
    taken_at = raw.get("taken_at")
    if not isinstance(taken_at, str) or not taken_at:
        msg = f"snapshot file {path}: missing taken_at string"
        raise CutoverRefusedError(msg)
    return _Snapshot(
        taken_at=taken_at,
        junk_act=_parse_table_landmark(raw.get("junk_act"), "junk_act"),
        junk_decision=_parse_table_landmark(raw.get("junk_decision"), "junk_decision"),
    )


def classify_junk_hold(cfg: config.Config, last_error: str | None) -> Literal["non_junk", "junk"]:
    """Classify a `junk/needs_human` chapter's `last_error` as non-junk (untouched) or junk (rewound).

    Raises `UnknownHoldError` for None or any unrecognized reason so cutover/rollback refuses before mutating state.
    """
    if not last_error:
        msg = "empty last_error on junk/needs_human chapter"
        raise UnknownHoldError(msg)
    overrides_prefix = str(config.abs_path(cfg["paths"]["naming_overrides"]))
    is_non_junk = (
        workflow.COPY_HELD in last_error
        or last_error.startswith(_NON_JUNK_PREFIXES)
        or last_error in _NON_JUNK_EXACT
        or (last_error.startswith("the series has ") and " published files of this chapter:" in last_error)
        or (": volume " in last_error and " is not a whole number" in last_error)
        or last_error.startswith(overrides_prefix)
        or ".yaml:" in last_error
    )
    if is_non_junk:
        return "non_junk"
    is_junk = (
        last_error.startswith(_JUNK_HOLD_PREFIXES)
        or (last_error.startswith("OCR text of ") and " holds a NUL character" in last_error)
        or last_error == plan.DROPS_EVERY_PAGE
    )
    if is_junk:
        return "junk"
    msg = f"unrecognized junk/needs_human reason: {last_error!r}"
    raise UnknownHoldError(msg)


def _staged_exists(cfg: config.Config, row: db.Row) -> bool:
    staged_path = row["staged_path"]
    if not staged_path:
        return False
    return config.to_local(cfg, str(staged_path)).is_file()


def classify_publish_chapters(
    cfg: config.Config,
    conn: db.Connection,
    *,
    exclude_ids: Collection[int] = (),
) -> tuple[list[db.Row], list[db.Row]]:
    """Partition open `download` chapters at `stage='publish'` into `(rewind_rows, keep_moved_rows)`.

    Refuses (`CutoverRefusedError`) if any chapter's staged file is missing and not already moved to the library.
    """
    excluded = list(exclude_ids)
    rows = conn.execute(
        """SELECT c.*, s.folder AS series_folder
        FROM chapter c
        JOIN series s ON s.id = c.series_id
        WHERE c.kind = 'download' AND c.status <> 'done' AND c.stage = 'publish'
          AND NOT (c.id = ANY(%s::bigint[]))
        ORDER BY c.id""",
        (excluded,),
    ).fetchall()
    rewind_rows: list[db.Row] = []
    keep_moved_rows: list[db.Row] = []
    for row in rows:
        cid = int(row["id"])
        if _staged_exists(cfg, row):
            rewind_rows.append(row)
            continue
        if row["published_file_id"] is not None:
            msg = f"chapter {cid} at publish (replacing file {row['published_file_id']}) is missing staged file"
            raise CutoverRefusedError(msg)
        folder = row["series_folder"]
        lib_path = row["library_path"]
        staged_size = row["staged_size"]
        if folder and lib_path and staged_size is not None:
            target = config.to_local(cfg, str(folder)) / PurePosixPath(str(lib_path)).name
            if target.is_file() and target.stat().st_size == int(staged_size):
                keep_moved_rows.append(row)
                continue
        msg = f"chapter {cid} at publish is missing staged file and target is not moved at expected size"
        raise CutoverRefusedError(msg)
    return rewind_rows, keep_moved_rows


def _count_by_stage_status(rows: list[db.Row]) -> dict[str, int]:
    counts = Counter(f"{r['stage']}/{r['status']}" for r in rows)
    return dict(sorted(counts.items()))


def _classify_junk_state(cfg: config.Config, row: db.Row) -> bool:
    """Return True if a `stage='junk'` open download row should be rewound, False if untouched."""
    cid = int(row["id"])
    status = str(row["status"])
    waiting_on = row["waiting_on"]
    if status == "waiting" and waiting_on == "open_copy":
        return False
    if (status == "waiting" and waiting_on == "junk_decision") or status == "ready":
        return True
    if status == "needs_human":
        try:
            return classify_junk_hold(cfg, row["last_error"]) == "junk"
        except UnknownHoldError as e:
            msg = f"chapter {cid}: {e}"
            raise UnknownHoldError(msg) from e
    msg = f"chapter {cid} has unsupported junk state {status}/{waiting_on}"
    raise CutoverRefusedError(msg)


def _should_rewind_row(
    cfg: config.Config,
    row: db.Row,
    pub_rewind_ids: set[int],
    pub_keep_ids: set[int],
) -> bool:
    cid = int(row["id"])
    stage = str(row["stage"])
    if str(row["status"]) == "claimed":
        msg = f"chapter {cid} is still claimed at {stage}"
        raise CutoverRefusedError(msg)
    if stage in ("discover", "validate", "confirm"):
        return False
    if stage == "publish":
        return cid in pub_rewind_ids and cid not in pub_keep_ids
    if stage == "junk":
        return _classify_junk_state(cfg, row)
    if stage in ("convert", "comicinfo"):
        return True
    msg = f"chapter {cid} has unexpected stage {stage!r}"
    raise CutoverRefusedError(msg)


def _classify_inflight_rows(
    cfg: config.Config,
    conn: db.Connection,
    open_rows: list[db.Row],
    *,
    exclude_ids: Collection[int] = (),
) -> tuple[list[db.Row], list[db.Row], set[int]]:
    pub_rewind, pub_keep = classify_publish_chapters(cfg, conn, exclude_ids=exclude_ids)
    pub_rewind_ids = {int(r["id"]) for r in pub_rewind}
    pub_keep_ids = {int(r["id"]) for r in pub_keep}
    rewound: list[db.Row] = []
    untouched: list[db.Row] = []
    for row in open_rows:
        if _should_rewind_row(cfg, row, pub_rewind_ids, pub_keep_ids):
            rewound.append(row)
        else:
            untouched.append(row)
    return rewound, untouched, pub_keep_ids


def apply_inflight_rule(
    cfg: config.Config,
    conn: db.Connection,
    *,
    direction: Literal["cutover", "rollback"],
    dry_run: bool = False,
    exclude_ids: Collection[int] = (),
) -> InflightReport:
    """Apply the shared in-flight download chapter rule for cutover or rollback.

    Validates all `publish` and `junk/needs_human` chapters (excluding `exclude_ids`) before opening the write
    transaction. Never writes legacy `junk_*` or `chapter_edit`.
    """
    excluded = list(exclude_ids)
    open_rows = conn.execute(
        "SELECT * FROM chapter WHERE kind = 'download' AND status <> 'done' "
        "AND NOT (id = ANY(%s::bigint[])) ORDER BY id",
        (excluded,),
    ).fetchall()
    before = _count_by_stage_status(open_rows)
    rewound, untouched, keep_moved_ids = _classify_inflight_rows(cfg, conn, open_rows, exclude_ids=excluded)
    rewound_ids = tuple(int(r["id"]) for r in rewound)
    untouched_ids = tuple(int(r["id"]) for r in untouched)
    took_ids = tuple(int(r["id"]) for r in rewound if r["took_file"])
    staged_paths = tuple(str(r["staged_path"]) for r in rewound if r["staged_path"])

    if dry_run:
        after_counter = Counter(f"{r['stage']}/{r['status']}" for r in untouched)
        if rewound_ids:
            after_counter["junk/ready"] += len(rewound_ids)
        return InflightReport(
            direction=direction,
            before=before,
            rewound_ids=rewound_ids,
            untouched_ids=untouched_ids,
            keep_moved_ids=tuple(sorted(keep_moved_ids)),
            took_file_undone_ids=took_ids,
            unlinked_paths=staged_paths,
            after=dict(sorted(after_counter.items())),
        )

    if rewound_ids:
        id_list = list(rewound_ids)
        with db.transaction(conn):
            now = db.now(conn)
            if took_ids:
                took_list = list(took_ids)
                conn.execute("DELETE FROM volume_cover WHERE chapter_id = ANY(%s)", (took_list,))
                conn.execute(
                    "UPDATE chapter SET published_file_id = NULL, took_file = false WHERE id = ANY(%s)",
                    (took_list,),
                )
            conn.execute(_RESET_CHAPTER_SQL, (now, id_list))
            for cid in id_list:
                workflow.replace_notes(conn, cid, "convert:", ())
            conn.execute("DELETE FROM scan WHERE chapter_id = ANY(%s)", (id_list,))

    for stored in staged_paths:
        config.to_local(cfg, stored).unlink(missing_ok=True)

    after_rows = conn.execute(
        "SELECT stage, status FROM chapter WHERE kind = 'download' AND status <> 'done' ORDER BY id"
    ).fetchall()
    return InflightReport(
        direction=direction,
        before=before,
        rewound_ids=rewound_ids,
        untouched_ids=untouched_ids,
        keep_moved_ids=tuple(sorted(keep_moved_ids)),
        took_file_undone_ids=took_ids,
        unlinked_paths=staged_paths,
        after=_count_by_stage_status(after_rows),
    )


def _check_common_preconditions(conn: db.Connection) -> None:
    if workflow.get_meta(conn, ROLLED_BACK_META) is not None:
        msg = (
            f"database carries {ROLLED_BACK_META}; refusing re-cutover until new tables and "
            "junk_redesign.* meta keys are explicitly reset"
        )
        raise CutoverRefusedError(msg)
    if pause.paused(conn) is None:
        msg = "automation is not paused: run `state pause` first"
        raise CutoverRefusedError(msg)
    waiting = pause.waiting(conn)
    if waiting:
        msg = f"{waiting} scheduled run(s) still hold lock.AUTOMATION"
        raise CutoverRefusedError(msg)
    claimed = int(db.one_row(conn, "SELECT count(*) FROM chapter WHERE status = 'claimed'")[0])
    if claimed:
        msg = f"{claimed} chapter(s) are still claimed"
        raise CutoverRefusedError(msg)
    open_rewrites = int(db.one_row(conn, "SELECT count(*) FROM chapter WHERE kind = 'rewrite' AND status <> 'done'")[0])
    if open_rewrites:
        msg = f"{open_rewrites} open rewrite chapter(s) remain"
        raise CutoverRefusedError(msg)
    pending_files = int(db.one_row(conn, "SELECT count(*) FROM published_file WHERE pending_path IS NOT NULL")[0])
    if pending_files:
        msg = f"{pending_files} published file(s) still have pending_path set"
        raise CutoverRefusedError(msg)


def _check_snapshot(conn: db.Connection, snapshot: _Snapshot) -> None:
    targets: tuple[tuple[Literal["junk_act", "junk_decision"], _SnapshotTable], ...] = (
        ("junk_act", snapshot.junk_act),
        ("junk_decision", snapshot.junk_decision),
    )
    for name, expected in targets:
        actual = _read_table_landmark(conn, name)
        if actual != expected:
            msg = (
                f"{name} drifted since snapshot ({snapshot.taken_at}): "
                f"expected max_id={expected.max_id} count={expected.row_count}, "
                f"got max_id={actual.max_id} count={actual.row_count}"
            )
            raise CutoverRefusedError(msg)


def _journal_image_folders(journal: dict[str, junk_journal.Json]) -> list[str]:
    raw_entries = journal.get("entries")
    if not isinstance(raw_entries, list):
        msg = "journal.entries must be a list"
        raise CutoverRefusedError(msg)
    folders: list[str] = []
    for item in raw_entries:
        if isinstance(item, dict) and item.get("op") == "decide":
            img = item.get("images")
            if isinstance(img, str) and img:
                folders.append(img)
    return folders


def _check_ml_model(cfg: config.Config, *, skip_embeddings: bool) -> None:
    if skip_embeddings:
        return
    if not cfg["junk"]["ml_model"].strip():
        msg = "junk.ml_model is empty (set it or pass --skip-embeddings)"
        raise CutoverRefusedError(msg)
    problem = preflight.ml_model(cfg)
    if problem is not None:
        msg = f"ML model preflight failed: {problem}"
        raise CutoverRefusedError(msg)


def _record_cutover_at(conn: db.Connection) -> None:
    with db.transaction(conn):
        conn.execute(
            "INSERT INTO meta (key, value) VALUES (%s, %s) ON CONFLICT (key) DO NOTHING",
            (CUTOVER_META, db.now(conn)),
        )


def _backfill_previous_values(conn: db.Connection, *, dry_run: bool) -> int:
    if dry_run:
        return int(
            db.one_row(
                conn,
                """SELECT count(*) FROM published_file
                WHERE jsonb_typeof(previous_values -> 'before') = 'object'
                  AND NOT (previous_values -> 'before' ? 'junk_dossier')""",
            )[0]
        )
    with db.transaction(conn):
        return conn.execute(_BACKFILL_PREV_SQL).rowcount


def _format_report(report: _RunReport) -> str:
    mode = "DRY RUN (advisory: read without exclusive lock; state may drift)" if report.dry_run else "DONE"
    lines = [f"Cutover {mode}:"]
    if report.converted is not None:
        c = report.converted
        lines.append(
            f"  converted: decisions={c.converted_decisions} inserted={c.changed} "
            f"folders_missing={c.folders_missing} conflicts={len(c.conflicts)} "
            f"collisions={c.collisions} band_resigned={c.band_resigned} "
            f"wordings_added={c.wordings_added} disk_s={c.disk_s:.2f} db_s={c.db_s:.2f}"
        )
    else:
        lines.append("  converted: skipped (already converted or dry-run)")
    if report.replayed is not None:
        r = report.replayed
        lines.append(
            f"  replayed: applied={r.applied} updated={r.updated} retired={r.retired} "
            f"skipped={r.skipped} superseded={len(r.superseded)} "
            f"human_protected={len(r.human_protected)} changed_since={len(r.changed_since)} "
            f"unresolved_resolves={len(r.unresolved_resolves)} unmatched_imports={len(r.unmatched_imports)}"
        )
        lines.extend(
            f"    human_protected: {entry.series_key} {entry.key_kind}={entry.key_value} "
            f"id={entry.old_id} {entry.old_nature} vs {entry.new_nature}"
            for entry in r.human_protected
        )
        lines.extend(
            f"    changed_since: {entry.series_key} {entry.key_kind}={entry.key_value} "
            f"id={entry.old_id} {entry.old_nature} vs {entry.new_nature}"
            for entry in r.changed_since
        )
        lines.extend(
            f"    superseded: {entry.series_key} {entry.key_kind}={entry.key_value} "
            f"id={entry.old_id} {entry.old_nature} -> {entry.new_nature}"
            for entry in r.superseded
        )
    else:
        lines.append("  replayed: skipped (dry-run)")
    lines.append(f"  embeddings_inserted: {report.embeddings_inserted}")
    lines.append(f"  previous_values_updated: {report.previous_values_updated}")
    inf = report.inflight
    lines.append(
        f"  inflight ({inf.direction}): before={inf.before} after={inf.after} "
        f"rewound={len(inf.rewound_ids)} untouched={len(inf.untouched_ids)} "
        f"keep_moved={len(inf.keep_moved_ids)} took_file_undone={len(inf.took_file_undone_ids)}"
    )
    return "\n".join(lines) + "\n"


def _run_cutover(cfg: config.Config, conn: db.Connection, args: argparse.Namespace) -> _RunReport:
    try:
        snapshot = _load_snapshot(args.snapshot)
        journal = junk_journal.read_journal(args.journal)
    except (OSError, ValueError) as e:
        raise CutoverRefusedError(str(e)) from e
    baseline_arg: str | None = args.baseline_at
    raw_base = journal.get("baseline_at")
    baseline_at = baseline_arg if baseline_arg is not None else (raw_base if isinstance(raw_base, str) else None)

    live_decided_root = config.abs_path(cfg["paths"]["candidates"]) / question_store.DECIDED
    decided_dst: Path = args.decided_dst if args.decided_dst is not None else live_decided_root
    decided_src: Path = args.decided_src
    dry_run = bool(args.dry_run)
    skip_embeddings = bool(args.skip_embeddings)

    # All 9 preconditions checked before any write.
    _check_common_preconditions(conn)
    _check_snapshot(conn, snapshot)
    try:
        junk_journal.verify_image_folders(decided_src, decided_dst, _journal_image_folders(journal))
    except (RuntimeError, ValueError) as e:
        raise CutoverRefusedError(str(e)) from e
    _check_ml_model(cfg, skip_embeddings=skip_embeddings)
    # Preconditions 6 & 7 validate publish and junk/needs_human chapters before mutating anything.
    inflight_preview = apply_inflight_rule(cfg, conn, direction="cutover", dry_run=True)

    if dry_run:
        prev_count = _backfill_previous_values(conn, dry_run=True)
        return _RunReport(
            dry_run=True,
            converted=None,
            replayed=None,
            embeddings_inserted=0,
            previous_values_updated=prev_count,
            inflight=inflight_preview,
        )

    converted: convert_decisions.ConversionReport | None = None
    if workflow.get_meta(conn, CONVERTED_META) is None:
        converted = convert_decisions.convert(
            conn,
            live_decided_root,
            on_commit=lambda c: workflow.set_meta(c, CONVERTED_META, db.now(c)),
        )
    replayed = junk_journal.replay_journal(
        conn,
        journal,
        options=junk_journal.ReplayOptions(
            decided_src=decided_src,
            decided_dst=decided_dst,
            overwrite_human=False,
            baseline_at=baseline_at,
            require_images=True,
        ),
    )
    emb_inserted = 0
    if not skip_embeddings:
        roots = tuple(dict.fromkeys((decided_dst, live_decided_root)))
        emb_inserted = ml_embeddings.sync_missing(
            cfg,
            conn,
            ml_embeddings.SyncOptions(threads=0, io_workers=_EMBED_IO_WORKERS, decided_roots=roots),
        )
    prev_updated = _backfill_previous_values(conn, dry_run=False)
    inflight = apply_inflight_rule(cfg, conn, direction="cutover", dry_run=False)
    _record_cutover_at(conn)
    return _RunReport(
        dry_run=False,
        converted=converted,
        replayed=replayed,
        embeddings_inserted=emb_inserted,
        previous_values_updated=prev_updated,
        inflight=inflight,
    )


def _add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", help="config file (default: config.yaml)")
    parser.add_argument("--set", dest="sets", action="append", default=[], help="config override KEY=VALUE")


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for `snapshot` and `run`."""
    parser = argparse.ArgumentParser(description="Cutover legacy junk state to the redesigned store.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    snap = sub.add_parser("snapshot", help="snapshot junk_act and junk_decision landmarks")
    _add_common_args(snap)
    snap.add_argument("--out", type=Path, required=True, help="output snapshot JSON path")

    run_p = sub.add_parser("run", help="run idempotent cutover against the configured database")
    _add_common_args(run_p)
    run_p.add_argument("--snapshot", type=Path, required=True, help="input snapshot JSON path")
    run_p.add_argument("--journal", type=Path, required=True, help="input delta journal JSON path")
    run_p.add_argument("--decided-src", type=Path, required=True, help="source folder of journal decided/ images")
    run_p.add_argument("--decided-dst", type=Path, default=None, help="override destination decided/ root")
    run_p.add_argument(
        "--baseline-at", default=None, help="ISO cutoff for changed_since (default: journal baseline_at)"
    )
    run_p.add_argument("--skip-embeddings", action="store_true", help="skip ml_embeddings.sync_missing")
    run_p.add_argument("--dry-run", action="store_true", help="verify preconditions and print plan without writing")

    args = parser.parse_args(argv)
    try:
        cfg = settings.load(config.load_machine(args.config, sets=args.sets), args.sets)
    except config.ConfigError as e:
        sys.stderr.write(f"{e}\n")
        return 2

    if args.cmd == "snapshot":
        with db.read_only_snapshot(cfg) as conn:
            data = take_snapshot(conn)
        _write_json_atomic(args.out, data)
        sys.stdout.write(f"Wrote cutover snapshot -> {args.out}\n")
        return 0

    try:
        with closing(db.connect(cfg)) as conn:
            if args.dry_run:
                report = _run_cutover(cfg, conn, args)
            else:
                with lock.held(conn, (), idle=lock.EXCLUSIVE):
                    report = _run_cutover(cfg, conn, args)
    except (lock.LockHeld, CutoverRefusedError) as e:
        sys.stderr.write(f"cutover refused: {e}\n")
        return 2
    sys.stdout.write(_format_report(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
