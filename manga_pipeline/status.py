"""The status command (SPEC "CLI", "Needs human"): what is where, what waits and on what, and what needs a human.

Also the series titles changed at the sources, the series whose names are due a rename (SPEC "Retroactive updates",
Series names; read after the rest, in a snapshot of its own), and the Discord reports not sent.

Read-only: it never creates, migrates or writes the database.
"""

import math
from collections.abc import Sequence
from contextlib import closing
from datetime import datetime, timedelta
from typing import NamedTuple, TypedDict

from manga_pipeline import (
    config,
    conversions,
    db,
    kavita_link,
    names,
    notify,
    pause,
    rename,
    rewrite,
    strip,
    validation,
    workflow,
)
from manga_pipeline.db import sql
from manga_pipeline.junk import dossier_store, ml_embeddings, ml_scorer, question_store, reach, resolver_store
from manga_pipeline.metadata import merge, naming, tags

TITLES_SHOWN_DAYS = 30  # status lists the series titles changed at the sources this many days back
REFILL_DAYS = 7  # status reports the junk refill over this many days back
NOTES_SHOWN_DAYS = 7  # status lists the notes of done chapters updated this many days back; older ones are counted
ROUTINE_NOTES = (validation.BLANK_NOTE, validation.WIDTH_NOTE)  # counted apart for done chapters


def run(cfg: config.Config) -> list[str]:
    """Return the status report as lines."""
    meta = ml_scorer.read_meta(cfg)  # manifest is on the share: read outside the snapshot
    with closing(db.read_only(cfg)) as conn:
        with conn.transaction():  # read_only's transactions are repeatable-read: 1 snapshot
            lines = report(conn, cfg["workflow"]["attempt_limit"])
            ml_lines = _ml_model(cfg, conn, meta)
            run = rename.read_db(cfg, conn, None, for_status=True)
        names = rename.waiting(cfg, run)  # override files: a share read, outside the snapshot
    return [*lines, *ml_lines, "Series names waiting for series rename:", *(names or ["  none"])]


def report(conn: db.Connection, attempt_limit: int) -> list[str]:
    """Return the status report as lines, read in 1 read transaction so its sections agree while a part runs."""
    if db.in_transaction(conn):
        return _report(conn, attempt_limit)
    with conn.transaction():  # read_only's transactions are repeatable-read: 1 snapshot
        return _report(conn, attempt_limit)


def _pause(conn: db.Connection) -> list[str]:
    """Return the automation's pause line, first in the report, when it is paused (SPEC "Parts"); else none."""
    since = pause.paused(conn)
    return [] if since is None else [f"Automation paused since {since}: state resume ends it"]


def _redownload(row: db.Row) -> str:
    state = workflow.read_redownload(row["redownload"])
    expected = state.get("expected")
    now = (
        f"waiting on {expected['source']} chapter {expected['chapter_id']} since {expected['enqueued_at']}"
        if expected
        else "picking the next source"
    )
    tried = ", ".join(state.get("tried") or []) or "none"
    return f"  chapter {row['id']} ({row['name']} / {row['identity']}): {now}; tried: {tried}"


def _report(conn: db.Connection, attempt_limit: int) -> list[str]:
    return [
        *_pause(conn),
        *_chapters(conn),
        *_runs(conn),
        *_claims(conn),
        *_waits(conn),
        *_baseline_waits(conn),
        *_unattached(conn),
        *_rewrites(conn, attempt_limit),
        *_conversions(conn),
        *_needs_human(conn),
        *_junk_refill(conn),
        *junk_dossier_lines(conn),
        *_titles(conn),
        *_discord(conn),
        *_redownloads(conn),
        *_notes(conn),
        *_series_notes(conn),
        *_numbering_gaps(conn),
        *_not_taken(conn),
        *_unconfirmed(conn),
    ]


class Claim(NamedTuple):
    """A claimed chapter: its owner, id, series name, stage and claim age in whole minutes."""

    owner: str
    chapter: int
    series: str
    stage: str
    minutes: int


def chapter_counts(conn: db.Connection) -> list[tuple[str, str, int]]:
    """Return (stage, status, chapters) by stage order, then status."""
    rows = conn.execute("SELECT stage, status, count(*) AS n FROM chapter GROUP BY stage, status").fetchall()
    rows.sort(key=lambda r: (workflow.STAGES.index(r["stage"]), r["status"]))
    return [(r["stage"], r["status"], r["n"]) for r in rows]


def runs(conn: db.Connection) -> dict[str, dict[str, str]]:
    """Return {owner: {last_start | last_end | last_result | ...: value}} from meta, by owner."""
    out: dict[str, dict[str, str]] = {}
    for key, value in conn.execute("SELECT key, value FROM meta WHERE key LIKE '%%.last_%%' ORDER BY key"):
        who, what = key.rsplit(".", 1)
        out.setdefault(who, {})[what] = value
    return dict(sorted(out.items()))


def claims(conn: db.Connection, now: datetime) -> list[Claim]:
    """Return the claimed chapters by owner, oldest first."""
    rows = conn.execute(
        """SELECT c.id, c.claimed_by, c.stage, c.updated_at, s.name FROM chapter c JOIN series s ON s.id = c.series_id
        WHERE c.status = 'claimed' ORDER BY c.claimed_by, c.updated_at"""
    ).fetchall()
    return [
        Claim(
            r["claimed_by"],
            r["id"],
            r["name"],
            r["stage"],
            int((now - datetime.fromisoformat(r["updated_at"])).total_seconds() // 60),
        )
        for r in rows
    ]


def waits(conn: db.Connection) -> list[tuple[str, int]]:
    """Return (waiting_on, chapters) of the waiting chapters, by waiting_on."""
    rows = conn.execute(
        "SELECT waiting_on, count(*) AS n FROM chapter WHERE status = 'waiting' GROUP BY waiting_on ORDER BY waiting_on"
    ).fetchall()
    return [(r["waiting_on"], r["n"]) for r in rows]


def needs_human(conn: db.Connection) -> list[tuple[str, str]]:
    """Return (text, fix) per needs_human series, then chapter (workflow.human_line), by id."""
    series = conn.execute(
        "SELECT id, name, status_reason, origin, admitted_at FROM series WHERE status = 'needs_human' ORDER BY id"
    ).fetchall()
    chapters = conn.execute(
        """SELECT c.id, c.identity, c.stage, c.published_file_id, c.staged_path, c.last_error, s.name
        FROM chapter c JOIN series s ON s.id = c.series_id
        WHERE c.status = 'needs_human' ORDER BY c.id"""
    ).fetchall()
    human = [workflow.human_line("series", r, r["status_reason"]) for r in series]
    return human + [workflow.human_line("chapter", r, r["last_error"]) for r in chapters]


def _chapters(conn: db.Connection) -> list[str]:
    lines = ["Chapters by stage and status:"]
    return lines + ([f"  {stage:<10} {st:<12} {n}" for stage, st, n in chapter_counts(conn)] or ["  none"])


def _runs(conn: db.Connection) -> list[str]:
    lines = ["Runs (per part and machine; last start, end, result):"]
    return lines + (
        [
            f"  {who:<24} {r.get('last_start', '-')}  {r.get('last_end', '-')}  {r.get('last_result', '-')}"
            for who, r in runs(conn).items()
        ]
        or ["  none"]
    )


def _claims(conn: db.Connection) -> list[str]:
    lines = ["Claims (by owner, oldest first, with their age):"]
    now = datetime.fromisoformat(db.now(conn))
    return lines + (
        [f"  {c.owner}: chapter {c.chapter} ({c.series}, at {c.stage}) for {c.minutes} min" for c in claims(conn, now)]
        or ["  none"]
    )


def _waits(conn: db.Connection) -> list[str]:
    lines = ["Waits:"]
    return lines + ([f"  {on:<18} {n}" for on, n in waits(conn)] or ["  none"])


def _baseline_waits(conn: db.Connection) -> list[str]:
    lines = ["Series waiting on baseline:"]
    rows = conn.execute(
        """SELECT s.id, s.name, count(*) AS n FROM chapter c JOIN series s ON s.id = c.series_id
        WHERE c.status = 'waiting' AND c.waiting_on = 'baseline' GROUP BY s.id ORDER BY s.name"""
    ).fetchall()
    return lines + ([f"  {r['name']} (series {r['id']}): {r['n']} chapter(s)" for r in rows] or ["  none"])


def _unattached(conn: db.Connection) -> list[str]:
    lines = ["New series published, waiting for Kavita to list them:"]
    rows = conn.execute(
        sql.SQL("""SELECT s.id, s.comicinfo_series, MIN(h.handled_at) AS since FROM series s
        JOIN handled_chapter h ON h.series_id = s.id AND h.outcome = 'published'
        WHERE {} GROUP BY s.id ORDER BY s.id""").format(kavita_link.UNATTACHED)
    ).fetchall()
    return lines + (
        [f"  {r['comicinfo_series']} (series {r['id']}): published {r['since']}" for r in rows] or ["  none"]
    )


def _rewrites(conn: db.Connection, limit: int) -> list[str]:
    lines = ["Rewrites (queued, waiting for Kavita, failed):"]
    rows = conn.execute(
        """SELECT id, library_path, pending_path, pending_step, pending_error, pending_attempts, indexed_since
        FROM published_file
        WHERE pending_path IS NOT NULL OR indexed_since IS NOT NULL OR pending_error IS NOT NULL
            OR carry_cover IS TRUE
        ORDER BY id"""
    ).fetchall()
    open_rewrites = rewrite.open_count(conn)
    if open_rewrites:
        lines.append(f"  rewrite chapters open: {open_rewrites}")
    unknown = conn.execute(
        """SELECT p.id, p.series_id, s.name, p.library_path FROM published_file p
        JOIN series s ON s.id = p.series_id
        WHERE p.cover_state IS NULL ORDER BY p.series_id, p.id"""
    ).fetchall()
    if unknown:  # read by export's next comparison; an unreadable file stays here, logged
        series_count = len({r["series_id"] for r in unknown})
        lines.append(f"  series with published files whose cover is not known yet: {series_count}")
        lines += [f"    series {r['series_id']} ({r['name']}): {r['library_path']}" for r in unknown]
    given_up = conn.execute(
        """SELECT w.series_id, s.name, w.volume, w.last_error FROM volume_cover_wanted w
        JOIN series s ON s.id = w.series_id WHERE w.attempts >= %s ORDER BY w.series_id, w.volume""",
        (limit,),
    ).fetchall()
    lines += [
        f"  series {r['series_id']} ({r['name']}) volume {r['volume']} cover not fetched: {r['last_error']}"
        for r in given_up
    ]
    if not (rows or open_rewrites or unknown or given_up):
        lines.append("  none")
    return lines + [_rewrite_file(r, limit) for r in rows]


def _conversions(conn: db.Connection) -> list[str]:
    """Count the adopted files not converted, the conversions and the rebuilds open; list each adopted file left as is.

    Left as it is: not busy, and named only by done chapters (SPEC "State"). Why: its last chapter's drop reason, or
    "replacement given up" for one done at publish without a drop. A restored adopted file (`rewrite restore`; only a
    restore sets an adopted file's previous version) is counted on 1 line instead.
    """
    adopted, restored = db.one_row(
        conn,
        """SELECT count(*), count(*) FILTER (WHERE previous IS NOT NULL)
        FROM published_file WHERE origin = 'library'""",
    )
    rebuild = workflow.REBUILD.format(c=sql.Identifier("chapter"))
    counts = db.one_row(
        conn,
        sql.SQL("""SELECT count(*) FILTER (WHERE NOT {rebuild}) AS opened,
            count(*) FILTER (WHERE {rebuild}) AS rebuilds,
            count(*) FILTER (WHERE {rebuild} AND stage = 'junk' AND status = 'waiting') AS at_junk,
            count(*) FILTER (WHERE {rebuild} AND status = 'needs_human') AS held
        FROM chapter WHERE {open}""").format(rebuild=rebuild, open=conversions.OPEN),
    )
    opened = counts["opened"]
    rows = conn.execute(
        sql.SQL("""SELECT p.id, p.library_path, c.id AS chapter_id, c.stage, c.last_error FROM published_file p
        JOIN (SELECT DISTINCT ON (published_file_id) id, published_file_id, stage, last_error FROM chapter
            WHERE published_file_id IS NOT NULL ORDER BY published_file_id, id DESC) c ON c.published_file_id = p.id
        WHERE p.origin = 'library' AND p.previous IS NULL AND NOT {busy} ORDER BY p.id""").format(
            busy=rewrite.BUSY.format(p=sql.Identifier("p"))
        )
    ).fetchall()
    lines = ["Adopted files:"]
    if adopted or opened:
        lines.append(f"  {adopted} not converted, {opened} conversion(s) open")
    if counts["rebuilds"]:
        rebuilds, at_junk, held = counts["rebuilds"], counts["at_junk"], counts["held"]
        lines.append(f"  {rebuilds} rebuild(s) open ({at_junk} waiting at junk, {held} needs_human)")
    if restored:
        lines.append(f"  {restored} restored adopted file(s), not converted again until a person acts")
    for r in rows:
        dropped = workflow.is_dropped(r["last_error"])
        why = "replacement given up" if r["stage"] == "publish" and not dropped else r["last_error"]
        lines.append(f"  file {r['id']} ({r['library_path']}) left as it is: chapter {r['chapter_id']}, {why}")
    return lines if len(lines) > 1 else [*lines, "  none"]


def _rewrite_file(r: db.Row, limit: int) -> str:
    """1 published file's rewrite line: failed (with its fix once given up: limit attempts), queued or waiting."""
    stuck = r["pending_path"] is None or r["pending_attempts"] >= limit
    if r["pending_error"] and not stuck:
        return f"  file {r['id']} ({r['library_path']}): {r['pending_error']} (tried again by export)"
    if r["pending_error"]:
        fix = f"rewrite retry {r['id']}"
        if not rewrite.past_rename(r["pending_path"], r["pending_step"]):
            fix += f", or rewrite drop {r['id']}"
        return f"  file {r['id']} ({r['library_path']}): {r['pending_error']} -> {fix}"
    if r["pending_path"]:
        return f"  file {r['id']} ({r['library_path']}): queued as {r['pending_path']}"
    if r["indexed_since"]:
        return f"  file {r['id']} ({r['library_path']}): waiting for Kavita since {r['indexed_since']}"
    return f"  file {r['id']} ({r['library_path']}): waiting for Kavita cover refresh"


def _needs_human(conn: db.Connection) -> list[str]:
    lines = ["Needs human:"]
    return lines + ([_human(line) for line in needs_human(conn)] or ["  none"])


class MlAuditGroup(TypedDict):
    """1 unacted ML prediction group (`audit content`, `audit junk`, or `shadow junk`)."""

    outcome: str
    nature: str
    agreed: int
    decided: int
    undecided: int
    per_kind: dict[str, list[int]]  # key_kind -> [agreed, decided]
    precision_low: float | None
    precision_high: float | None
    wilson_low: float | None


class MlModelStatus(TypedDict):
    """The active ML junk model's freshness, missing embeddings, and audit groups."""

    model_id: str
    auto_junk: bool
    trained_at: str | None
    error: str | None
    decisions_since: int | None
    missing_embeddings: int | None
    audit: list[MlAuditGroup]


ML_AUDIT_LINES = (("audit", "content"), ("audit", "junk"), ("shadow", "junk"))  # the unacted predictions status judges
WILSON_Z = 1.96  # the 95% two-sided normal quantile of the audit's lower bound


def ml_audit(conn: db.Connection, model_id: str) -> list[MlAuditGroup]:
    """Return 1 entry per unacted prediction group: how many decided units the reviewer's verdict agreed with.

    A prediction is decided by the active non-`ml` decision on its own key made after it (SPEC "Junk decisions",
    Candidates); one with none is undecided, so the precision is a range: agreed over decided and undecided, to agreed
    over decided. A shadow group is included only when there are shadow predictions.
    """
    rows = conn.execute(
        """SELECT p.outcome, p.nature, p.key_kind, dec.nature
        FROM ml_prediction p
        LEFT JOIN LATERAL (
            SELECT d.nature
            FROM decision d
            JOIN decision_key dk ON dk.decision_id = d.id AND dk.series_key = d.series_key AND dk.active
            WHERE d.series_key = p.series_key
              AND d.active
              AND d.determiner <> 'ml'
              AND d.decided_at > p.predicted_at
              AND dk.key_kind = p.key_kind
              AND md5(dk.key_value) = md5(p.key_value)
              AND dk.key_value = p.key_value
            ORDER BY d.decided_at DESC, d.id DESC
            LIMIT 1
        ) dec ON TRUE
        WHERE p.model_id = %s AND p.outcome IN ('audit', 'shadow')""",
        (model_id,),
    ).fetchall()
    groups: list[MlAuditGroup] = []
    for outcome, nature in ML_AUDIT_LINES:
        group = [(kind, got) for o, v, kind, got in rows if (o, v) == (outcome, nature)]
        if outcome == "shadow" and not group:
            continue
        decided = [(kind, got == nature) for kind, got in group if got is not None]
        undecided = len(group) - len(decided)
        agreed = sum(ok for _, ok in decided)
        n_decided = len(decided)
        if n_decided:
            kinds = sorted({kind for kind, _ in decided})
            per_kind = {k: [sum(ok for kk, ok in decided if kk == k), sum(kk == k for kk, _ in decided)] for k in kinds}
            precision_low: float | None = agreed / (n_decided + undecided)
            precision_high: float | None = agreed / n_decided
            w_low: float | None = wilson_low(agreed, n_decided)
        else:
            per_kind = {}
            precision_low = None
            precision_high = None
            w_low = None
        groups.append(
            {
                "outcome": outcome,
                "nature": nature,
                "agreed": agreed,
                "decided": n_decided,
                "undecided": undecided,
                "per_kind": per_kind,
                "precision_low": precision_low,
                "precision_high": precision_high,
                "wilson_low": w_low,
            }
        )
    return groups


def ml_model_status(
    cfg: config.Config,
    conn: db.Connection,
    meta: ml_scorer.Meta,
) -> MlModelStatus | None:
    """Return the ML junk model's freshness and audit groups, or None when `junk.ml_model` is empty."""
    model_id = cfg["junk"]["ml_model"].strip()
    if not model_id:
        return None
    auto_junk = bool(cfg["junk"]["ml_auto_junk"])
    audit = ml_audit(conn, model_id)
    if meta.error is not None or meta.clip_sha256 is None:
        return {
            "model_id": model_id,
            "auto_junk": auto_junk,
            "trained_at": None,
            "error": meta.error or "missing clip_sha256",
            "decisions_since": None,
            "missing_embeddings": None,
            "audit": audit,
        }
    missing = ml_embeddings.count_missing(conn, meta.clip_sha256)
    since = None if meta.trained_at is None else ml_embeddings.decisions_since(conn, meta.trained_at)
    return {
        "model_id": model_id,
        "auto_junk": auto_junk,
        "trained_at": meta.trained_at,
        "error": None,
        "decisions_since": since,
        "missing_embeddings": missing,
        "audit": audit,
    }


def _ml_model(
    cfg: config.Config,
    conn: db.Connection,
    meta: ml_scorer.Meta,
) -> list[str]:
    """Return the ML junk model section when `junk.ml_model` is enabled: freshness, then the audit; else empty."""
    info = ml_model_status(cfg, conn, meta)
    if info is None:
        return []
    mode = "auto-junk active" if info["auto_junk"] else "auto-junk shadow"
    trained_at = info["trained_at"]
    missing = info["missing_embeddings"]
    since = info["decisions_since"]
    if info["error"] is not None or missing is None:
        head = f"  {info['model_id']} ({mode}): manifest unreadable ({info['error']})"
    elif trained_at is None or since is None:
        head = f"  {info['model_id']} (trained unknown, {mode}): {missing:,} missing embedding(s)"
    else:
        head = (
            f"  {info['model_id']} (trained {trained_at[:10]}, {mode}): "
            f"{since:,} new decision(s) since training; {missing:,} missing embedding(s)"
        )
    return ["ML junk model:", head, *_ml_audit(info["audit"])]


def _ml_audit(groups: Sequence[MlAuditGroup]) -> list[str]:
    """Format `ml_audit`'s groups as `status` lines."""
    lines: list[str] = []
    for g in groups:
        line = f"  {g['outcome']} {g['nature']}: {g['agreed']}/{g['decided']} agreed"
        low, high, w_low = g["precision_low"], g["precision_high"], g["wilson_low"]
        if g["decided"] and low is not None and high is not None and w_low is not None:
            per_kind = ", ".join(f"{k} {a}/{n}" for k, (a, n) in g["per_kind"].items())
            line += (
                f" ({per_kind}), {g['undecided']} undecided, "
                f"precision {low:.2f}-{high:.2f}, 95% lower bound {w_low:.2f}"
            )
        else:
            line += f", {g['undecided']} undecided"
        lines.append(line)
    return lines


def wilson_low(k: int, n: int) -> float:
    """Return the Wilson score interval's lower bound of k successes in n trials (n > 0) at WILSON_Z."""
    p = k / n
    z2 = WILSON_Z * WILSON_Z
    centre = p + z2 / (2 * n)
    margin = WILSON_Z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n))
    return max(0.0, (centre - margin) / (1 + z2 / n))  # 0 at k = 0, not a rounding's -0.00


def _junk_refill(conn: db.Connection) -> list[str]:
    """Return the junk refill (SPEC "Junk decisions", review): questions per chapter first decided in the window."""
    since = (datetime.fromisoformat(db.now(conn)) - timedelta(days=REFILL_DAYS)).isoformat()
    lines = [f"Junk refill (last {REFILL_DAYS} days):"]
    groups = conn.execute(
        """SELECT junk_new_series, count(*), sum(junk_candidates) FROM chapter
        WHERE junk_decided_at >= %s GROUP BY junk_new_series ORDER BY junk_new_series DESC""",
        (since,),
    ).fetchall()
    for new, chapters, waited in groups:
        which = "series with no decision of their own" if new else "series with decisions"
        lines.append(f"  {which}: {chapters} chapter(s), {waited} candidate(s), {waited / chapters:.2f} per chapter")
    open_now = len(question_store.open_rows(conn))
    days = conn.execute(
        """SELECT substr(decided_at, 1, 10), count(*) FROM decision WHERE determiner = 'claude' AND decided_at >= %s
        GROUP BY 1 ORDER BY 1""",
        (since,),
    ).fetchall()
    held = db.one_row(conn, "SELECT count(*) FROM chapter WHERE stage = 'junk' AND status = 'needs_human'", ())[0]
    if not (groups or open_now or days or held):
        return [*lines, "  none"]
    per_day = ", ".join(f"{day} {n}" for day, n in days) or "none"
    return [
        *lines,
        f"  open questions: {open_now}",
        f"  decisions Claude made per day: {per_day}",
        f"  junk chapters that need a human: {held}",
    ]


def junk_dossier_lines(
    conn: db.Connection,
    header: str = "Junk dossiers:",
    *,
    thousands: bool = False,
) -> list[str]:
    """Return per-phase dossier counts, `(nature, determiner)`, worklist, `reach`, and open `infill_audit` counts."""
    summary = dossier_store.phase_summary(conn)
    all_worklist = resolver_store.worklist(conn, include_attempted=True)
    worklist_total = len(all_worklist)
    worklist_open = sum(1 for it in all_worklist if not it.attempted_current)
    reach_open = len(reach.list_open(conn))
    audits_open = len(dossier_store.open_infill_audits(conn))
    lines = [header]
    if summary.dossiers == 0 and worklist_total == 0 and reach_open == 0 and audits_open == 0:
        return [*lines, "  none"]

    def fmt(n: int) -> str:
        return f"{n:,}" if thousands else str(n)

    natures = ", ".join(f"{n}/{det}={fmt(c)}" for n, det, c in summary.by_nature_determiner) or "none"
    resolutions = ", ".join(f"{res}={fmt(c)}" for res, c in summary.by_resolution) or "none"
    lines.extend(
        [
            (
                f"  dossiers: {fmt(summary.dossiers)}, units: {fmt(summary.units)},"
                f" proposals: {fmt(summary.proposals)}, rounds: {fmt(summary.rounds)}"
            ),
            f"  natures by determiner: {natures}",
            f"  resolutions: {resolutions}",
        ]
    )
    if summary.kept_notes:
        lines.append("  kept notes: " + ", ".join(f"{note}={fmt(c)}" for note, c in summary.kept_notes))
    if summary.unpainted_stamps[0]:
        stamps, files = summary.unpainted_stamps
        lines.append(f"  stamps found but not painted: {fmt(stamps)} in {fmt(files)} files")
    lines.append(
        f"  worklist: {fmt(worklist_open)} unattempted ({fmt(worklist_total)} total),"
        f" reach: {fmt(reach_open)}, open infill audits: {fmt(audits_open)}"
    )
    return lines


def _human(line: tuple[str, str]) -> str:
    text, fix = line
    return f"  {text} -> {fix}" if fix else f"  {text}"


def _titles(conn: db.Connection) -> list[str]:
    lines = [f"Series titles changed at the sources (last {TITLES_SHOWN_DAYS} days):"]
    since = (datetime.fromisoformat(db.now(conn)) - timedelta(days=TITLES_SHOWN_DAYS)).isoformat()
    rows = conn.execute(
        "SELECT text, queued_at FROM notification WHERE kind = 'title' AND queued_at >= %s ORDER BY id DESC", (since,)
    ).fetchall()
    return lines + ([f"  {r['text']} (seen {r['queued_at']})" for r in rows] or ["  none"])


def _discord(conn: db.Connection) -> list[str]:
    """List the reports not sent to Discord: those queued (Discord off or not reached yet), those Discord refused."""
    lines = ["Discord reports not sent:"]
    queued = db.one_row(
        conn, sql.SQL("SELECT count(*) AS n, min(queued_at) AS oldest FROM notification WHERE {}").format(notify.UNSENT)
    )
    if queued["n"]:
        lines.append(f"  {queued['n']} queued, the oldest since {queued['oldest']} (sent by export and watch)")
    refused = conn.execute("SELECT text, failed FROM notification WHERE failed IS NOT NULL ORDER BY id").fetchall()
    lines += [f"  refused: {r['text']}: {r['failed']}" for r in refused]
    return lines if queued["n"] or refused else [*lines, "  none"]


def _redownloads(conn: db.Connection) -> list[str]:
    lines = ["Re-downloads:"]
    rows = conn.execute(
        """SELECT c.id, c.identity, c.redownload, s.name FROM chapter c JOIN series s ON s.id = c.series_id
        WHERE c.status != 'done' AND c.redownload IS NOT NULL ORDER BY c.id"""
    ).fetchall()
    return lines + ([_redownload(r) for r in rows] or ["  none"])


def _notes(conn: db.Connection) -> list[str]:
    """Return the chapter notes: every open chapter's, and a done chapter's updated in the window; count the rest.

    A done chapter's blank-page and width notes are routine (ROUTINE_NOTES): left out, and the done chapters with no
    other note are counted apart, of every age.
    """
    lines = ["Chapter notes:"]
    since = (datetime.fromisoformat(db.now(conn)) - timedelta(days=NOTES_SHOWN_DAYS)).isoformat()
    rows = conn.execute(
        """SELECT c.id, c.identity, c.notes, c.status, c.updated_at >= %s AS recent, s.name FROM chapter c
        JOIN series s ON s.id = c.series_id WHERE c.notes IS NOT NULL ORDER BY c.id""",
        (since,),
    ).fetchall()
    older = routine = 0
    for r in rows:
        notes = workflow.read_notes(r["notes"])
        if r["status"] == "done":
            notes = [n for n in notes if not n.startswith(ROUTINE_NOTES)]
            if not notes:
                routine += 1
                continue
            if not r["recent"]:
                older += 1
                continue
        lines.append(f"  chapter {r['id']} ({r['name']} / {r['identity']}): {'; '.join(notes)}")
    if older:
        lines.append(f"  {older} done chapter(s) with notes, updated over {NOTES_SHOWN_DAYS} days ago: not listed")
    if routine:
        lines.append(f"  {routine} done chapter(s) with only blank-page or width notes: not listed")
    if len(lines) == 1:
        lines.append("  none")
    return lines


def _series_notes(conn: db.Connection) -> list[str]:
    """Return the series notes: a series stored as pages that its genres claim is a long strip, and open calibration.

    The genres are the series' own, from its stored records by the tag rules (what Kavita receives); only the claims
    of strip are compared (SPEC "CLI", status): a Manga origin says nothing of a vertical Japanese comic.
    """
    lines = ["Series notes:"]
    rules = tags.load()
    rows = conn.execute(
        """SELECT s.id, s.name FROM series s JOIN series_conversion c ON c.series_id = s.id
        WHERE c.layout = 'pages' ORDER BY s.id"""
    ).fetchall()
    fetched: dict[int, list[db.Row]] = {}
    for f in conn.execute(
        """SELECT f.series_id, f.source, f.kind, f.payload FROM fetched f
        JOIN series_conversion c ON c.series_id = f.series_id
        WHERE c.layout = 'pages'
            AND (f.source, f.kind) IN (SELECT * FROM unnest(%s::text[], %s::text[]))""",
        (merge.RECORD_SOURCES, merge.RECORD_KINDS),
    ):
        fetched.setdefault(f["series_id"], []).append(f)
    for r in rows:
        records = merge.records_of(fetched.get(r["id"], []))
        if not any(records.values()):
            continue
        claims = strip.layout_claims(tags.compute(records, rules)[0], "stored")
        lines += [
            f"  series {r['id']} ({r['name']}): stored as pages, but its {what} claims strip ({value})"
            for what, claim, value in claims
            if claim == "strip"
        ]
    groups = conn.execute(
        """SELECT s.id, s.name, c.grp, c.why FROM series_calibration c JOIN series s ON s.id = c.series_id
        WHERE c.origin = 'computed' AND c.fixed = 0 ORDER BY s.id, c.grp"""
    ).fetchall()
    lines += [f"  series {g['id']} ({g['name']}): {g['grp']} calibration open at q80 ({g['why']})" for g in groups]
    if len(lines) == 1:
        lines.append("  none")
    return lines


def _gap_chapters(conn: db.Connection) -> dict[int, list[naming.GapChapter]]:
    """Return {series_id: [GapChapter]} for confirmed published main chapters."""
    by_series: dict[int, list[naming.GapChapter]] = {}
    for r in conn.execute(
        """SELECT series_id, comicinfo_number, comicinfo_volume, kind, source_name, comicinfo_title, identity
        FROM published_file
        WHERE state = 'confirmed' AND comicinfo_number IS NOT NULL AND kind = 'main'"""
    ):
        _, season_str, _, _, _ = names.read_identity(r["identity"])
        try:
            num = float(r["comicinfo_number"])
        except ValueError:
            continue
        if not math.isfinite(num) or num < 0:
            continue
        season = int(season_str) if season_str and season_str.isdigit() else None
        by_series.setdefault(r["series_id"], []).append(
            {
                "number": num,
                "volume": names.to_volume(r["comicinfo_volume"]),
                "marker_title": f"{r['source_name'] or ''} {r['comicinfo_title'] or ''}".strip(),
                "season": season,
            }
        )
    return by_series


def _numbering_gaps(conn: db.Connection) -> list[str]:
    """Return the volume and numbering gaps across confirmed published main chapters of ok series."""
    lines = ["Numbering and volume gaps:"]
    series_rows = conn.execute("SELECT id, name FROM series WHERE status = 'ok' ORDER BY id").fetchall()
    if not series_rows:
        return [*lines, "  none"]
    by_series = _gap_chapters(conn)
    md_agg: dict[int, dict[str, float]] = {}
    for r in conn.execute("SELECT series_id, payload FROM fetched WHERE source = 'mangadex' AND kind = 'aggregate'"):
        if isinstance(r["payload"], dict):
            md_agg[r["series_id"]] = {
                ch: vol
                for ch, raw in naming.mangadex_volumes(r["payload"]).items()
                if (vol := names.to_volume(raw)) is not None
            }
    for s in series_rows:
        chapters = by_series.get(s["id"])
        if not chapters:
            continue
        gaps = naming.series_gaps(chapters, md_agg.get(s["id"]))
        if gaps:
            lines.append(f"  series {s['id']} ({s['name']}): {'; '.join(gaps)}")
    if len(lines) == 1:
        lines.append("  none")
    return lines


def _not_taken(conn: db.Connection) -> list[str]:
    lines = ["Downloads not taken:"]
    rows = conn.execute("SELECT path, reason, first_seen FROM unmatched_download ORDER BY first_seen, path").fetchall()
    return lines + ([f"  {r['path']}: {r['reason']} (since {r['first_seen']})" for r in rows] or ["  none"])


def _unconfirmed(conn: db.Connection) -> list[str]:
    lines = ["Published files never confirmed:"]
    rows = conn.execute(
        """SELECT p.library_path FROM published_file p WHERE p.state = 'unconfirmed'
            AND NOT EXISTS (SELECT 1 FROM chapter c WHERE c.library_path = p.library_path AND c.status != 'done')
        ORDER BY p.library_path"""
    ).fetchall()
    return lines + ([f"  {r['library_path']}" for r in rows] or ["  none"])
