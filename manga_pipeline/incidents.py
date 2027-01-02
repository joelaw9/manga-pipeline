"""Incidents (SPEC "Needs human"): stalls, downloads, key refusal, unreadable files, rewrites, covers, reviews, etc.

Each is queued as a report of kind `incident` (notify), whose text names the incident's start where it has one, so the
queue's unique key sends it once while it lasts. `watch` finds the 8 watch-checked incidents every hour and sends what
is queued (while paused, `--scheduled watch` still checks long pauses via `watch_paused`); intake and export queue the
key incident (intake also queues unreadable published files found at validate), export queues and clears the Kavita
series write failure incident, and intake's metadata step removes the key incident, once sent, when Kavita answers.
"""

import logging
from collections.abc import Mapping
from datetime import datetime, timedelta
from pathlib import PurePosixPath

from manga_pipeline import config, db, notify, pause, preflight, rewrite, workflow
from manga_pipeline.clients import discord as discord_client
from manga_pipeline.clients import kavita as kavita_client
from manga_pipeline.db import sql
from manga_pipeline.junk import ml_embeddings, ml_scorer

log = logging.getLogger(__name__)

ML_RETRAIN_FIX = "retrain ML head, deploy its bundle, then settings set junk.ml_model=MODEL_ID"
METADATA_OVERDUE_FIX = "check intake.log on the LXC"
SUCCESS = ".last_success"  # meta: <owner>.last_success, written by every run that ended ok
FIRST_START = ".first_start"  # meta: <owner>.first_start, set on first start and cleared on first success
STALL_FIX = "status (Runs), then the part's log on its machine"
DOWNLOADS_FIX = "status (Downloads not taken: each file's reason)"
REVIEW_FIX = "check junk-review.log on the LXC"
RESOLVE_FIX = "check junk-resolve.log on the LXC"
PAUSE_FIX = "state resume"
KEY_REFUSED = "Kavita refuses the API key"
KAVITA_WRITE_FAILING = "Kavita series field writes are failing"
KAVITA_WRITE_FIX = "check export.log on the LXC"
STUCK_REWRITE = "rewrite stuck for file "  # its text's start; the file id follows
FAILED_COVER = "volume cover fetch failed for series "  # its text's start; the series id follows
UNREADABLE_PUBLISHED = "published file "  # its text's start; the file id follows
KEY_FIX = (
    f"set kavita.api_key ({config.ENV_PREFIX}_KAVITA_API_KEY in /etc/manga-pipeline/pipeline.env)"
    " to the Kavita user's API key"
)


def watch(cfg: config.Config, conn: db.Connection) -> None:
    """Queue all watch incidents (stalls, downloads, rewrites, covers, reviews, pause, ML retrain, overdue checks).

    Then send what is queued (`watch`). Each open incident is logged, the fixed-text Kavita key-refusal and
    series-write failure incidents (queued by intake or export) included.
    """
    limit = cfg["workflow"]["attempt_limit"]
    inc = cfg["incidents"]
    found = (
        queue_stalls(conn, inc["stall_hours"])
        + queue_downloads(conn, inc["unmatched_hours"])
        + queue_stuck_rewrites(conn, limit)
        + queue_failed_covers(conn, limit)
        + queue_review_errors(conn)
        + queue_long_pause(conn, inc["pause_max_hours"])
        + queue_ml_retrain(cfg, conn)
        + queue_overdue_checks(cfg, conn)
        + _fixed_open(conn, KEY_REFUSED)
        + _fixed_open(conn, KAVITA_WRITE_FAILING)
    )
    for text in found:
        log.warning("incident: %s", text)
    if not found:
        log.info("no open incident")
    notify.send(conn, discord_client.from_config(cfg), digest_over=cfg["notify"]["digest_over"])


def watch_paused(cfg: config.Config, conn: db.Connection) -> None:
    """Check only long-pause incidents while automation is paused (`--scheduled watch`) and send any queued reports."""
    if problem := preflight.incident_settings(cfg):
        log.error("skipping watch while paused: %s", problem)
        return
    found = queue_long_pause(conn, cfg["incidents"]["pause_max_hours"])
    for text in found:
        log.warning("incident: %s", text)
    if found:
        if problem := preflight.discord_settings(cfg):
            log.error("skipping Discord send while paused: %s", problem)
            return
        notify.send(conn, discord_client.from_config(cfg), digest_over=cfg["notify"]["digest_over"])


def queue_ml_retrain(cfg: config.Config, conn: db.Connection) -> list[str]:
    """Queue 1 incident when the active ML model has >= incidents.ml_retrain_decisions new decisions."""
    model_id = cfg["junk"]["ml_model"].strip()
    if not model_id:
        return []
    threshold = cfg["incidents"]["ml_retrain_decisions"]
    trained_at, _clip, manifest_err = ml_scorer.read_meta(cfg)  # share read outside transaction
    if manifest_err is not None:
        log.warning("ML retrain check skipped: %s", manifest_err)
        return []
    if trained_at is None:
        return []
    with db.transaction(conn):
        since = ml_embeddings.decisions_since(conn, trained_at)
        if since < threshold:
            return []
        text = f"ML model {model_id} has >= {threshold:,} new decisions since {trained_at[:10]} (retrain due)"
        notify.queue(conn, "incident", 0, text, ML_RETRAIN_FIX)
    return [text]


def _is_str(value: object) -> bool:
    return isinstance(value, str)


def queue_overdue_checks(cfg: config.Config, conn: db.Connection) -> list[str]:
    """Queue 1 incident when any in-scope ok series has next_check_at overdue past metadata_overdue_hours."""
    if not all(_is_str(name) for name in cfg["series"]["only"]):
        log.warning("overdue metadata check skipped: series.only holds a non-text entry")
        return []
    overdue = timedelta(hours=cfg["incidents"]["metadata_overdue_hours"])
    cutoff = (datetime.fromisoformat(db.now(conn)) - overdue).isoformat(timespec="seconds")
    row = conn.execute(
        sql.SQL("""SELECT s.id, s.name, k.next_check_at FROM series s
        JOIN series_check k ON k.series_id = s.id
        WHERE s.status = 'ok' AND (s.kavita_series_id IS NOT NULL OR s.origin = 'new')
            AND k.next_check_at IS NOT NULL AND k.next_check_at < %(cutoff)s AND {scope}
        ORDER BY k.next_check_at, s.id LIMIT 1""").format(scope=workflow.SCOPE),
        {**workflow.scope_params(cfg), "cutoff": cutoff},
    ).fetchone()
    if row is None:
        return []
    text = f"metadata checks overdue (oldest: series {row['id']} ({row['name']}) since {row['next_check_at']})"
    with db.transaction(conn):
        notify.queue(conn, "incident", 0, text, METADATA_OVERDUE_FIX)
    return [text]


def queue_stalls(conn: db.Connection, stall_hours: int) -> list[str]:
    """Queue 1 incident per owner whose last success (or first start with no success) is over stall_hours old."""
    stall = timedelta(hours=stall_hours)
    found: list[str] = []
    with db.transaction(conn):
        now = datetime.fromisoformat(db.now(conn))
        meta = dict(conn.execute("SELECT key, value FROM meta ORDER BY key").fetchall())
        for key, value in meta.items():
            if key.endswith(SUCCESS) and now - datetime.fromisoformat(value) > stall:
                text = f"{key.removesuffix(SUCCESS)}: no successful run since {value}"
                notify.queue(conn, "incident", 0, text, STALL_FIX)
                found.append(text)
            elif key.endswith(FIRST_START):
                owner = key.removesuffix(FIRST_START)
                if f"{owner}{SUCCESS}" not in meta and now - datetime.fromisoformat(value) > stall:
                    text = f"{owner}: no successful run since first start {value}"
                    notify.queue(conn, "incident", 0, text, STALL_FIX)
                    found.append(text)
    return found


def queue_stuck_rewrites(conn: db.Connection, limit: int) -> list[str]:
    """Queue 1 incident per stuck published_file rewrite (attempts >= limit or failed Kavita re-read wait)."""
    found: list[str] = []
    with db.transaction(conn):
        rows = conn.execute(
            """SELECT id, library_path, pending_path, pending_error, pending_step FROM published_file
            WHERE (pending_path IS NOT NULL AND pending_attempts >= %s)
                OR (indexed_since IS NOT NULL AND pending_error IS NOT NULL)
            ORDER BY id""",
            (limit,),
        ).fetchall()
        for row in rows:
            error = row["pending_error"] or "attempt limit reached"
            text = f"{STUCK_REWRITE}{row['id']} ({row['library_path']}): {error}"
            fix = (
                f"rewrite retry {row['id']}"
                if rewrite.past_rename(row["pending_path"], row["pending_step"])
                else f"rewrite retry {row['id']} or rewrite drop {row['id']}"
            )
            notify.queue(conn, "incident", row["id"], text, fix)
            found.append(text)
    return found


def queue_failed_covers(conn: db.Connection, limit: int) -> list[str]:
    """Queue 1 incident per given-up volume_cover_wanted row (attempts >= limit)."""
    found: list[str] = []
    with db.transaction(conn):
        rows = conn.execute(
            """SELECT w.series_id, s.name, w.volume, w.last_error FROM volume_cover_wanted w
            JOIN series s ON s.id = w.series_id
            WHERE w.attempts >= %s ORDER BY w.series_id, w.volume""",
            (limit,),
        ).fetchall()
        for row in rows:
            error = row["last_error"] or "attempt limit reached"
            text = f"{FAILED_COVER}{row['series_id']} ({row['name']}) vol {row['volume']}: {error}"
            fix = f"series refetch-covers {row['series_id']}"
            notify.queue(conn, "incident", row["series_id"], text, fix)
            found.append(text)
    return found


def queue_review_errors(conn: db.Connection) -> list[str]:
    """Queue 1 incident per failing review/resolver part (`last_result` error), keyed by its `last_success`."""
    parts = (("junk-review", REVIEW_FIX), ("junk-resolve", RESOLVE_FIX))
    keys = [f"{part}.{field}" for part, _ in parts for field in ("last_result", "last_success")]
    found: list[str] = []
    with db.transaction(conn):
        meta = dict(conn.execute("SELECT key, value FROM meta WHERE key = ANY(%s)", (keys,)).fetchall())
        for part, fix in parts:
            result = meta.get(f"{part}.last_result", "")
            if result.startswith("error:"):
                since = meta.get(f"{part}.last_success") or "never"
                text = f"{part} failing (last success: {since})"
                notify.queue(conn, "incident", 0, text, fix)
                found.append(text)
    return found


def queue_long_pause(conn: db.Connection, pause_max_hours: int) -> list[str]:
    """Queue 1 incident when the automation pause has been set for longer than pause_max_hours."""
    pause_max = timedelta(hours=pause_max_hours)
    found: list[str] = []
    with db.transaction(conn):
        value = pause.paused(conn)
        if value is not None:
            since, _, _ = value.partition(" ")
            now = datetime.fromisoformat(db.now(conn))
            if now - datetime.fromisoformat(since) > pause_max:
                text = f"automation paused since {value}"
                notify.queue(conn, "incident", 0, text, PAUSE_FIX)
                found.append(text)
    return found


def queue_downloads(conn: db.Connection, unmatched_hours: int) -> list[str]:
    """Queue 1 incident per folder whose oldest download not taken is over unmatched_hours old; return their texts.

    The reason stays out of the text: some carry a count that changes, and the text keeps the incident once.
    """
    unmatched = timedelta(hours=unmatched_hours)
    oldest: dict[str, str] = {}
    found: list[str] = []
    with db.transaction(conn):
        now = datetime.fromisoformat(db.now(conn))
        for path, first_seen in conn.execute("SELECT path, first_seen FROM unmatched_download").fetchall():
            folder = str(PurePosixPath(path).parent)
            oldest[folder] = min(first_seen, oldest.get(folder, first_seen))  # stored times compare as text
        for folder, first_seen in sorted(oldest.items()):
            if now - datetime.fromisoformat(first_seen) > unmatched:
                text = f"downloads not taken in {folder} since {first_seen}"
                notify.queue(conn, "incident", 0, text, DOWNLOADS_FIX)
                found.append(text)
    return found


def _fixed_open(conn: db.Connection, text: str) -> list[str]:
    """Return [text] while a fixed-text item_id=0 incident row is open, else []."""
    row = conn.execute(
        """SELECT 1 FROM notification WHERE kind = 'incident' AND item_id = 0
        AND md5(text) = md5(%(t)s) AND text = %(t)s LIMIT 1""",
        {"t": text},
    ).fetchone()
    return [] if row is None else [text]


def queue_kavita_write_failing(conn: db.Connection) -> None:
    """Queue the Kavita series write failure incident: 1 row while open (fixed text)."""
    with db.transaction(conn):
        notify.queue(conn, "incident", 0, KAVITA_WRITE_FAILING, KAVITA_WRITE_FIX)


def clear_kavita_write_failing(conn: db.Connection) -> None:
    """End the sent Kavita series write failure incident after a read-only open check."""
    if not _fixed_open(conn, KAVITA_WRITE_FAILING):
        return
    clear_sent(conn, 0, KAVITA_WRITE_FAILING)


def queue_key_refused(conn: db.Connection) -> None:
    """Queue the key incident: 1 row while it is open (its text is fixed)."""
    with db.transaction(conn):
        notify.queue(conn, "incident", 0, KEY_REFUSED, KEY_FIX)


def check_key_refused(conn: db.Connection, kavita: kavita_client.Kavita) -> None:
    """Queue the key incident when Kavita refused the API key in this run."""
    if kavita.refused is not None:
        queue_key_refused(conn)


def queue_unreadable_published(conn: db.Connection, files: Mapping[int, str]) -> None:
    """Queue 1 deterministic incident per corrupt published file found during validate."""
    if not files:
        return
    with db.transaction(conn):
        for file_id, library_path in sorted(files.items()):
            text = f"{UNREADABLE_PUBLISHED}{file_id} ({library_path}): unreadable"
            fix = f"inspect or replace the file on the share, or file remove {file_id} --yes"
            notify.queue(conn, "incident", file_id, text, fix)


def clear_key_refused(conn: db.Connection) -> None:
    """End the key incident once sent (or refused by Discord): the next refusal is a new message."""
    clear_sent(conn, 0, KEY_REFUSED)


def clear_sent(conn: db.Connection, item_id: int, prefix: str) -> None:
    """End the sent (or refused by Discord) incidents of item_id whose text starts with prefix.

    The next time the item fails, its incident is a new message. An unsent row stays, so every incident is sent at
    least once.
    """
    with db.transaction(conn):
        conn.execute(
            """DELETE FROM notification WHERE kind = 'incident' AND item_id = %s AND starts_with(text, %s)
            AND (sent_at IS NOT NULL OR failed IS NOT NULL)""",
            (item_id, prefix),
        )
