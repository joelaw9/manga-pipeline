"""Incidents (SPEC "Needs human"): a stalled part, downloads not taken and Kavita refusing the key, 1 message each.

`watch` finds the first 2 and sends what is queued; intake and export queue the key incident, intake's answered listing
removes it.
"""

from contextlib import closing
from datetime import datetime, timedelta

import pytest
import yaml

from manga_pipeline import (
    cli,
    config,
    db,
    export,
    incidents,
    intake,
    notify,
    pause,
    process,
    rewrite,
    state,
    status,
    workflow,
)
from manga_pipeline.clients import discord as discord_client
from manga_pipeline.errors import Unreachable

from tests import pg
from tests.builders import add_chapter, add_series, config_file, loaded_cfg, running, shared_values, site_cfg
from tests.fakes.discord import FakeDiscord
from tests.timing import budget
from tests.world import World

KEY_POST = f"{incidents.KEY_REFUSED} -> {incidents.KEY_FIX}"
WEBHOOK = "https://discord.invalid/api/webhooks/0/watch"


@pytest.fixture
def discord(monkeypatch):
    """Make every Discord client built from config 1 FakeDiscord (watch builds its own); return it."""
    fake = FakeDiscord()
    monkeypatch.setattr(discord_client, "from_config", lambda _cfg: fake)
    return fake


@pytest.fixture
def cfg(tmp_path):
    return site_cfg(tmp_path)


@pytest.fixture
def world(tmp_path, discord):
    w = World(tmp_path)
    w.discord = discord  # the parts' sends and watch's go to 1 Discord
    return w


def ago(conn, hours):
    """Return the stored time `hours` before the database's clock."""
    return (datetime.fromisoformat(db.now(conn)) - timedelta(hours=hours)).isoformat()


def succeeded(cfg, owner, hours_ago):
    """Record owner's last success `hours_ago` hours ago, as run_part does; return the stored time."""
    with closing(db.connect(cfg)) as conn, db.transaction(conn):
        stamp = ago(conn, hours_ago)
        db.meta_set(conn, f"{owner}.last_success", stamp)
    return stamp


def not_taken(cfg, path, hours_ago):
    """List a download not taken since `hours_ago` hours ago, as discovery does."""
    with closing(db.connect(cfg)) as conn, db.transaction(conn):
        conn.execute(
            "INSERT INTO unmatched_download (path, reason, first_seen) VALUES (%s, 'no manga maps to it', %s)",
            (path, ago(conn, hours_ago)),
        )


def watch(cfg):
    with closing(db.connect(cfg)) as conn:
        incidents.watch(cfg, conn)


def rows(cfg, query, *params):
    with closing(db.connect(cfg)) as conn:
        return [tuple(r) for r in conn.execute(query, params or None)]


def key_rows(cfg):
    return rows(
        cfg,
        "SELECT sent_at IS NOT NULL FROM notification WHERE kind = 'incident' AND text = %s",
        "Kavita refuses the API key",
    )


def result(world, part):
    return world.rows("SELECT value FROM meta WHERE key = %s", f"{part}.last_result")[0][0]


def stall(owner, stamp):
    return f"{owner}: no successful run since {stamp} -> {incidents.STALL_FIX}"


# --- stalls


@budget(load="db")
def test_a_part_with_no_success_in_24_hours_is_reported_once_while_it_lasts(cfg, discord):
    stamp = succeeded(cfg, "export", 25)
    watch(cfg)
    watch(cfg)
    assert discord.posts == [stall("export", stamp)], "SPEC 'Needs human': 1 message per incident while it lasts"


@budget(load="db")
def test_watch_reports_export_s_stall_with_no_export_run(cfg, discord):
    stamp = succeeded(cfg, "export", 30)
    watch(cfg)
    assert rows(cfg, "SELECT count(*) FROM meta WHERE key = 'export.last_start'") == [(0,)], "no export ran"
    assert discord.posts == [stall("export", stamp)], "SPEC 'Needs human': a stalled export cannot silence its stall"


@budget(load="db")
def test_a_part_that_succeeds_again_and_stalls_again_is_reported_again(cfg, discord):
    first = succeeded(cfg, "intake", 50)
    watch(cfg)
    succeeded(cfg, "intake", 1)
    watch(cfg)
    assert discord.posts == [stall("intake", first)], "nothing is sent when an incident clears"
    second = succeeded(cfg, "intake", 26)  # a later success, then 24 h more without one
    watch(cfg)
    assert discord.posts == [stall("intake", first), stall("intake", second)], "a new stall is a new message"


@budget(load="db", seconds=2)
def test_a_part_s_own_run_record_is_what_watch_reads(world):
    world.run(process)
    owner = workflow.owner("process")
    assert world.rows("SELECT key FROM meta WHERE key LIKE '%last_success'") == [(f"{owner}.last_success",)]
    with closing(db.connect(world.cfg)) as conn, db.transaction(conn):
        stamp = ago(conn, 25)
        conn.execute("UPDATE meta SET value = %s WHERE key = %s", (stamp, f"{owner}.last_success"))
    watch(world.cfg)
    assert world.discord.posts == [stall(owner, stamp)], "the stall is read from the record run_part writes"


@budget(load="db")
def test_a_part_within_24_hours_is_not_reported(cfg, discord):
    succeeded(cfg, "export", 23)
    watch(cfg)
    assert discord.posts == []
    assert rows(cfg, "SELECT count(*) FROM notification") == [(0,)]


@budget(load="db")
def test_each_process_machine_is_watched_on_its_own(cfg, discord):
    luna = succeeded(cfg, "process@luna", 30)
    succeeded(cfg, "process@celestia", 2)
    watch(cfg)
    assert discord.posts == [stall("process@luna", luna)], "SPEC 'Needs human': process is watched per machine"


@budget(load="db")
def test_junk_review_s_stall_is_reported(cfg, discord):
    stamp = succeeded(cfg, "junk-review", 48)
    watch(cfg)
    assert discord.posts == [stall("junk-review", stamp)]


@budget(load="db")
def test_junk_resolve_stall_and_error_are_reported(cfg, discord):
    stamp = succeeded(cfg, "junk-resolve", 48)
    watch(cfg)
    assert discord.posts == [stall("junk-resolve", stamp)]
    discord.posts.clear()
    with closing(db.connect(cfg)) as conn, db.transaction(conn):
        db.meta_set(conn, "junk-resolve.last_success", ago(conn, 1))
        db.meta_set(conn, "junk-resolve.last_result", "error: claude exited 1")
    watch(cfg)
    last_ok = rows(cfg, "SELECT value FROM meta WHERE key = 'junk-resolve.last_success'")[0][0]
    assert discord.posts == [f"junk-resolve failing (last success: {last_ok}) -> {incidents.RESOLVE_FIX}"]


@budget(load="db")
def test_a_part_that_never_succeeded_is_reported_once_first_start_is_over_24h_old(cfg, discord):
    with closing(db.connect(cfg)) as conn, db.transaction(conn):
        first = ago(conn, 50)
        db.meta_set(conn, "export.first_start", first)
        db.meta_set(conn, "export.last_start", ago(conn, 1))
        db.meta_set(conn, "export.last_result", "error")
    watch(cfg)
    assert discord.posts == [f"export: no successful run since first start {first} -> {incidents.STALL_FIX}"]
    watch(cfg)
    assert len(discord.posts) == 1, "deduped while the stall lasts"


# --- downloads not taken


@budget(load="db")
def test_a_folder_of_downloads_not_taken_for_24_hours_is_reported_once(cfg, discord):
    folder = "downloads/mangas/Src/Solo Leveling"
    for n, hours in ((1, 30), (2, 28), (3, 26)):
        not_taken(cfg, f"{folder}/Chapter {n}.cbz", hours)
    oldest = rows(cfg, "SELECT min(first_seen) FROM unmatched_download")[0][0]
    watch(cfg)
    not_taken(cfg, f"{folder}/Chapter 4.cbz", 25)
    watch(cfg)
    assert discord.posts == [f"downloads not taken in {folder} since {oldest} -> {incidents.DOWNLOADS_FIX}"], (
        "SPEC 'Needs human': 1 incident per folder, named by its oldest download; a file added later changes nothing"
    )


@budget(load="db")
def test_downloads_not_taken_for_less_than_24_hours_are_not_reported(cfg, discord):
    not_taken(cfg, "downloads/mangas/Src/Solo Leveling/Chapter 1.cbz", 23)
    watch(cfg)
    assert discord.posts == []


# --- Kavita refusing the key


@budget(load="db", seconds=4)
def test_a_refused_kavita_key_is_reported_once_while_it_lasts(world):
    world.kavita_series("Solo Leveling")
    manga = world.manga("Solo Leveling")
    world.download(manga, "Chapter 2")
    for part in (intake, process, export):
        world.run(part)
    assert world.rows("SELECT waiting_on FROM chapter") == [("kavita_scan",)], "export has Kavita work"
    world.kavita.refuse_key = True
    for _ in range(2):
        world.run(intake)  # no new download: intake meets Kavita in its metadata step only
        assert result(world, "intake") == "ok", "SPEC 'Metadata checks': a skipped metadata step leaves the run ok"
    assert key_rows(world.cfg) == [(False,)], "SPEC 'Needs human': 1 row while the refusal lasts"
    watch(world.cfg)
    assert world.discord.posts == [KEY_POST]
    with closing(db.connect(world.cfg)) as conn, db.transaction(conn):
        conn.execute("DELETE FROM notification")  # so a row export queued would show
    world.run(export)
    assert world.kavita.refused_calls, "export asked Kavita and was refused"
    assert result(world, "export") == "unreachable: kavita"
    assert key_rows(world.cfg) == [(True,)], "export queues the key incident and sends it in its finally block"
    assert world.discord.posts == [KEY_POST, KEY_POST], "re-sent after the earlier row was deleted"


@budget(load="db", seconds=3)
def test_a_key_refused_again_after_kavita_answered_is_reported_again(world):
    world.kavita_series("Solo Leveling")
    world.kavita.refuse_key = True
    world.run(intake)
    watch(world.cfg)
    world.kavita.refuse_key = False
    world.run(intake)
    assert key_rows(world.cfg) == [], "SPEC 'Needs human': a listing Kavita answers removes the sent incident"
    world.kavita.refuse_key = True
    world.run(intake)
    watch(world.cfg)
    assert world.discord.posts == [KEY_POST, KEY_POST], "the next refusal is a new message"


@budget(load="db", seconds=2)
def test_a_refusal_met_in_discovery_is_reported(world):
    manga = world.manga("Unlinked Manga")
    world.download(manga, "Chapter 1")
    world.kavita.refuse_key = True
    world.run(intake)
    assert result(world, "intake") == "unreachable: kavita", "discovery asked Kavita: the run ends there"
    assert key_rows(world.cfg) == [(False,)], "queued at the end of the run that met it, wherever it met it"
    watch(world.cfg)
    assert world.discord.posts == [KEY_POST]


@budget(load="db", seconds=3)
def test_an_outage_that_is_not_a_refusal_leaves_the_key_incident_open(world, monkeypatch):
    world.kavita_series("Solo Leveling")
    world.kavita.refuse_key = True
    world.run(intake)
    watch(world.cfg)
    world.kavita.refuse_key = False

    def down(_library_id):
        service = "kavita"
        raise Unreachable(service, "down")

    with monkeypatch.context() as m:
        m.setattr(world.kavita, "series_in_library", down)
        world.run(intake)
    assert key_rows(world.cfg) == [(True,)], "an outage is not an answer: the incident stays open"
    world.kavita.refuse_key = True
    world.run(intake)
    watch(world.cfg)
    assert world.discord.posts == [KEY_POST], "the same refusal: no 2nd message"


@budget(load="db", seconds=4)
def test_a_run_whose_kavita_key_was_not_refused_queues_no_incident(world):
    world.kavita_series("Solo Leveling")
    manga = world.manga("Solo Leveling")
    world.download(manga, "Chapter 2")
    for part in (intake, process, export):
        world.run(part)
    world.kavita.run_scans()
    world.run(export)
    world.run(intake)
    assert world.rows("SELECT stage, status FROM chapter") == [("confirm", "done")]
    assert world.rows("SELECT count(*) FROM notification WHERE kind = 'incident'") == [(0,)]


@budget(load="db")
def test_incidents_are_sent_alone_before_a_digest_of_the_other_reports(cfg, discord):
    with closing(db.connect(cfg)) as conn:
        with db.transaction(conn):
            for i in range(7):
                notify.queue(conn, "series", i + 1, f"series {i + 1} (S{i}): source ids disagree", "retry")
        incidents.queue_key_refused(conn)
        notify.send(conn, discord, digest_over=5)
    assert len(discord.posts) == 2, "SPEC 'Needs human': the incident alone, then the digest"
    assert discord.posts[0] == KEY_POST, "incidents are sent first"
    assert discord.posts[1].startswith("7 reports"), "the digest counts the other reports only"
    assert incidents.KEY_REFUSED not in discord.posts[1], "an incident is never in a digest"


@budget(load="db")
def test_watch_refuses_to_run_without_a_webhook(cfg, tmp_path, capsys):
    assert cli.main(["--config", str(config_file(tmp_path, cfg)), "watch"]) == 4
    assert "discord webhook" in capsys.readouterr().err, "SPEC 'Preflight': watch has nowhere to send"


@budget(load="db")
def test_watch_runs_with_the_share_and_the_fleet_version_missing(cfg, tmp_path, discord):
    stamp = succeeded(cfg, "export", 25)  # cfg's site is not adopted: no owner file, no fleet version
    path = config_file(tmp_path, {**cfg, "notify": {**cfg["notify"], "discord_webhook": WEBHOOK}})
    assert cli.main(["--config", str(path), "watch"]) == 0
    assert rows(cfg, "SELECT kind FROM notification") == [("incident",)]
    assert discord.posts == [stall("export", stamp)], "SPEC 'Needs human': watch needs only the database and a webhook"


@budget(load="db")
def test_an_unreachable_discord_stops_the_incidents_and_keeps_them_queued(cfg, discord):
    first = succeeded(cfg, "export", 30)
    second = succeeded(cfg, "intake", 26)
    with closing(db.connect(cfg)) as conn:
        with db.transaction(conn):
            notify.queue(conn, "series", 1, "a", "retry 1")
            notify.queue(conn, "series", 2, "b", "retry 2")
        discord.failure = Unreachable("discord", "HTTP 503")
        incidents.watch(cfg, conn)
        assert discord.posts == []
        assert rows(cfg, "SELECT count(*) FROM notification WHERE sent_at IS NULL AND failed IS NULL") == [(4,)], (
            "SPEC 'Needs human': an unreachable Discord loses nothing"
        )
        discord.failure = None
        notify.send(conn, discord, digest_over=5)
    assert discord.posts == [stall("export", first), stall("intake", second), "a -> retry 1", "b -> retry 2"], (
        "the incidents first, then the reports"
    )


@budget(load="db", seconds=3)
def test_a_refusal_that_ends_before_it_is_sent_is_still_sent_once(world):
    world.kavita_series("Solo Leveling")
    world.kavita.refuse_key = True
    world.run(intake)
    world.kavita.refuse_key = False
    world.run(intake)
    assert key_rows(world.cfg) == [(False,)], "SPEC 'Needs human': an unsent incident stays until it is sent"
    watch(world.cfg)
    assert world.discord.posts == [KEY_POST]
    world.run(intake)
    assert key_rows(world.cfg) == [], "sent, the next answered listing removes it"


@budget(load="db")
def test_watch_reports_stuck_rewrites_failed_covers_review_errors_and_long_pause(cfg, discord):
    limit = cfg["workflow"]["attempt_limit"]
    with closing(db.connect(cfg)) as conn:
        sid = add_series(conn, "Alpha")
        with db.transaction(conn):
            conn.execute(
                """INSERT INTO published_file (
                    library_path, series_id, identity, state, origin,
                    pending_path, pending_staged, pending_step, pending_attempts, pending_error
                ) VALUES (
                    'library/Alpha/Ch.1.cbz', %s, '["",null,null,1,""]', 'confirmed', 'pipeline',
                    'library/Alpha/Ch.1.cbz', 'staging/s.cbz', 0, %s, 'PermissionError: denied'
                )""",
                (sid, limit),
            )
            conn.execute(
                """INSERT INTO volume_cover_wanted (series_id, volume, attempts, last_error)
                VALUES (%s, 1, %s, 'HTTP 404')""",
                (sid, limit),
            )
            end1 = ago(conn, 2)
            db.meta_set(conn, "junk-review.last_end", end1)
            db.meta_set(conn, "junk-review.last_result", "error: claude exited 1")
            paused_at = f"{ago(conn, 30)} lxc"
            db.meta_set(conn, pause.KEY, paused_at)
    watch(cfg)
    assert len(discord.posts) == 4
    joined = "\n".join(discord.posts)
    assert "rewrite stuck for file 1 (library/Alpha/Ch.1.cbz): PermissionError: denied" in joined
    assert "volume cover fetch failed for series 1 (Alpha) vol 1: HTTP 404" in joined
    assert "junk-review failing (last success: never)" in joined
    assert f"automation paused since {paused_at}" in joined
    with closing(db.connect(cfg)) as conn, db.transaction(conn):
        db.meta_set(conn, "junk-review.last_end", ago(conn, 1))
    watch(cfg)
    assert len(discord.posts) == 4, "consecutive failures with unchanged last_success stay deduped"
    with closing(db.connect(cfg)) as conn, db.transaction(conn):
        ok_at = ago(conn, 1)
        db.meta_set(conn, "junk-review.last_success", ok_at)
        db.meta_set(conn, "junk-review.last_result", "error: claude exited 2")
    watch(cfg)
    assert len(discord.posts) == 5, "a new failure after a recovery (new last_success) alerts again"
    assert f"junk-review failing (last success: {ok_at})" in discord.posts[4]
    with closing(db.connect(cfg)) as conn, db.transaction(conn):
        sid = db.one_row(conn, "SELECT id FROM series LIMIT 1")[0]
        fid2 = db.one_row(
            conn,
            """INSERT INTO published_file (
                series_id, library_path, identity, origin, state,
                pending_path, pending_staged, pending_attempts, pending_step, pending_error
            ) VALUES (
                %s, 'library/Alpha/Ch.2.cbz', '["",null,null,2,""]', 'pipeline', 'confirmed',
                'library/Alpha/Ch.2.cbz', 'staging/r2.cbz', %s, 3, 'rename failed'
            ) RETURNING id""",
            (sid, limit),
        )[0]
    watch(cfg)
    assert len(discord.posts) == 6
    assert f"rewrite stuck for file {fid2} (library/Alpha/Ch.2.cbz): rename failed" in discord.posts[5]
    assert f"-> rewrite retry {fid2}" in discord.posts[5]
    assert f"rewrite drop {fid2}" not in discord.posts[5], "past rename (step >= 3): rewrite drop is omitted"


@budget(load="db")
def test_scheduled_watch_reports_long_pause_while_paused_without_stall_spam(cfg, discord, tmp_path):
    with closing(db.connect(cfg)) as conn, db.transaction(conn):
        paused_at = f"{ago(conn, 30)} lxc"
        db.meta_set(conn, pause.KEY, paused_at)
        db.meta_set(conn, "export.last_success", ago(conn, 50))
    cfg_path = str(config_file(tmp_path, cfg))
    assert cli.main(["--config", cfg_path, "--scheduled", "watch"]) == 0
    assert discord.posts == [f"automation paused since {paused_at} -> {incidents.PAUSE_FIX}"], (
        "scheduled watch checks long pause while paused and does not spam stall alerts"
    )


@budget(load="db")
def test_scheduled_watch_while_paused_exits_4_without_nothing_run_when_shared_setting_missing(cfg, tmp_path, capsys):
    with closing(db.connect(cfg)) as conn, db.transaction(conn):
        db.meta_set(conn, pause.KEY, f"{ago(conn, 30)} lxc")
    pg.store_settings(
        cfg["database"]["name"],
        {k: v for k, v in shared_values(cfg).items() if k != "notify.digest_over"},
    )
    path = tmp_path / "machine.yaml"
    path.write_text(yaml.safe_dump(config.only_machine(cfg)), encoding="utf-8")
    assert cli.main(["--config", str(path), "--scheduled", "watch"]) == 4
    out, err = capsys.readouterr()
    assert "nothing run" not in out
    assert "notify.digest_over is not stored" in err


@budget(load="db")
def test_watch_preflight_refuses_invalid_digest_over_via_set(cfg, tmp_path, capsys):
    cfg_path = str(config_file(tmp_path, {**cfg, "notify": {**cfg["notify"], "discord_webhook": WEBHOOK}}))
    assert cli.main(["--config", cfg_path, "--set", "notify.digest_over=0", "watch"]) == 4
    assert "notify.digest_over" in capsys.readouterr().err


@budget(load="db")
def test_state_retire_owner_deletes_meta_keys_and_refuses_active_or_unknown_owners(cfg):
    with closing(db.connect(cfg)) as conn:
        with pytest.raises(workflow.Refused, match="no run records"):
            state.retire_owner(conn, "process@ghost")
        with db.transaction(conn):
            for suffix in ("last_start", "last_end", "last_result", "last_success", "first_start", "last_heartbeat"):
                db.meta_set(conn, f"process@old.{suffix}", "2026-01-01T00:00:00+00:00")
            db.meta_set(conn, "process@old_other.last_success", "2026-01-01T00:00:00+00:00")
        with running(cfg, "process@old"), pytest.raises(workflow.Refused, match="run lock"):
            state.retire_owner(conn, "process@old")
        sid = add_series(conn, "Alpha")
        cid = add_chapter(conn, sid, "c1", "junk", number=1)
        with db.transaction(conn):
            conn.execute("UPDATE chapter SET status = 'claimed', claimed_by = 'process@old' WHERE id = %s", (cid,))
        with pytest.raises(workflow.Refused, match="chapter claims"):
            state.retire_owner(conn, "process@old")
        with db.transaction(conn):
            conn.execute("UPDATE chapter SET status = 'ready', claimed_by = NULL WHERE id = %s", (cid,))
        assert state.retire_owner(conn, "process@old") == 6
        remaining = [
            r[0] for r in conn.execute("SELECT key FROM meta WHERE key LIKE 'process@%' ORDER BY key").fetchall()
        ]
        assert remaining == ["process@old_other.last_success"], "no SQL LIKE _ wildcard collision"
        with db.transaction(conn):
            db.meta_set(conn, "junk-review.last_result", "ok")
            conn.execute(
                """INSERT INTO question (
                    series_key, key_kind, key_value, folder, reasons, review_open, created_at
                ) VALUES ('alpha', 'signature', 'k1', 'f1', '["r"]', 1, '2026-01-01')"""
            )
        with pytest.raises(workflow.Refused, match="open review"):
            state.retire_owner(conn, "junk-review")


@budget(load="db")
def test_queue_stuck_rewrites_alerts_on_failed_kavita_reread_wait(cfg):
    """queue_stuck_rewrites alerts on failed post-rename Kavita re-read waits (pending_path IS NULL)."""
    with closing(db.connect(cfg)) as conn:
        sid = add_series(conn, "Alpha")
        with db.transaction(conn):
            fid = db.one_row(
                conn,
                """INSERT INTO published_file (
                    library_path, series_id, identity, state, origin, indexed_since, pending_error
                ) VALUES (
                    'library/Alpha/Ch.1.cbz', %s, '["",null,null,1,""]', 'confirmed', 'pipeline',
                    '2026-01-01T00:00:00+00:00', 'not re-read by Kavita'
                ) RETURNING id""",
                (sid,),
            )[0]
        found = incidents.queue_stuck_rewrites(conn, 3)
        assert len(found) == 1
        assert f"rewrite stuck for file {fid} (library/Alpha/Ch.1.cbz): not re-read by Kavita" in found[0]
        row = db.one_row(conn, "SELECT fix FROM notification WHERE kind = 'incident' AND item_id = %s", (fid,))
        assert row["fix"] == f"rewrite retry {fid} or rewrite drop {fid}"


@budget(load="db")
def test_watch_paused_skips_discord_send_when_webhook_invalid(cfg, caplog):
    """watch_paused queues long pause but logs error and skips notify.send on invalid webhook."""
    cfg["notify"]["discord_webhook"] = "http://not-https.example/hook"
    with closing(db.connect(cfg)) as conn:
        with db.transaction(conn):
            db.meta_set(conn, pause.KEY, f"{ago(conn, 30)} lxc")
        with caplog.at_level("ERROR", logger="manga_pipeline"):
            incidents.watch_paused(cfg, conn)
        assert "skipping Discord send while paused" in caplog.text
        rows = conn.execute(
            "SELECT sent_at, failed FROM notification WHERE kind = 'incident' AND item_id = 0"
        ).fetchall()
        assert len(rows) == 1
        assert (rows[0]["sent_at"], rows[0]["failed"]) == (None, None), "notification row not claimed or failed"


@pytest.mark.parametrize(
    ("pending_path", "pending_step"), [(None, None), ("library/Alpha/Ch.1.cbz", 2), ("library/Alpha/Ch.1.cbz", 3)]
)
@budget(load="db")
def test_incidents_status_and_drop_agree_on_a_rewrite_past_its_rename(cfg, pending_path, pending_step):
    limit = cfg["workflow"]["attempt_limit"]
    past = rewrite.past_rename(pending_path, pending_step)
    assert past == (pending_step == rewrite.STEP_RENAMED), "past its rename: a queued rewrite at STEP_RENAMED or later"
    with closing(db.connect(cfg)) as conn:
        sid = add_series(conn, "Alpha")
        with db.transaction(conn):
            fid = db.one_row(
                conn,
                """INSERT INTO published_file (
                    series_id, library_path, identity, origin, state, indexed_since,
                    pending_path, pending_staged, pending_attempts, pending_step, pending_error
                ) VALUES (
                    %s, 'library/Alpha/Ch.1.cbz', '["",null,null,1,""]', 'pipeline', 'confirmed',
                    CASE WHEN %s::text IS NULL THEN '2026-01-01T00:00:00+00:00' END,
                    %s, CASE WHEN %s::text IS NOT NULL THEN 'staging/r1.cbz' END, %s, %s, 'rename failed'
                ) RETURNING id""",
                (sid, pending_path, pending_path, pending_path, limit, pending_step),
            )[0]
        incidents.queue_stuck_rewrites(conn, limit)
        fix = db.one_row(conn, "SELECT fix FROM notification WHERE kind = 'incident' AND item_id = %s", (fid,))["fix"]
    assert (f"rewrite drop {fid}" not in fix) == past, "incidents offers rewrite drop only before the rename"
    (line,) = [line for line in status.run(cfg) if f"file {fid} (" in line]
    assert (f"rewrite drop {fid}" not in line) == past, "status offers rewrite drop only before the rename"
    with closing(db.connect(cfg)) as conn:
        if past:
            with pytest.raises(workflow.Refused, match="renamed its file in"):
                rewrite.drop(conn, fid, limit)
        else:
            rewrite.drop(conn, fid, limit)


def stuck_again(cfg, fid, sid, limit):
    """Make file fid's rewrite and series sid's volume 1 cover fail again, with the texts they failed with first."""
    with closing(db.connect(cfg)) as conn, db.transaction(conn):
        conn.execute(
            "UPDATE published_file SET pending_attempts = %s, pending_error = 'rename failed' WHERE id = %s",
            (limit, fid),
        )
        conn.execute(
            "UPDATE volume_cover_wanted SET attempts = %s, last_error = 'HTTP 404' WHERE series_id = %s", (limit, sid)
        )


@budget(load="db", seconds=5)
def test_a_retried_item_that_fails_again_is_reported_again(cfg, discord, tmp_path):
    """SPEC "Needs human": `rewrite retry` and `series refetch-covers` end the item's sent incident."""
    limit = cfg["workflow"]["attempt_limit"]
    with closing(db.connect(cfg)) as conn:
        sid = add_series(conn, "Alpha")
        with db.transaction(conn):
            fid = db.one_row(
                conn,
                """INSERT INTO published_file (
                    series_id, library_path, identity, origin, state,
                    pending_path, pending_staged, pending_attempts, pending_step, pending_error
                ) VALUES (
                    %s, 'library/Alpha/Ch.1.cbz', '["",null,null,1,""]', 'pipeline', 'confirmed',
                    'library/Alpha/Ch.1.cbz', 'staging/r1.cbz', %s, 0, 'rename failed'
                ) RETURNING id""",
                (sid, limit),
            )[0]
            conn.execute(
                """INSERT INTO volume_cover_wanted (series_id, volume, attempts, last_error)
                VALUES (%s, 1, %s, 'HTTP 404')""",
                (sid, limit),
            )
    assert fid == sid, "set up: the file's id is the series' id, so only the text tells their incidents apart"
    path = str(config_file(tmp_path, cfg))
    watch(cfg)
    assert len(discord.posts) == 2, "set up: both reported"

    assert cli.main(["--config", path, "rewrite", "retry", str(fid)]) == 0
    stuck_again(cfg, fid, sid, limit)
    watch(cfg)
    assert len(discord.posts) == 3, "the rewrite stuck again is reported again; the cover's sent incident stays"
    assert f"rewrite stuck for file {fid} " in discord.posts[2]

    assert cli.main(["--config", path, "series", "refetch-covers", str(sid)]) == 0
    stuck_again(cfg, fid, sid, limit)
    watch(cfg)
    assert len(discord.posts) == 4, "the cover failed again is reported again; the rewrite's sent incident stays"
    assert f"volume cover fetch failed for series {sid} " in discord.posts[3]

    assert cli.main(["--config", path, "rewrite", "drop", str(fid)]) == 0
    assert rows(cfg, "SELECT count(*) FROM notification WHERE starts_with(text, 'rewrite stuck')") == [(0,)], (
        "`rewrite drop` ends the file's sent incident"
    )


@budget(load="db")
def test_watch_reports_series_with_metadata_check_overdue_over_48h_once(cfg, discord):
    """Overdue in-scope ok series (> 48 h) queue 1 consolidated incident keyed on the oldest."""
    library_id = cfg["kavita"]["library_id"]
    with closing(db.connect(cfg)) as conn:
        overdue = add_series(conn, "Overdue", origin="kavita", kavita_library_id=library_id)
        recent = add_series(conn, "Recent", origin="kavita", kavita_library_id=library_id)
        held = add_series(conn, "Held", origin="kavita", status="needs_human", kavita_library_id=library_id)
        other_lib = add_series(conn, "OtherLib", origin="kavita", kavita_library_id=library_id + 1)
        no_date = add_series(conn, "NoDate", origin="new")
        with db.transaction(conn):
            for idx, sid in enumerate((overdue, recent, held, other_lib), start=1):
                conn.execute("UPDATE series SET kavita_series_id = %s WHERE id = %s", (100 + idx, sid))
            due_old = ago(conn, 52)
            due_recent = ago(conn, 47)
            conn.execute(
                """INSERT INTO series_check (series_id, data_version, next_check_at)
                VALUES (%s, 1, %s), (%s, 1, %s), (%s, 1, %s), (%s, 1, %s), (%s, 0, NULL)""",
                (overdue, due_old, recent, due_recent, held, due_old, other_lib, due_old, no_date),
            )
    watch(cfg)
    watch(cfg)
    assert len(discord.posts) == 1, f"only the overdue in-scope ok series alerts, once: {discord.posts}"
    assert f"oldest: series {overdue} (Overdue) since {due_old}" in discord.posts[0]
    assert rows(cfg, "SELECT item_id FROM notification WHERE kind = 'incident'") == [(0,)], (
        "consolidated overdue incident uses item_id 0"
    )
    # Additional later series passing 48 h stay consolidated under the same oldest incident (0 extra posts).
    with closing(db.connect(cfg)) as conn:
        later1 = add_series(conn, "LaterOne", origin="kavita", kavita_library_id=library_id)
        later2 = add_series(conn, "LaterTwo", origin="new")
        with db.transaction(conn):
            conn.execute("UPDATE series SET kavita_series_id = 201 WHERE id = %s", (later1,))
            due_later1 = ago(conn, 50)
            due_later2 = ago(conn, 49)
            conn.execute(
                """INSERT INTO series_check (series_id, data_version, next_check_at)
                VALUES (%s, 1, %s), (%s, 1, %s)""",
                (later1, due_later1, later2, due_later2),
            )
    watch(cfg)
    assert len(discord.posts) == 1, f"additional overdue series must not flood Discord: {discord.posts}"
    # Once the old incident clears and a newer overdue timestamp becomes oldest, watch alerts again.
    with closing(db.connect(cfg)) as conn, db.transaction(conn):
        conn.execute("DELETE FROM series_check WHERE series_id IN (%s, %s)", (later1, later2))
        due_again = ago(conn, 49)
        conn.execute("UPDATE series_check SET next_check_at = %s WHERE series_id = %s", (due_again, overdue))
    watch(cfg)
    assert len(discord.posts) == 2, "a later overdue next_check_at after recovery alerts again"
    assert due_again in discord.posts[1]


@budget(load="db")
def test_watch_skips_overdue_check_and_still_reports_stalls_when_series_only_has_non_text(
    cfg, discord, tmp_path, caplog
):
    """Watch skips WORKFLOW_SETTINGS preflight, so non-text series.only warns and never blocks stall incidents."""
    stamp = succeeded(cfg, "export", 25)
    bad_cfg = loaded_cfg(tmp_path, {**cfg, "series": {"only": ["Alpha", 86]}})
    with caplog.at_level("WARNING", logger="manga_pipeline.incidents"):
        watch(bad_cfg)
    assert discord.posts == [stall("export", stamp)], "stall incident must still be queued and sent"
    assert "overdue metadata check skipped" in caplog.text


@budget(load="db")
def test_queue_unreadable_published_queues_sorted_deterministic_incidents_once(cfg):
    with closing(db.connect(cfg)) as conn:
        incidents.queue_unreadable_published(conn, {})
        assert rows(cfg, "SELECT count(*) FROM notification") == [(0,)]
        files = {20: "library/B/Ch.2.cbz", 10: "library/A/Ch.1.cbz"}
        incidents.queue_unreadable_published(conn, files)
        incidents.queue_unreadable_published(conn, files)
    got = rows(cfg, "SELECT item_id, text, fix FROM notification WHERE kind = 'incident' ORDER BY item_id")
    assert got == [
        (
            10,
            "published file 10 (library/A/Ch.1.cbz): unreadable",
            "inspect or replace the file on the share, or file remove 10 --yes",
        ),
        (
            20,
            "published file 20 (library/B/Ch.2.cbz): unreadable",
            "inspect or replace the file on the share, or file remove 20 --yes",
        ),
    ]


@budget(load="db")
def test_kavita_write_failing_incident_lifecycle_and_watch(cfg, discord, monkeypatch):
    """KAVITA_WRITE_FAILING queues once, shows in watch, clears only when open, and re-alerts after recovery."""
    tx_calls = 0
    real_tx = db.transaction

    def track_tx(conn):
        nonlocal tx_calls
        tx_calls += 1
        return real_tx(conn)

    with closing(db.connect(cfg)) as conn:
        monkeypatch.setattr(incidents.db, "transaction", track_tx)
        incidents.clear_kavita_write_failing(conn)
        assert tx_calls == 0, "no write transaction when no incident is open"
        monkeypatch.setattr(incidents.db, "transaction", real_tx)
        incidents.queue_kavita_write_failing(conn)
        incidents.queue_kavita_write_failing(conn)
    assert rows(cfg, "SELECT count(*) FROM notification WHERE kind = 'incident'") == [(1,)]
    watch(cfg)
    assert discord.posts == [f"{incidents.KAVITA_WRITE_FAILING} -> {incidents.KAVITA_WRITE_FIX}"]
    with closing(db.connect(cfg)) as conn:
        incidents.clear_kavita_write_failing(conn)
        incidents.queue_kavita_write_failing(conn)
    watch(cfg)
    assert len(discord.posts) == 2, "re-alerts on a second outage after clear_sent"


@budget(load="db")
def test_watch_paused_skips_when_incident_settings_invalid(cfg, discord, caplog):
    cfg["incidents"]["pause_max_hours"] = 0
    with closing(db.connect(cfg)) as conn:
        with db.transaction(conn):
            db.meta_set(conn, pause.KEY, f"{ago(conn, 30)} lxc")
        with caplog.at_level("ERROR", logger="manga_pipeline"):
            incidents.watch_paused(cfg, conn)
    assert "skipping watch while paused" in caplog.text
    assert rows(cfg, "SELECT count(*) FROM notification WHERE kind = 'incident'") == [(0,)]
    assert discord.posts == []


@budget(load="db")
def test_watch_and_export_honour_distinct_non_default_incident_thresholds(cfg, discord, monkeypatch):
    cfg["incidents"].update(
        {
            "stall_hours": 10,
            "unmatched_hours": 15,
            "pause_max_hours": 20,
            "metadata_overdue_hours": 30,
            "kavita_write_fail_threshold": 3,
        }
    )
    stall_old = succeeded(cfg, "export", 11)
    succeeded(cfg, "intake", 9)
    not_taken(cfg, "mangas/Old/ch1.cbz", 16)
    not_taken(cfg, "mangas/New/ch1.cbz", 14)
    library_id = cfg["kavita"]["library_id"]
    with closing(db.connect(cfg)) as conn:
        sid_old = add_series(conn, "OldDue", origin="kavita", kavita_library_id=library_id)
        sid_new = add_series(conn, "NewDue", origin="kavita", kavita_library_id=library_id)
        with db.transaction(conn):
            db.meta_set(conn, pause.KEY, f"{ago(conn, 21)} lxc")
            conn.execute("UPDATE series SET kavita_series_id = 101 WHERE id = %s", (sid_old,))
            conn.execute("UPDATE series SET kavita_series_id = 102 WHERE id = %s", (sid_new,))
            conn.execute(
                """INSERT INTO series_check (series_id, data_version, next_check_at)
                VALUES (%s, 1, %s), (%s, 1, %s)""",
                (sid_old, ago(conn, 31), sid_new, ago(conn, 29)),
            )
    watch(cfg)
    joined = "\n".join(discord.posts)
    assert f"export: no successful run since {stall_old}" in joined
    assert "intake: no successful run" not in joined
    assert "downloads not taken in mangas/Old since" in joined
    assert "mangas/New" not in joined
    assert "automation paused since" in joined
    assert "OldDue" in joined
    assert "NewDue" not in joined

    seen_thresholds: list[int] = []
    queued: list[str] = []

    def fake_run(_ctx, *, on_threshold=None, threshold=0):
        seen_thresholds.append(threshold)
        if on_threshold is not None and threshold == 3:
            on_threshold()
        return 3

    monkeypatch.setattr(export.kavita_write, "run", fake_run)
    monkeypatch.setattr(export, "scan_awaited", lambda _ctx: None)
    monkeypatch.setattr(export.incidents, "queue_kavita_write_failing", lambda _c: queued.append("q"))
    monkeypatch.setattr(export, "new_series", lambda _ctx: None)
    monkeypatch.setattr(export.rewrite, "restore_all", lambda _ctx, **_kw: None)
    monkeypatch.setattr(export, "_purge_retention", lambda _ctx: None)
    monkeypatch.setattr(export, "clean_dossiers", lambda _ctx: None)
    monkeypatch.setattr(export.rewrite, "compare", lambda _ctx: None)
    monkeypatch.setattr(export, "drain_reach", lambda _ctx: None)
    monkeypatch.setattr(export.joins, "queue", lambda _ctx: None)
    monkeypatch.setattr(export.rewrite, "finish_all", lambda _ctx: set())
    monkeypatch.setattr(export, "request_scan", lambda _ctx, **_kw: None)
    with closing(db.connect(cfg)) as conn:
        export.run(cfg, conn)
    assert (seen_thresholds, queued) == ([3], ["q"])
