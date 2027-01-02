"""The review tool's Status tab: status's output, charts, colours."""

import json
from contextlib import closing
from datetime import datetime, timedelta

import pytest

from manga_pipeline import config, db, status
from manga_pipeline.junk import decision_store, dossier_store, ml_scorer, redecide, resolver_store
from scripts.human_review import dashboard

from tests import base_cfg
from tests.builders import TILES, add_chapter, add_series, one, present, running, site_cfg
from tests.test_junk_ml import CLIP_SHA, _make_bundle
from tests.timing import budget

# status's report of the seeded database below.
EXPECTED = """\
Chapters by stage and status:
  validate   ready        1
  junk       claimed      1
  junk       waiting      2
  convert    needs_human  1
  publish    done         1
Runs (per part and machine; last start, end, result):
  export                   2026-12-01T10:00:00+00:00  -  -
  intake                   2026-12-01T09:00:00+00:00  2026-12-01T09:05:00+00:00  ok
  process@celestia         2026-12-01T08:00:00+00:00  2026-12-01T08:30:00+00:00  error
Claims (by owner, oldest first, with their age):
  process@celestia: chapter {claimed} (Alpha, at junk) for 5 min
Waits:
  baseline           1
  suwayomi_download  1
Series waiting on baseline:
  Alpha (series {ok}): 1 chapter(s)
New series published, waiting for Kavita to list them:
  none
Rewrites (queued, waiting for Kavita, failed):
  none
Adopted files:
  none
Needs human:
  series {held} (Beta): source ids disagree -> retry --series {held}
  chapter {stuck} (Alpha / c1, at convert): bad page 3 -> retry {stuck}, chapter drop {stuck}
Junk refill (last 7 days):
  none
Junk dossiers:
  none
Series titles changed at the sources (last 30 days):
  none
Discord reports not sent:
  none
Re-downloads:
  none
Chapter notes:
  none
Series notes:
  none
Numbering and volume gaps:
  none
Downloads not taken:
  none
Published files never confirmed:
  none"""


def _seed(conn):
    ok = add_series(conn, "Alpha")
    held = add_series(conn, "Beta", status="needs_human")
    five_ago = (datetime.fromisoformat(db.now(conn)) - timedelta(minutes=5)).isoformat()
    with db.transaction(conn):
        conn.execute("UPDATE series SET status_reason = 'source ids disagree' WHERE id = %s", (held,))
        for key, value in (
            ("intake.last_start", "2026-12-01T09:00:00+00:00"),
            ("intake.last_end", "2026-12-01T09:05:00+00:00"),
            ("intake.last_result", "ok"),
            ("process@celestia.last_start", "2026-12-01T08:00:00+00:00"),
            ("process@celestia.last_end", "2026-12-01T08:30:00+00:00"),
            ("process@celestia.last_result", "error"),
            ("export.last_start", "2026-12-01T10:00:00+00:00"),
        ):
            conn.execute("INSERT INTO meta (key, value) VALUES (%s, %s)", (key, value))
    ids = {
        "ok": ok,
        "held": held,
        "stuck": add_chapter(
            conn, ok, "c1", "convert", status="needs_human", attempts=3, last_error="bad page 3", number=1
        ),
        "claimed": add_chapter(
            conn, ok, "c4", "junk", status="claimed", claimed_by="process@celestia", updated_at=five_ago, number=4
        ),
    }
    add_chapter(conn, ok, "c2", "junk", status="waiting", waiting_on="baseline", number=2)
    add_chapter(conn, ok, "c3", "junk", status="waiting", waiting_on="suwayomi_download", number=3)
    add_chapter(conn, held, "c1", "validate", number=1)
    add_chapter(conn, ok, "c5", "publish", status="done", number=5)
    return ids


@budget(load="db")
def test_status_output_is_unchanged_by_the_split(tmp_path):
    cfg = site_cfg(tmp_path)
    with closing(db.connect(cfg)) as conn:
        ids = _seed(conn)
        lines = status.report(conn, base_cfg()["workflow"]["attempt_limit"])
    assert "\n".join(lines) == EXPECTED.format(**ids), "status prints today's report, byte for byte"


AGES_H = (2, 30, 24 * 20, 24 * 60, 24 * 200)  # hours back of each seeded row: 1 per range edge
SPAN_H = {"24h": 24, "7d": 24 * 7, "30d": 24 * 30, "90d": 24 * 90, "all": None}


def _insert_decision(conn, key_value, determiner, at, *, extra_keys=()):
    """Insert 1 junk decision in series 'S' + its key rows directly (allows `determiner='import'`)."""
    did = one(
        conn,
        """INSERT INTO decision (series_key, nature, determiner, decided_at)
        VALUES ('S', 'junk', %s, %s) RETURNING id""",
        (determiner, at),
    )
    conn.execute(
        """INSERT INTO decision_key (decision_id, series_key, key_kind, key_value)
        VALUES (%s, 'S', 'signature', %s)""",
        (did, key_value),
    )
    for k_kind, k_val, height in extra_keys:
        conn.execute(
            """INSERT INTO decision_key (decision_id, series_key, key_kind, key_value, unit_height)
            VALUES (%s, 'S', %s, %s, %s)""",
            (did, k_kind, k_val, height),
        )
    return did


def _block(series_key, i, determiner, at, nature="junk") -> decision_store.DecisionWrite:
    return decision_store.DecisionWrite(
        series_key=series_key,
        nature=nature,
        determiner=determiner,
        decided_at=at,
        keys=(decision_store.KeySpec("signature", f"{TILES[i]}|0.7"),),
    )


def _seed_history(cfg, conn):
    """1 row per age in each charted table; return the seeded facts as (chart, hours back, dims...) tuples."""
    now = datetime.fromisoformat(db.now(conn))
    at = [(now - timedelta(hours=h)).isoformat() for h in AGES_H]
    series = add_series(conn, "S")
    facts = []
    outcomes = ("published", "duplicate", "dropped", "rejected", "published")
    deciders = ("claude", "import", "human", "claude", "import")
    claude_row = None
    human_row = None
    for i, (h, t) in enumerate(zip(AGES_H, at, strict=True)):
        add_chapter(conn, series, f"c{i + 1}", "junk", discovered_at=t, junk_decided_at=t, number=i + 1)
        with db.transaction(conn):
            conn.execute(
                """INSERT INTO handled_chapter (series_id, identity, outcome, content_digest, handled_at)
                VALUES (%s, %s, %s, NULL, %s)""",
                (series, f"h{i}", outcomes[i], t),
            )
            conn.execute(
                """INSERT INTO notification (kind, item_id, text, fix, queued_at, sent_at)
                VALUES (%s, %s, %s, '', %s, %s)""",
                ("chapter", i, f"n{i}", t, t if i % 2 else None),
            )
            conn.execute(
                "INSERT INTO notification (kind, item_id, text, fix, queued_at) VALUES ('incident', %s, 'x', '', %s)",
                (i, t),
            )
            conn.execute(
                """INSERT INTO ml_prediction (series_key, key_kind, key_value, model_id, prob, nature, outcome, chapter,
                predicted_at) VALUES ('S', 'signature', %s, 'm1', 0.9, 'junk', 'audit', 1, %s)""",
                (f"k{i}", t),
            )
            # Attach an extra wording key to row 0 to prove stage_writes counts 1 per decision.
            extra = (("wording", "multi-key wording sample", 120),) if i == 0 else ()
            did = _insert_decision(conn, f"{TILES[i]}|0.7", deciders[i], t, extra_keys=extra)
            if i == 0:
                claude_row = did
            if i == 2:
                human_row = did
        facts += [
            ("downloads", h, "download"),
            ("first_decide", h),
            ("handled", h, outcomes[i]),
            ("notifications", h, "queued", "chapter"),
            ("predictions", h, "m1", "audit"),
            ("stage_writes", h, deciders[i], "junk", "signature"),
        ]
        if i % 2:
            facts.append(("notifications", h, "sent", "chapter"))
    # a conversion of a library file at 30 h: a download chapter whose download is a link under staging/adopted/
    add_chapter(conn, series, "c9", "junk", discovered_at=at[1], download_path="staging/adopted/1/c9.cbz", number=9)
    facts.append(("downloads", AGES_H[1], "conversion or rebuild"))
    # acts: ML auto-junk at 2 h, Claude's cut at 30 h, a person's no-train over Claude's row 0 (a copy keeping its
    # decider and old time) at 20 days, a person's re-decide at 60 days, an undo of the no-train at 200 days
    with db.transaction(conn):
        act = decision_store.new_act(conn, "ml auto-junk m1 chapter 1", at[0])
        decision_store.upsert(conn, _block("S", 5, "ml", at[0]), act_id=act)
        act = decision_store.new_act(conn, "junk cut 7 --rows 1:2 --apply-if-clean", at[1])
        decision_store.upsert(conn, _block("S", 6, "claude", at[1]), act_id=act)
    assert claude_row is not None
    assert human_row is not None
    no_train = redecide.no_train(conn, [claude_row], at[2])
    redecide.redecide(conn, [human_row], "content", at[3])
    redecide.undo(cfg, conn, no_train, at[4])
    facts += [
        ("acts", AGES_H[0], "ml", "ml auto-junk", "wrote"),
        ("acts", AGES_H[1], "claude", "junk cut", "wrote"),
        ("acts", AGES_H[2], "human", "junk no-train", "wrote"),
        ("acts", AGES_H[2], "human", "junk no-train", "retired"),
        ("acts", AGES_H[3], "human", "junk redecide", "wrote"),
        ("acts", AGES_H[3], "human", "junk redecide", "retired"),
        ("acts", AGES_H[4], "undo", "junk undo", "retired"),
        ("acts", AGES_H[4], "undo", "junk undo", "restored"),
    ]
    return facts


@budget(load="db")
@pytest.mark.parametrize("range_name", list(dashboard.RANGES))
def test_each_chart_counts_its_rows_once_in_the_range(tmp_path, range_name):
    cfg = site_cfg(tmp_path)
    with closing(db.connect(cfg)) as conn:
        facts = _seed_history(cfg, conn)
    got = dashboard.charts(cfg, range_name)
    span = SPAN_H[range_name]
    for name, chart in got["charts"].items():
        assert "error" not in chart, f"{name} draws"
        rows = present(chart.get("rows"))
        totals: dict[tuple[object, ...], int] = {}
        for *keys, n in rows:
            totals[tuple(keys[1:])] = totals.get(tuple(keys[1:]), 0) + int(n)
        want: dict[tuple[object, ...], int] = {}
        for fact in facts:
            if fact[0] == name and (span is None or fact[1] < span):
                want[fact[2:]] = want.get(fact[2:], 0) + 1
        assert totals == want, f"{name} over {range_name}: each row once, an act's copies at the act's time"
        assert all(row[0] in got["buckets"] for row in rows), f"{name}'s buckets are on the axis"


@budget(load="db")
def test_a_row_falls_in_its_local_bucket(tmp_path):
    cfg = site_cfg(tmp_path)
    with closing(db.connect(cfg)) as conn:
        _seed_history(cfg, conn)
        rows = conn.execute(
            "SELECT discovered_at FROM chapter WHERE kind = 'download' AND download_path IS NULL"
        ).fetchall()
    for range_name, (_, size) in dashboard.RANGES.items():
        chart = dashboard.charts(cfg, range_name)["charts"]["downloads"]
        span = SPAN_H[range_name]
        now = datetime.now().astimezone()
        want: dict[str, int] = {}
        for r in rows:
            at = datetime.fromisoformat(r["discovered_at"])
            if span is None or now - at < timedelta(hours=span):
                local = at.astimezone()
                key = {
                    "hour": local.strftime("%Y-%m-%d %H:00"),
                    "day": local.date().isoformat(),
                    "week": (local.date() - timedelta(days=local.weekday())).isoformat(),
                }[size]
                want[key] = want.get(key, 0) + 1
        got = {str(b): n for b, source, n in present(chart.get("rows")) if source == "download"}
        assert got == want, f"downloads over {range_name} bucketed by local {size}"


@budget(load="db")
def test_a_failed_chart_shows_its_error_and_the_others_draw(tmp_path, monkeypatch):
    cfg = site_cfg(tmp_path)
    monkeypatch.setitem(
        dashboard.CHARTS, "downloads", (*dashboard.CHARTS["downloads"][:3], dashboard.query("SELECT nope FROM chapter"))
    )
    got = dashboard.charts(cfg, "7d")["charts"]
    assert "error" in got["downloads"], "the failed chart carries its error"
    assert all("error" not in c for name, c in got.items() if name != "downloads"), "the others draw"


NOW = datetime.fromisoformat("2026-12-17T12:00:00+00:00")


def _ago(minutes):
    return (NOW - timedelta(minutes=minutes)).isoformat()


@budget(load="pure")
@pytest.mark.parametrize(
    ("run", "paused", "running", "backend_start", "want"),
    [
        ({"last_start": _ago(5)}, True, True, NOW - timedelta(minutes=5), ("grey", "paused")),
        (
            {"last_start": _ago(220), "last_heartbeat": _ago(1)},
            False,
            True,
            NOW - timedelta(minutes=220),
            ("green", "running"),
        ),
        (
            {"last_start": _ago(220), "last_heartbeat": _ago(16)},
            False,
            True,
            NOW - timedelta(minutes=220),
            ("red", "stalled"),
        ),
        (
            {"last_start": _ago(60), "last_heartbeat": _ago(40)},
            False,
            True,
            NOW - timedelta(minutes=1),
            ("green", "running"),
        ),
        (
            {"last_start": _ago(60), "last_heartbeat": _ago(40)},
            False,
            True,
            None,
            ("green", "running"),
        ),
        ({"last_start": _ago(16)}, False, True, NOW - timedelta(minutes=16), ("red", "stalled")),
        ({"last_start": _ago(14)}, False, True, NOW - timedelta(minutes=14), ("green", "running")),
        (
            {"last_start": _ago(40), "last_end": _ago(5), "last_success": _ago(5)},
            False,
            False,
            None,
            ("green", "ok"),
        ),
        (
            {"last_start": _ago(40), "last_end": _ago(31), "last_success": _ago(31)},
            False,
            False,
            None,
            ("red", "stale"),
        ),
        ({"last_start": _ago(7 * 24 * 60 - 1)}, False, False, None, ("red", "stale")),
        ({"last_start": _ago(7 * 24 * 60 + 1)}, False, False, None, ("grey", "idle")),
        ({}, False, False, None, ("grey", "idle")),
        ({"last_start": _ago(20), "last_heartbeat": _ago(5)}, False, False, None, ("amber", "interrupted")),
        (
            {"last_start": _ago(5), "last_end": _ago(10), "last_success": _ago(10)},
            False,
            False,
            None,
            ("amber", "interrupted"),
        ),
        (
            {"last_start": _ago(9), "last_end": _ago(8), "last_success": _ago(20)},
            False,
            False,
            None,
            ("amber", "last run failed"),
        ),
        ({"last_start": _ago(9), "last_end": _ago(8)}, False, False, None, ("amber", "last run failed")),
    ],
)
def test_worker_colour_at_each_edge(run, paused, running, backend_start, want):
    got = dashboard.worker_colour(run, paused=paused, running=running, backend_start=backend_start, now=NOW)
    assert got == want, f"{run} backend={backend_start}: heartbeat colour, first match wins"


@budget(load="db")
def test_workers_show_a_running_part_and_its_claims(tmp_path, monkeypatch):
    cfg = site_cfg(tmp_path)
    with closing(db.connect(cfg)) as conn:
        ids = _seed(conn)
        with running(cfg, "intake"):
            got = {w["owner"]: w for w in dashboard.snapshot(cfg)["workers"]}
            assert set(got) == {"intake", "export", "junk-review", "junk-resolve", "process@celestia"}
            assert got["intake"]["running"], "intake holds its run lock"
            # New lock session started after 2026-12-01 (preflight or targeted run after a prior crash).
            assert (got["intake"]["colour"], got["intake"]["label"]) == ("green", "running")
            assert got["intake"]["last_heartbeat"] is None
            assert got["intake"]["heartbeat_age_min"] is None

            now = datetime.fromisoformat(db.now(conn))
            stale_hb = (now - timedelta(minutes=20)).isoformat()
            with db.transaction(conn):
                conn.execute("DELETE FROM meta WHERE key LIKE 'intake.last_%'")
                conn.execute("INSERT INTO meta (key, value) VALUES ('intake.last_start', %s)", (stale_hb,))
                conn.execute("INSERT INTO meta (key, value) VALUES ('intake.last_heartbeat', %s)", (stale_hb,))
            monkeypatch.setattr(
                dashboard,
                "_lock_starts",
                lambda _c, holders: {owner: now - timedelta(minutes=25) for _, owner in holders},
            )
            stalled = {w["owner"]: w for w in dashboard.snapshot(cfg)["workers"]}
            assert (stalled["intake"]["colour"], stalled["intake"]["label"]) == ("red", "stalled")
            assert stalled["intake"]["heartbeat_age_min"] == 20
    assert (got["process@celestia"]["claims"], got["process@celestia"]["oldest_claim_min"]) == (1, 5)
    assert (got["junk-review"]["colour"], got["junk-review"]["label"]) == ("grey", "idle"), "never run"
    assert ids["claimed"], "the seeded claim"


@budget(load="db")
def test_now_panel_and_stages_follow_status(tmp_path):
    cfg = site_cfg(tmp_path)
    with closing(db.connect(cfg)) as conn:
        _seed(conn)
        attempt_limit = base_cfg()["workflow"]["attempt_limit"]
        lines = status.report(conn, attempt_limit)
    got = dashboard.snapshot(cfg)
    assert [f"  {s:<10} {st:<12} {n}" for s, st, n in got["now"]["chapters"]] == lines[1:6], "status's counts"
    assert len(got["now"]["needs_human"]) == 2, "status's needs_human lines"
    junk = next(s for s in got["stages"] if s["stage"] == "junk")
    assert junk["status"] == {"claimed": 1}, "open junk chapters by status"
    assert junk["waiting"] == {"baseline": 1, "suwayomi_download": 1}, "waiting by waiting_on"
    assert all(s["stage"] != "publish" for s in got["stages"]), "done chapters are not open"
    convert = next(s for s in got["stages"] if s["stage"] == "convert")
    assert convert["tried"] == 1, "chapters with attempts > 0"


@budget(load="db")
def test_status_junk_dossiers_aggregates_current_confirmed_files_only(tmp_path):
    cfg = site_cfg(tmp_path)
    with closing(db.connect(cfg)) as conn:
        sid = add_series(conn, "Alpha")
        with db.transaction(conn):
            conn.execute("UPDATE series SET folder = '/lib/Alpha' WHERE id = %s", (sid,))
            dec = decision_store.upsert(
                conn,
                decision_store.DecisionWrite(
                    series_key="Alpha",
                    nature="junk",
                    determiner="claude",
                    decided_at="2026-12-01T00:00:00+00:00",
                    keys=(decision_store.KeySpec("signature", f"{TILES[0]}|0.7"),),
                ),
            )
            assert dec.decision_id is not None
            current_id = dossier_store.save_dossier(
                conn,
                dossier_store.DossierDraft(
                    series_key="Alpha",
                    chapter_id=None,
                    content_digest="cur",
                    decided_at="2026-12-01T00:00:00+00:00",
                    rounds=2,
                    units=3,
                    proposals=2,
                    natures={"junk": 2, "content": 1},
                    resolutions={"infilled": 1, "kept": 1},
                    segment_version=1,
                    ocr_version=None,
                    document={
                        "edit": {"version": 1, "ops": []},
                        "unpainted_stamps": [
                            {"page": 1, "rows": [2, 9], "reason": "ink"},
                            {"page": 2, "rows": [0, 5], "reason": "text"},
                        ],
                    },
                    judged_units=(
                        dossier_store.JudgedUnitDraft(
                            0, "signature", f"{TILES[0]}|0.7", "junk", "claude", dec.decision_id, None, "infilled"
                        ),
                        dossier_store.JudgedUnitDraft(
                            1, "wording", "keep wording sample", "junk", "ml", None, None, "kept", "no_safe_seam"
                        ),
                        dossier_store.JudgedUnitDraft(
                            2, "wording", "story wording sample", "content", "rule", None, "rule:body", None
                        ),
                    ),
                    infill_audits=(dossier_store.InfillAuditDraft(0, dec.decision_id, "infill-audit/cur-0"),),
                ),
            )
            # Orphaned dossier must NOT be counted anywhere.
            dossier_store.save_dossier(
                conn,
                dossier_store.DossierDraft(
                    series_key="Alpha",
                    chapter_id=None,
                    content_digest="orphan",
                    decided_at="2026-12-01T00:00:00+00:00",
                    rounds=99,
                    units=99,
                    proposals=99,
                    natures={"junk": 99},
                    resolutions={"removed": 99},
                    segment_version=1,
                    ocr_version=None,
                    document={
                        "edit": {"version": 1, "ops": []},
                        "unpainted_stamps": [{"page": 1, "rows": [2, 9], "reason": "orphan"}],
                    },
                    judged_units=(
                        dossier_store.JudgedUnitDraft(
                            0, "wording", "orphan kept unit", "junk", "human", None, None, "kept", "orphan_note"
                        ),
                    ),
                ),
            )
            pf_id = one(
                conn,
                """INSERT INTO published_file (series_id, library_path, identity, origin, state, junk_dossier)
                VALUES (%s, 'library/Alpha/c1.cbz', '["",null,null,"1",""]', 'pipeline', 'confirmed', %s)
                RETURNING id""",
                (sid, current_id),
            )
            conn.execute(
                "INSERT INTO reach (published_file_id, decision_id, listed_at) VALUES (%s, %s, %s)",
                (pf_id, dec.decision_id, "2026-12-01T00:00:00+00:00"),
            )
        resolver_store.record_attempt(conn, "Alpha", "wording", "keep wording sample", "no_safe_geometry")
        lines = status.report(conn, base_cfg()["workflow"]["attempt_limit"])
    start = lines.index("Junk dossiers:")
    block = lines[start : start + 7]
    assert block == [
        "Junk dossiers:",
        "  dossiers: 1, units: 3, proposals: 2, rounds: 2",
        "  natures by determiner: content/rule=1, junk/claude=1, junk/ml=1",
        "  resolutions: infilled=1, kept=1",
        "  kept notes: no_safe_seam=1",
        "  stamps found but not painted: 2 in 1 files",
        "  worklist: 0 unattempted (1 total), reach: 1, open infill audits: 1",
    ]


@budget(load="db")
def test_ml_status_disabled_freshness_error_and_zero_decided(tmp_path, monkeypatch):
    """`dashboard.ml_status` mirrors `status.py` across off, active, shadow, unreadable, and 0-decided groups."""
    base = site_cfg(tmp_path)
    cfg_off: config.Config = {**base, "junk": {**base["junk"], "ml_model": ""}}
    assert dashboard.ml_status(cfg_off) is None

    models_dir = tmp_path / "ml-models"
    folder = _make_bundle(models_dir, model_id="clip_dash")
    manifest_path = folder / ml_scorer.MANIFEST_NAME
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["trained_at"] = "2026-12-10T00:00:00+00:00"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    cfg_on: config.Config = {
        **base,
        "paths": {**base["paths"], "ml_models": str(models_dir)},
        "junk": {**base["junk"], "ml_model": "clip_dash", "ml_auto_junk": True},
    }
    with closing(db.connect(cfg_on)) as conn, db.transaction(conn):
        decision_store.upsert(
            conn,
            decision_store.DecisionWrite(
                series_key="S",
                nature="junk",
                determiner="claude",
                decided_at="2026-12-09T00:00:00+00:00",
                keys=(decision_store.KeySpec("signature", f"{TILES[0]}|0.7"),),
                images="old-1",
            ),
        )
        decision_store.upsert(
            conn,
            decision_store.DecisionWrite(
                series_key="S",
                nature="content",
                determiner="claude",
                decided_at="2026-12-11T00:00:00+00:00",
                keys=(decision_store.KeySpec("signature", f"{TILES[1]}|0.7"),),
                images="new-1",
            ),
        )
        conn.execute(
            "INSERT INTO embedding (images, model_sha, embedding) VALUES (%s, %s, %s)",
            ("old-1", CLIP_SHA, b"\x00" * 8),
        )
        ml_scorer.record_predictions(
            conn,
            [
                ml_scorer.PredictionRow(
                    "S", "signature", f"{TILES[2]}|0.7", "clip_dash", 0.9, "junk", "audit", 1, "2026-12-11T10:00:00Z"
                )
            ],
        )

    got = dashboard.ml_status(cfg_on)
    assert got is not None
    assert got["model_id"] == "clip_dash"
    assert got["auto_junk"] is True
    assert got["trained_at"] == "2026-12-10T00:00:00+00:00"
    assert got["error"] is None
    assert got["decisions_since"] == 1
    assert got["missing_embeddings"] == 1
    # Empty audit content is kept; 0-decided audit junk has None precision bounds; empty shadow junk is omitted.
    assert got["audit"] == [
        {
            "outcome": "audit",
            "nature": "content",
            "agreed": 0,
            "decided": 0,
            "undecided": 0,
            "per_kind": {},
            "precision_low": None,
            "precision_high": None,
            "wilson_low": None,
        },
        {
            "outcome": "audit",
            "nature": "junk",
            "agreed": 0,
            "decided": 0,
            "undecided": 1,
            "per_kind": {},
            "precision_low": None,
            "precision_high": None,
            "wilson_low": None,
        },
    ]
    cli_lines = status.run(cfg_on)
    idx = cli_lines.index("ML junk model:")
    assert cli_lines[idx + 2 : idx + 4] == [
        "  audit content: 0/0 agreed, 0 undecided",
        "  audit junk: 0/0 agreed, 1 undecided",
    ]

    # Shadow mode + missing clip_sha256 without meta.error still surfaces explicit error and no missing count.
    cfg_shadow: config.Config = {**cfg_on, "junk": {**cfg_on["junk"], "ml_auto_junk": False}}
    monkeypatch.setattr(ml_scorer, "read_meta", lambda _cfg: ml_scorer.Meta(None, None, None))
    err_info = dashboard.ml_status(cfg_shadow)
    assert err_info is not None
    assert err_info["auto_junk"] is False
    assert err_info["error"] == "missing clip_sha256"
    assert err_info["missing_embeddings"] is None
    assert err_info["decisions_since"] is None

    # Unreadable manifest preserves its error text.
    monkeypatch.setattr(ml_scorer, "read_meta", lambda _cfg: ml_scorer.Meta(None, None, "bad manifest"))
    bad_info = dashboard.ml_status(cfg_shadow)
    assert bad_info is not None
    assert bad_info["error"] == "bad manifest"
    assert bad_info["missing_embeddings"] is None
