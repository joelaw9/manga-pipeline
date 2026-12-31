"""Tests for `scripts/junk_journal.py` export and idempotent 3-pass replay."""

import json
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest

from manga_pipeline import db
from manga_pipeline.junk import badges, decision_store
from scripts import junk_journal

from tests.builders import AT, adopted, config_file
from tests.timing import budget

SIG_A = "0f0f0f0f0f0f0f0f|0.7"
SIG_B = "f0f0f0f0f0f0f0f0|0.7"
SIG_C = "aaaa5555aaaa5555|0.7"


def _tpl_key(seed: int) -> str:
    return badges.search_key(
        badges.Badge(
            luma=np.full((2, 2), seed, dtype=np.uint8),
            mask=np.ones((2, 2), dtype=bool),
            width=2,
            fill=None,
            shape=False,
        )
    )


def _upsert(conn: db.Connection, write: decision_store.DecisionWrite, *, act_id: int | None = None) -> int:
    with db.transaction(conn):
        eff_act = decision_store.new_act(conn, "test", AT) if act_id is None else act_id
        res = decision_store.upsert(conn, write, act_id=eff_act, supersede=True)
        assert res.decision_id is not None
        return res.decision_id


@budget(load="db")
def test_journal_round_trip_geometry_resolves_retire_and_idempotency(tmp_path: Path) -> None:
    src_cfg = adopted(tmp_path / "src")
    dst_cfg = adopted(tmp_path / "dst")
    src_decided = tmp_path / "src_decided"
    dst_decided = tmp_path / "dst_decided"
    (src_decided / "d1").mkdir(parents=True)
    (src_decided / "d1" / "unit.png").write_bytes(b"img-bytes")

    tpl_cut = _tpl_key(10)

    with closing(db.connect(src_cfg)) as src, closing(db.connect(dst_cfg)) as dst:
        # Non-geometry decision with multiple keys (sig + wording) and labels/tags.
        d_target = _upsert(
            src,
            decision_store.DecisionWrite(
                series_key="S",
                nature="junk",
                determiner="human",
                decided_at=AT,
                keys=(
                    decision_store.KeySpec("signature", SIG_A),
                    decision_store.KeySpec("wording", "join our discord server now", 120),
                ),
                subject="credit",
                origin="scanlator",
                tags=("hard", "no-train", "reviewed"),
                command="question 1",
                images="d1",
            ),
        )
        # Geometry decision resolving d_target.
        geom = json.dumps({"kind": "cut", "pad_top": 4, "pad_bottom": 2})
        _upsert(
            src,
            decision_store.DecisionWrite(
                series_key="S",
                nature="junk",
                determiner="human",
                decided_at=AT,
                keys=(decision_store.KeySpec("template", tpl_cut),),
                found_by="search",
                resolves=d_target,
                geometry=geom,
                command="junk cut",
            ),
        )
        # Decision explicitly retired (should export as {"op": "retire"}).
        d_ret = _upsert(
            src,
            decision_store.DecisionWrite(
                series_key="S",
                nature="content",
                determiner="human",
                decided_at=AT,
                keys=(decision_store.KeySpec("signature", SIG_B),),
            ),
        )
        with db.transaction(src):
            act_id = decision_store.new_act(src, "retire b", AT)
            decision_store.retire(src, [d_ret], act_id)

        # In dst, seed SIG_B (to be retired) and a different id row for SIG_C (to test superseded reporting).
        _upsert(
            dst,
            decision_store.DecisionWrite(
                series_key="S",
                nature="content",
                determiner="human",
                decided_at=AT,
                keys=(decision_store.KeySpec("signature", SIG_B),),
            ),
        )
        _upsert(
            dst,
            decision_store.DecisionWrite(
                series_key="S",
                nature="junk",
                determiner="human",
                decided_at=AT,
                keys=(decision_store.KeySpec("signature", SIG_C),),
            ),
        )
        # Add SIG_C as content in src so replay supersedes dst's junk row.
        _upsert(
            src,
            decision_store.DecisionWrite(
                series_key="S",
                nature="content",
                determiner="human",
                decided_at=AT,
                keys=(decision_store.KeySpec("signature", SIG_C),),
            ),
        )

        # Export journal (including decided/ copy).
        export_dir = tmp_path / "exported_decided"
        journal = junk_journal.export_journal(
            src, junk_journal.ExportOptions(decided_src=src_decided, decided_dst=export_dir)
        )
        assert (export_dir / "d1" / "unit.png").read_bytes() == b"img-bytes"
        jpath = tmp_path / "journal.json"
        junk_journal.write_journal(jpath, journal)

        # Replay into dst.
        loaded = junk_journal.read_journal(jpath)
        rep = junk_journal.replay_journal(dst, loaded, decided_src=export_dir, decided_dst=dst_decided)
        assert (rep.applied, rep.updated, rep.retired, rep.skipped) == (3, 0, 1, 0)
        assert len(rep.superseded) == 1
        assert (rep.superseded[0].old_nature, rep.superseded[0].new_nature) == ("junk", "content")
        assert rep.unresolved_resolves == ()
        assert (dst_decided / "d1" / "unit.png").read_bytes() == b"img-bytes"

        # Check remapped `resolves` FK points to dst's new active SIG_A row.
        dst_a = decision_store.active_on(dst, "S", "signature", SIG_A)
        dst_cut = decision_store.active_on(dst, "S", "template", tpl_cut)
        assert dst_a is not None
        assert dst_cut is not None
        assert dst_cut.resolves == dst_a.id
        assert (dst_a.subject, dst_a.origin) == ("credit", "scanlator")
        assert dst_a.tags == ("hard", "no-train", "reviewed")
        assert len(decision_store.keys_of(dst, dst_a.id)) == 2
        assert decision_store.active_on(dst, "S", "signature", SIG_B) is None

        # Replaying the exact same journal again is a 100% no-op skip.
        rep2 = junk_journal.replay_journal(dst, loaded)
        assert (rep2.applied, rep2.updated, rep2.retired, rep2.skipped) == (0, 0, 0, 4)


@budget(load="db")
def test_journal_in_place_metadata_update_and_orphan_resolves(tmp_path: Path) -> None:
    dst_cfg = adopted(tmp_path / "dst")
    tpl_orphan = _tpl_key(20)
    with closing(db.connect(dst_cfg)) as dst:
        _upsert(
            dst,
            decision_store.DecisionWrite(
                series_key="S",
                nature="junk",
                determiner="human",
                decided_at=AT,
                keys=(decision_store.KeySpec("signature", SIG_A),),
                subject="credit",
                origin="scanlator",
                tags=("hard", "no-train"),
            ),
        )
        journal = junk_journal.export_journal(dst)
        entries = journal["entries"]
        assert isinstance(entries, list)
        for item in entries:
            if isinstance(item, dict) and item.get("op") == "decide" and item.get("geometry") is None:
                item["subject"] = "ad"
                item["tags"] = ["bad-text"]
        rep = junk_journal.replay_journal(dst, journal)
        assert rep.updated == 1
        dst_a = decision_store.active_on(dst, "S", "signature", SIG_A)
        assert dst_a is not None
        assert (dst_a.subject, dst_a.tags) == ("ad", ("bad-text",))

        orphan_journal: dict[str, junk_journal.Json] = {
            "version": junk_journal.JOURNAL_VERSION,
            "entries": [
                {
                    "op": "decide",
                    "series_key": "S",
                    "nature": "junk",
                    "determiner": "human",
                    "found_by": "search",
                    "geometry": {"kind": "paint", "fill": None, "shape": False, "infill": False},
                    "keys": [{"key_kind": "template", "key_value": tpl_orphan, "unit_height": None}],
                    "resolves_key": {"series_key": "S", "key_kind": "signature", "key_value": "deadbeef|0.7"},
                }
            ],
        }
        rep2 = junk_journal.replay_journal(dst, orphan_journal)
        assert (rep2.applied, len(rep2.unresolved_resolves)) == (1, 1)
        orphan = decision_store.active_on(dst, "S", "template", tpl_orphan)
        assert orphan is not None
        assert orphan.resolves is None


@budget(load="db")
def test_journal_validation_and_cli_export_replay(tmp_path: Path) -> None:
    src_cfg = adopted(tmp_path / "src")
    dst_cfg = adopted(tmp_path / "dst")
    with closing(db.connect(src_cfg)) as src, closing(db.connect(dst_cfg)) as dst:
        _upsert(
            src,
            decision_store.DecisionWrite(
                series_key="S",
                nature="junk",
                determiner="human",
                decided_at=AT,
                keys=(decision_store.KeySpec("signature", SIG_A),),
            ),
        )
        for bad in ({}, {"version": 99, "entries": []}, {"version": 1, "entries": [{"op": "bogus"}]}):
            with pytest.raises(ValueError, match=r"journal|version|op"):
                junk_journal.replay_journal(dst, bad)

    src_path = str(config_file(tmp_path / "src", src_cfg))
    dst_path = str(config_file(tmp_path / "dst", dst_cfg))
    jpath = tmp_path / "cli_journal.json"
    assert junk_journal.main(["export", "--config", src_path, "--out", str(jpath)]) == 0
    assert junk_journal.main(["replay", "--config", dst_path, "--journal", str(jpath)]) == 0
    with closing(db.connect(dst_cfg)) as dst:
        assert decision_store.active_on(dst, "S", "signature", SIG_A) is not None


def _seed_import_row(
    conn: db.Connection, key_value: str, *, tags: tuple[str, ...] = (), subject: str | None = None
) -> int:
    with db.transaction(conn):
        act = decision_store.new_act(conn, "seed import", AT)
        imp_id = int(
            db.one_row(
                conn,
                """INSERT INTO decision
                    (series_key, nature, determiner, subject, tags, decided_at, written_by)
                VALUES ('S', 'junk', 'import', %s, %s, %s, %s) RETURNING id""",
                (subject, list(tags), AT, act),
            )[0]
        )
        conn.execute(
            """INSERT INTO decision_key
                (decision_id, series_key, key_kind, key_value, active)
            VALUES (%s, 'S', 'signature', %s, TRUE)""",
            (imp_id, key_value),
        )
        return imp_id


@budget(load="db")
def test_journal_import_metadata_only_ml_guard_and_determiner_upgrade(tmp_path: Path) -> None:
    src_cfg = adopted(tmp_path / "src")
    dst_cfg = adopted(tmp_path / "dst")
    with closing(db.connect(src_cfg)) as src, closing(db.connect(dst_cfg)) as dst:
        # `import` row edited with subject + no-train exports and updates matching `import` row in dst in place.
        _seed_import_row(src, SIG_A, tags=("no-train", "reviewed"), subject="credit")
        exported_imp = junk_journal.export_journal(src)
        assert isinstance(exported_imp["entries"], list)
        assert len(exported_imp["entries"]) == 1
        # No matching row in dst -> skipped + reported in unmatched_imports (never passed to upsert).
        rep_unmatched = junk_journal.replay_journal(dst, exported_imp)
        assert (rep_unmatched.applied, rep_unmatched.updated, rep_unmatched.skipped) == (0, 0, 1)
        assert len(rep_unmatched.unmatched_imports) == 1
        assert decision_store.active_on(dst, "S", "signature", SIG_A) is None
        # Seed matching converted `import` row in dst -> replay applies metadata/no-train in place.
        _seed_import_row(dst, SIG_A)
        rep_matched = junk_journal.replay_journal(dst, exported_imp)
        assert (rep_matched.applied, rep_matched.updated, rep_matched.unmatched_imports) == (0, 1, ())
        dst_imp = decision_store.active_on(dst, "S", "signature", SIG_A)
        assert dst_imp is not None
        assert (dst_imp.determiner, dst_imp.subject, dst_imp.tags) == ("import", "credit", ("no-train", "reviewed"))

        # `ml` entry with blank metadata must NOT mutate an existing `human` decision in place.
        _upsert(
            dst,
            decision_store.DecisionWrite(
                series_key="S",
                nature="junk",
                determiner="human",
                decided_at=AT,
                subject="credit",
                origin="scanlator",
                tags=("no-train", "reviewed"),
                keys=(decision_store.KeySpec("signature", SIG_B),),
            ),
        )
        ml_same_nature = {
            "version": junk_journal.JOURNAL_VERSION,
            "entries": [
                {
                    "op": "decide",
                    "series_key": "S",
                    "nature": "junk",
                    "determiner": "ml",
                    "tags": [],
                    "keys": [{"key_kind": "signature", "key_value": SIG_B, "unit_height": None}],
                }
            ],
        }
        rep_ml = junk_journal.replay_journal(dst, ml_same_nature)
        assert (rep_ml.applied, rep_ml.updated, rep_ml.skipped) == (0, 0, 1)
        dst_b = decision_store.active_on(dst, "S", "signature", SIG_B)
        assert dst_b is not None
        assert (dst_b.determiner, dst_b.subject, dst_b.tags) == ("human", "credit", ("no-train", "reviewed"))

        # `human` entry with identical metadata/tags over an `ml` decision upgrades determiner to `human`.
        _upsert(
            dst,
            decision_store.DecisionWrite(
                series_key="S",
                nature="junk",
                determiner="ml",
                decided_at=AT,
                keys=(decision_store.KeySpec("signature", SIG_C),),
            ),
        )
        human_upgrade = {
            "version": junk_journal.JOURNAL_VERSION,
            "entries": [
                {
                    "op": "decide",
                    "series_key": "S",
                    "nature": "junk",
                    "determiner": "human",
                    "tags": [],
                    "keys": [{"key_kind": "signature", "key_value": SIG_C, "unit_height": None}],
                }
            ],
        }
        rep_up = junk_journal.replay_journal(dst, human_upgrade)
        assert (rep_up.applied, len(rep_up.superseded)) == (1, 1)
        dst_c = decision_store.active_on(dst, "S", "signature", SIG_C)
        assert dst_c is not None
        assert dst_c.determiner == "human"


@budget(load="db")
def test_journal_path_guard_ml_blocked_secondary_supersede_and_tag_clear(tmp_path: Path) -> None:
    dst_cfg = adopted(tmp_path / "dst")
    with closing(db.connect(dst_cfg)) as dst:
        # Path traversal in `images` is rejected.
        bad_img = {
            "version": junk_journal.JOURNAL_VERSION,
            "entries": [
                {
                    "op": "decide",
                    "series_key": "S",
                    "nature": "junk",
                    "determiner": "human",
                    "images": "../evil",
                    "keys": [{"key_kind": "signature", "key_value": SIG_A, "unit_height": None}],
                }
            ],
        }
        with pytest.raises(ValueError, match="images"):
            junk_journal.replay_journal(dst, bad_img)

        # ML entry colliding with an existing human row is skipped (not falsely applied/superseded).
        _upsert(
            dst,
            decision_store.DecisionWrite(
                series_key="S",
                nature="content",
                determiner="human",
                decided_at=AT,
                tags=("no-train", "reviewed"),
                keys=(decision_store.KeySpec("signature", SIG_B),),
            ),
        )
        ml_journal = {
            "version": junk_journal.JOURNAL_VERSION,
            "entries": [
                {
                    "op": "decide",
                    "series_key": "S",
                    "nature": "junk",
                    "determiner": "ml",
                    "keys": [{"key_kind": "signature", "key_value": SIG_B, "unit_height": None}],
                }
            ],
        }
        rep_ml = junk_journal.replay_journal(dst, ml_journal)
        assert (rep_ml.applied, rep_ml.skipped, len(rep_ml.superseded)) == (0, 1, 0)

        # Secondary-key supersession + clearing inherited no-train/reviewed on replay 1 + decided_at kept.
        orig_ts = "2026-02-03T04:05:06Z"
        multi_journal = {
            "version": junk_journal.JOURNAL_VERSION,
            "entries": [
                {
                    "op": "decide",
                    "series_key": "S",
                    "nature": "content",
                    "determiner": "human",
                    "tags": [],
                    "decided_at": orig_ts,
                    "keys": [
                        {"key_kind": "signature", "key_value": SIG_C, "unit_height": None},
                        {"key_kind": "signature", "key_value": SIG_B, "unit_height": None},
                    ],
                }
            ],
        }
        rep_multi = junk_journal.replay_journal(dst, multi_journal)
        assert (rep_multi.applied, len(rep_multi.superseded)) == (1, 1)
        assert rep_multi.superseded[0].key_value == SIG_B
        row_c = decision_store.active_on(dst, "S", "signature", SIG_C)
        assert row_c is not None
        assert row_c.tags == ()
        assert row_c.decided_at == orig_ts


@budget(load="db")
def test_journal_multi_key_human_protection_changed_since_and_atomic_images(tmp_path: Path) -> None:
    dst_cfg = adopted(tmp_path / "dst")
    src_dec = tmp_path / "src_dec"
    dst_dec = tmp_path / "dst_dec"
    (src_dec / "f1").mkdir(parents=True)
    (src_dec / "f1" / "unit.png").write_bytes(b"png-1")
    (src_dec / "f1" / "info.json").write_text('{"text": "hi"}', encoding="utf-8")

    # Pre-seed a stale .part dir to verify atomic recovery.
    stale_part = dst_dec / "f1.part"
    stale_part.mkdir(parents=True)
    (stale_part / "junk.tmp").write_bytes(b"stale")

    with closing(db.connect(dst_cfg)) as dst:
        # Secondary key (SIG_B) is owned by human after baseline_at.
        _upsert(
            dst,
            decision_store.DecisionWrite(
                series_key="S",
                nature="content",
                determiner="human",
                decided_at="2026-12-22T00:00:00Z",
                keys=(decision_store.KeySpec("signature", SIG_B),),
            ),
        )
        # Non-human journal entry shares SIG_B as secondary key -> must be protected, not superseded.
        j_protect = {
            "version": junk_journal.JOURNAL_VERSION,
            "entries": [
                {
                    "op": "decide",
                    "series_key": "S",
                    "nature": "junk",
                    "determiner": "claude",
                    "decided_at": "2026-12-21T12:00:00Z",
                    "images": "f1",
                    "keys": [
                        {"key_kind": "signature", "key_value": SIG_A, "unit_height": None},
                        {"key_kind": "signature", "key_value": SIG_B, "unit_height": None},
                    ],
                }
            ],
        }
        rep_p = junk_journal.replay_journal(
            dst,
            j_protect,
            options=junk_journal.ReplayOptions(
                decided_src=src_dec,
                decided_dst=dst_dec,
                overwrite_human=False,
                baseline_at="2026-12-20T00:00:00Z",
            ),
        )
        assert rep_p.applied == 0
        assert rep_p.skipped == 1
        assert len(rep_p.human_protected) == 1
        assert rep_p.human_protected[0].key_value == SIG_B
        assert len(rep_p.changed_since) == 1
        assert decision_store.active_on(dst, "S", "signature", SIG_A) is None
        human_b = decision_store.active_on(dst, "S", "signature", SIG_B)
        assert human_b is not None
        assert human_b.determiner == "human"

        # Replay fresh entry with image copy, then delete dst image to simulate crash-after-DB-commit rerun.
        j_ok = {
            "version": junk_journal.JOURNAL_VERSION,
            "entries": [
                {
                    "op": "decide",
                    "series_key": "S",
                    "nature": "junk",
                    "determiner": "claude",
                    "decided_at": "2026-12-21T12:00:00Z",
                    "images": "f1",
                    "keys": [{"key_kind": "signature", "key_value": SIG_C, "unit_height": None}],
                }
            ],
        }
        rep1 = junk_journal.replay_journal(
            dst,
            j_ok,
            options=junk_journal.ReplayOptions(
                decided_src=src_dec, decided_dst=dst_dec, baseline_at="2026-12-20T00:00:00Z"
            ),
        )
        assert rep1.applied == 1
        assert not stale_part.exists()
        assert (dst_dec / "f1" / "unit.png").read_bytes() == b"png-1"

        # Delete copied folder to simulate crash after DB commit before image copy; Run 2 recovers folder.
        (dst_dec / "f1" / "unit.png").unlink()
        (dst_dec / "f1" / "info.json").unlink()
        (dst_dec / "f1").rmdir()
        rep2 = junk_journal.replay_journal(
            dst,
            j_ok,
            options=junk_journal.ReplayOptions(
                decided_src=src_dec, decided_dst=dst_dec, baseline_at="2026-12-20T00:00:00Z"
            ),
        )
        assert rep2.applied == 0
        assert rep2.skipped == 1
        assert rep2.changed_since == ()
        assert (dst_dec / "f1" / "unit.png").read_bytes() == b"png-1"

        # Differing existing bytes refuse before any DB write.
        (dst_dec / "f1" / "unit.png").write_bytes(b"CORRUPT")
        with pytest.raises(RuntimeError, match="differs byte-for-byte"):
            junk_journal.replay_journal(dst, j_ok, decided_src=src_dec, decided_dst=dst_dec)

        # require_images=True without decided_src refuses when decide entries carry images.
        with pytest.raises(ValueError, match="require_images=True requires decided_src"):
            junk_journal.replay_journal(dst, j_ok, options=junk_journal.ReplayOptions(require_images=True))


@budget(load="pure")
def test_filter_delta_keeps_only_decide_entries_since_cutoff() -> None:
    full = {
        "version": junk_journal.JOURNAL_VERSION,
        "exported_at": "2026-12-23T00:00:00Z",
        "entries": [
            {"op": "decide", "decided_at": "2026-12-20T23:59:59Z", "series_key": "S"},
            {"op": "decide", "decided_at": "2026-12-21T00:00:00Z", "series_key": "S"},
            {"op": "retire", "series_key": "S", "keys": []},
        ],
    }
    delta = junk_journal.filter_delta(full, since_decided_at="2026-12-21", baseline_at="2026-12-20T00:00:00Z")
    assert delta["baseline_at"] == "2026-12-20T00:00:00Z"
    assert delta["since_decided_at"] == "2026-12-21"
    entries = delta["entries"]
    assert isinstance(entries, list)
    assert len(entries) == 1
    assert entries[0] == {"op": "decide", "decided_at": "2026-12-21T00:00:00Z", "series_key": "S"}


@budget(load="db")
def test_journal_skips_unsignable_slivers_on_export_and_replay(tmp_path: Path) -> None:
    src_cfg = adopted(tmp_path / "src")
    dst_cfg = adopted(tmp_path / "dst")
    sliver_sig = "0f0f0f0f0f0f0f0f|0.01"

    with closing(db.connect(src_cfg)) as src, closing(db.connect(dst_cfg)) as dst:
        normal_id = _upsert(
            src,
            decision_store.DecisionWrite(
                series_key="S",
                nature="junk",
                determiner="claude",
                decided_at=AT,
                keys=(decision_store.KeySpec("signature", SIG_A),),
            ),
        )
        # Insert a historical active sliver and a retired sliver directly (bypassing upsert's guard).
        with db.transaction(src):
            act = decision_store.new_act(src, "historical", AT)
            ret_act = decision_store.new_act(src, "retire-sliver", AT)
            sliver_id = int(
                db.one_row(
                    src,
                    """INSERT INTO decision
                        (series_key, nature, determiner, tags, decided_at, written_by)
                    VALUES ('S', 'junk', 'claude', '{}', %s, %s)
                    RETURNING id""",
                    (AT, act),
                )[0]
            )
            src.execute(
                """INSERT INTO decision_key (decision_id, series_key, active, key_kind, key_value, unit_height)
                VALUES (%s, 'S', TRUE, 'signature', %s, NULL)""",
                (sliver_id, sliver_sig),
            )
            ret_sliver_sig = "f0f0f0f0f0f0f0f0|0.008"
            ret_sliver_id = int(
                db.one_row(
                    src,
                    """INSERT INTO decision
                        (series_key, nature, determiner, tags, decided_at, written_by, retired_by, active)
                    VALUES ('S', 'junk', 'claude', '{}', %s, %s, %s, FALSE)
                    RETURNING id""",
                    (AT, act, ret_act),
                )[0]
            )
            src.execute(
                """INSERT INTO decision_key (decision_id, series_key, active, key_kind, key_value, unit_height)
                VALUES (%s, 'S', FALSE, 'signature', %s, NULL)""",
                (ret_sliver_id, ret_sliver_sig),
            )
        assert normal_id != sliver_id

        exported = junk_journal.export_journal(src)
        entries = exported["entries"]
        assert isinstance(entries, list)
        assert len(entries) == 1, "export_journal must skip active and retired unsignable slivers"
        first = entries[0]
        assert isinstance(first, dict)
        assert first["keys"] == [{"key_kind": "signature", "key_value": SIG_A, "unit_height": None}]

        hand_journal = {
            "version": junk_journal.JOURNAL_VERSION,
            "exported_at": AT,
            "entries": [
                {
                    "op": "decide",
                    "series_key": "S",
                    "nature": "junk",
                    "determiner": "claude",
                    "subject": None,
                    "origin": None,
                    "tags": [],
                    "command": None,
                    "found_by": None,
                    "geometry": None,
                    "keys": [{"key_kind": "signature", "key_value": sliver_sig, "unit_height": None}],
                    "resolves_key": None,
                    "images": "missing-sliver",
                    "decided_at": AT,
                },
                {
                    "op": "retire",
                    "series_key": "S",
                    "keys": [{"key_kind": "signature", "key_value": ret_sliver_sig, "unit_height": None}],
                },
                *entries,
            ],
        }
        report = junk_journal.replay_journal(
            dst,
            hand_journal,
            options=junk_journal.ReplayOptions(require_images=True, decided_src=tmp_path / "no-src"),
        )
        assert report.skipped == 2
        assert report.applied == 1
        assert report.retired == 0
        assert decision_store.active_on(dst, "S", "signature", SIG_A) is not None
        assert decision_store.active_on(dst, "S", "signature", sliver_sig) is None
