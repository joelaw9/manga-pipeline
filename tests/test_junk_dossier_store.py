"""Tests for `manga_pipeline.junk.dossier_store`."""

import json
from contextlib import closing
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from manga_pipeline import db, edit, export, workflow
from manga_pipeline.junk import dossier_store
from manga_pipeline.junk.dossier_store import DossierDraft, InfillAuditDraft, JudgedUnitDraft

from tests.builders import add_chapter, add_series, site_cfg
from tests.timing import budget

if TYPE_CHECKING:
    from manga_pipeline.replies import Json

AT = "2026-12-20T12:00:00Z"


def _seed(conn: db.Connection, *, status: str = "ready", digest: str = "d1") -> tuple[int, int]:
    sid = add_series(conn, "Alpha")
    with db.transaction(conn):
        conn.execute("UPDATE series SET rules_key = 'Alpha' WHERE id = %s", (sid,))
    cid = add_chapter(
        conn,
        sid,
        identity='["",null,null,1,""]',
        stage="junk",
        status=status,
        content_digest=digest,
        download_path=f"/dl/alpha-{digest}.cbz",
    )
    return sid, cid


def _draft(
    cid: int | None,
    *,
    digest: str = "d1",
    doc_edit: edit.Edit | None = None,
    judged: tuple[JudgedUnitDraft, ...] = (),
    audits: tuple[InfillAuditDraft, ...] = (),
) -> DossierDraft:
    raw_edit: Json = json.loads(json.dumps(edit.empty_edit() if doc_edit is None else doc_edit))
    return DossierDraft(
        series_key="Alpha",
        chapter_id=cid,
        content_digest=digest,
        decided_at=AT,
        rounds=2,
        units=4,
        proposals=1,
        natures={"junk": 1, "content": 1},
        resolutions={"removed": 1},
        segment_version=3,
        ocr_version="ppocr-v6-ko-v5-v1",
        document={"edit": raw_edit, "notes": []},
        judged_units=judged,
        infill_audits=audits,
    )


def _add_published(conn: db.Connection, sid: int, path: str, **cols: object) -> int:
    values: dict[str, object] = {
        "series_id": sid,
        "identity": '["",null,null,1,""]',
        "library_path": path,
        "size": 100,
        "state": "confirmed",
        "origin": "pipeline",
    } | cols
    names = db.sql.SQL(", ").join(db.sql.Identifier(k) for k in values)
    marks = db.sql.SQL(", ").join(
        db.sql.SQL("%s::jsonb" if k in ("previous_values", "pending_copy") else "%s") for k in values
    )
    params = tuple(
        json.dumps(v) if k in ("previous_values", "pending_copy") and v is not None else v for k, v in values.items()
    )
    query = db.sql.SQL("INSERT INTO published_file ({names}) VALUES ({marks}) RETURNING id").format(
        names=names, marks=marks
    )
    with db.transaction(conn):
        return int(db.one_row(conn, query, params)[0])


@budget(load="db")
def test_save_load_latest_and_edit_for_chapter(tmp_path: Path):
    cfg = site_cfg(tmp_path)
    with closing(db.connect(cfg)) as conn:
        _, cid = _seed(conn)
        assert dossier_store.edit_for_chapter(conn, cid) is None

        judged = (
            JudgedUnitDraft(0, "signature", "sig0", "content", "claude", decision_id=10),
            JudgedUnitDraft(1, "signature", "sig1", "junk", "claude", decision_id=11, resolution="infilled"),
            JudgedUnitDraft(
                2, "signature", "sig2", "contains junk", "human", decision_id=12, resolution="kept", note="mixed"
            ),
            JudgedUnitDraft(3, "template", "tpl3", "contains junk", "human", decision_id=13, resolution=None),
            JudgedUnitDraft(4, "signature", "sig4", "junk", "rule", rule="rule:domain-junk", resolution="removed"),
        )
        audits = (InfillAuditDraft(1, 11, "infill-audit/1-1-1"),)
        ed1: edit.Edit = {
            "version": 1,
            "ops": [
                {
                    "op": "remove_page",
                    "page": 0,
                    "cause": {"kind": "unit", "unit": 1, "decision": None, "rule": "rule:domain-junk"},
                }
            ],
        }
        with pytest.raises(RuntimeError, match="transaction"):
            dossier_store.save_dossier(conn, _draft(cid, doc_edit=ed1))

        with db.transaction(conn):
            id1 = dossier_store.save_dossier(conn, _draft(cid, doc_edit=ed1, judged=judged, audits=audits))
            id2 = dossier_store.save_dossier(conn, _draft(cid, doc_edit=edit.empty_edit()))

        latest = dossier_store.latest_for_chapter(conn, cid)
        assert latest is not None
        assert latest.id == id2
        assert dossier_store.edit_for_chapter(conn, cid) == edit.empty_edit()

        loaded_audits = dossier_store.load_infill_audits(conn, id1)
        assert loaded_audits == [dossier_store.InfillAuditRow(id1, 1, 11, "infill-audit/1-1-1", None)]


@budget(load="db")
@pytest.mark.parametrize(
    ("bad", "pattern"),
    [
        (JudgedUnitDraft(0, "bad_kind", "k", "content", "claude", decision_id=1), "key_kind"),
        (
            JudgedUnitDraft(0, "signature", "k", "content", "claude", decision_id=1, resolution="removed"),
            "resolution=None",
        ),
        (JudgedUnitDraft(0, "signature", "k", "junk", "claude", decision_id=1, resolution=None), "non-null resolution"),
        (
            JudgedUnitDraft(0, "signature", "k", "contains junk", "claude", decision_id=1, resolution="removed"),
            "contains junk",
        ),
        (
            JudgedUnitDraft(0, "signature", "k", "junk", "rule", decision_id=1, rule="r", resolution="removed"),
            "both decision_id and rule",
        ),
        (JudgedUnitDraft(0, "signature", "k", "junk", "rule", resolution="removed"), "if and only if"),
        (JudgedUnitDraft(0, "signature", "k", "junk", "claude", rule="r", resolution="removed"), "if and only if"),
        (JudgedUnitDraft(0, "signature", "k", "junk", "rule", rule="", resolution="removed"), "non-empty"),
    ],
)
def test_save_dossier_validates_judged_unit_invariants(tmp_path: Path, bad: JudgedUnitDraft, pattern: str):
    cfg = site_cfg(tmp_path)
    with closing(db.connect(cfg)) as conn:
        _, cid = _seed(conn)
        with db.transaction(conn), pytest.raises(ValueError, match=pattern):
            dossier_store.save_dossier(conn, _draft(cid, judged=(bad,)))


@budget(load="db")
def test_save_dossier_validates_counts_and_infill_audit_links(tmp_path: Path):
    cfg = site_cfg(tmp_path)
    with closing(db.connect(cfg)) as conn:
        _, cid = _seed(conn)
        bad_counts = _draft(cid)._replace(natures={"junk": -1})
        with db.transaction(conn), pytest.raises(ValueError, match="non-negative integer"):
            dossier_store.save_dossier(conn, bad_counts)

        bad_bool = _draft(cid)._replace(resolutions={"removed": True})
        with db.transaction(conn), pytest.raises(ValueError, match="non-negative integer"):
            dossier_store.save_dossier(conn, bad_bool)

        bad_audit = _draft(
            cid,
            judged=(JudgedUnitDraft(0, "signature", "k", "junk", "claude", decision_id=5, resolution="removed"),),
            audits=(InfillAuditDraft(0, 5, "infill-audit/0-0-0"),),
        )
        with db.transaction(conn), pytest.raises(ValueError, match="infilled judged_unit"):
            dossier_store.save_dossier(conn, bad_audit)


@budget(load="db")
def test_edit_for_chapter_rejects_missing_or_malformed_edit(tmp_path: Path):
    cfg = site_cfg(tmp_path)
    with closing(db.connect(cfg)) as conn:
        _, cid = _seed(conn)
        with db.transaction(conn):
            conn.execute(
                """INSERT INTO dossier
                    (series_key, chapter_id, content_digest, decided_at, rounds, units,
                     proposals, natures, resolutions, segment_version, document)
                VALUES ('Alpha', %s, 'd1', %s, 1, 0, 0, '{}', '{}', 3, '{}')""",
                (cid, AT),
            )
        with pytest.raises(edit.EditError, match="no 'edit' key"):
            dossier_store.edit_for_chapter(conn, cid)


@budget(load="db")
def test_delete_unnamed_retains_all_four_predicates_and_returns_audit_paths(tmp_path: Path):
    cfg = site_cfg(tmp_path)
    with closing(db.connect(cfg)) as conn:
        sid, open_cid = _seed(conn, status="ready", digest="open")
        done_cid = add_chapter(
            conn,
            sid,
            identity='["",null,null,2,""]',
            stage="confirm",
            status="done",
            content_digest="done",
            download_path="/dl/alpha-done.cbz",
        )
        with db.transaction(conn):
            infill_u = (JudgedUnitDraft(0, "signature", "k", "junk", "claude", decision_id=1, resolution="infilled"),)
            keep_current = dossier_store.save_dossier(
                conn, _draft(done_cid, judged=infill_u, audits=(InfillAuditDraft(0, 1, "infill-audit/current"),))
            )
            keep_previous = dossier_store.save_dossier(
                conn, _draft(None, judged=infill_u, audits=(InfillAuditDraft(0, 1, "infill-audit/prev"),))
            )
            keep_pending = dossier_store.save_dossier(
                conn, _draft(None, judged=infill_u, audits=(InfillAuditDraft(0, 1, "infill-audit/pending"),))
            )
            keep_open = dossier_store.save_dossier(
                conn, _draft(open_cid, judged=infill_u, audits=(InfillAuditDraft(0, 1, "infill-audit/open"),))
            )
            drop_done = dossier_store.save_dossier(
                conn, _draft(done_cid, judged=infill_u, audits=(InfillAuditDraft(0, 1, "infill-audit/drop-done"),))
            )
            drop_stale_prev = dossier_store.save_dossier(
                conn,
                _draft(None, judged=infill_u, audits=(InfillAuditDraft(0, 1, "infill-audit/drop-stale-prev"),)),
            )
            drop_orphan = dossier_store.save_dossier(
                conn, _draft(None, judged=infill_u, audits=(InfillAuditDraft(0, 1, "infill-audit/drop-orphan"),))
            )

        _add_published(conn, sid, "lib/1.cbz", junk_dossier=keep_current)
        _add_published(
            conn,
            sid,
            "lib/2.cbz",
            previous="retention/old.cbz",
            previous_values={"before": {"junk_dossier": keep_previous}},
        )
        _add_published(
            conn,
            sid,
            "lib/3.cbz",
            pending_path="lib/3.cbz",
            pending_staged="staging/3.cbz",
            pending_step=0,
            pending_size=120,
            pending_volume_source="none",
            pending_copy={"values": {"junk_dossier": keep_pending}},
        )
        # Stale previous_values with previous IS NULL must NOT retain the dossier.
        _add_published(
            conn,
            sid,
            "lib/4.cbz",
            previous=None,
            previous_values={"before": {"junk_dossier": drop_stale_prev}},
        )
        # JSON null inside previous_values / pending_copy must not break the bigint cast.
        _add_published(
            conn,
            sid,
            "lib/5.cbz",
            previous="retention/null.cbz",
            previous_values={"before": {"junk_dossier": None}},
            pending_path="lib/5.cbz",
            pending_staged="staging/5.cbz",
            pending_step=0,
            pending_size=120,
            pending_volume_source="none",
            pending_copy={"values": {"junk_dossier": None}},
        )

        with pytest.raises(RuntimeError, match="transaction"):
            dossier_store.delete_unnamed(conn)

        with db.transaction(conn):
            removed_audits = dossier_store.delete_unnamed(conn)

        assert sorted(removed_audits) == [
            "infill-audit/drop-done",
            "infill-audit/drop-orphan",
            "infill-audit/drop-stale-prev",
        ]
        remaining = {int(r[0]) for r in conn.execute("SELECT id FROM dossier").fetchall()}
        assert remaining == {keep_current, keep_previous, keep_pending, keep_open}
        assert remaining.isdisjoint({drop_done, drop_stale_prev, drop_orphan})


@budget(load="db")
def test_nullable_rule_infill_audit_roundtrip_and_mismatch_rejected(tmp_path: Path):
    """Rule infills (decision_id=None) round-trip through infill_audit and reject decision_id mismatches."""
    cfg = site_cfg(tmp_path)
    with closing(db.connect(cfg)) as conn:
        sid, cid = _seed(conn, status="ready", digest="rule-audit")
        rule_u = (
            JudgedUnitDraft(
                0, "signature", "k", "junk", "rule", decision_id=None, rule="ocr_stamp:asura", resolution="infilled"
            ),
        )
        with db.transaction(conn):
            did = dossier_store.save_dossier(
                conn, _draft(cid, judged=rule_u, audits=(InfillAuditDraft(0, None, "infill-audit/rule-0"),))
            )
            with pytest.raises(ValueError, match="must match an infilled judged_unit"):
                dossier_store.save_dossier(
                    conn,
                    _draft(
                        cid,
                        judged=(
                            JudgedUnitDraft(
                                0, "signature", "k", "junk", "claude", decision_id=9, resolution="infilled"
                            ),
                        ),
                        audits=(InfillAuditDraft(0, None, "infill-audit/bad-0"),),
                    ),
                )
        _add_published(conn, sid, "lib/rule.cbz", junk_dossier=did)
        loaded = dossier_store.load_infill_audits(conn, did)
        assert loaded == [dossier_store.InfillAuditRow(did, 0, None, "infill-audit/rule-0", None)]
        opened = dossier_store.open_infill_audits(conn)
        assert opened[0][1] == loaded[0]
        with db.transaction(conn):
            answered = dossier_store.answer_infill_audit(conn, did, 0, "bad", "2026-12-27T00:00:00+00:00")
        assert answered == dossier_store.InfillAuditRow(did, 0, None, "infill-audit/rule-0", "bad")


@budget(load="db")
def test_clean_dossiers_skips_write_transaction_when_none_unnamed(tmp_path: Path, monkeypatch):
    """export.clean_dossiers skips opening a write transaction when unnamed_ids is empty."""
    cfg = site_cfg(tmp_path)
    tx_calls = 0
    real_tx = db.transaction

    def track_tx(conn):
        nonlocal tx_calls
        tx_calls += 1
        return real_tx(conn)

    with closing(db.connect(cfg)) as conn:
        assert dossier_store.unnamed_ids(conn) == []
        monkeypatch.setattr(export.db, "transaction", track_tx)
        export.clean_dossiers(workflow.context(cfg, conn, "export"))
    assert tx_calls == 0


@budget(load="db")
def test_open_infill_audits_orders_and_filters_answered(tmp_path: Path):
    """open_infill_audits returns only unanswered audits on confirmed files, ordered by (pf_id, unit_no)."""
    cfg = site_cfg(tmp_path)
    with closing(db.connect(cfg)) as conn:
        sid = add_series(conn, "Alpha")
        cid = add_chapter(conn, sid, '["", null, "", "1", ""]')
        judged = (
            JudgedUnitDraft(0, "signature", "k0", "junk", "claude", decision_id=1, resolution="infilled"),
            JudgedUnitDraft(1, "signature", "k1", "junk", "claude", decision_id=2, resolution="infilled"),
            JudgedUnitDraft(2, "signature", "k2", "junk", "claude", decision_id=3, resolution="infilled"),
        )
        with db.transaction(conn):
            did1 = dossier_store.save_dossier(
                conn,
                _draft(
                    cid,
                    judged=judged,
                    audits=(
                        InfillAuditDraft(0, 1, "infill-audit/a0"),
                        InfillAuditDraft(1, 2, "infill-audit/a1"),
                        InfillAuditDraft(2, 3, "infill-audit/a2"),
                    ),
                ),
            )
            dossier_store.answer_infill_audit(conn, did1, 1, "ok", "2026-12-27T00:00:00+00:00")
            did2 = dossier_store.save_dossier(
                conn,
                _draft(
                    cid,
                    judged=judged[:1],
                    audits=(InfillAuditDraft(0, 1, "infill-audit/b0"),),
                ),
            )
        pf1 = _add_published(conn, sid, "lib/ch1.cbz", junk_dossier=did1)
        _add_published(conn, sid, "lib/ch2.cbz", junk_dossier=did2, state="unconfirmed")
        pf3 = _add_published(conn, sid, "lib/ch3.cbz", junk_dossier=did2)
        got = dossier_store.open_infill_audits(conn)
        assert got == [
            (pf1, dossier_store.InfillAuditRow(did1, 0, 1, "infill-audit/a0", None)),
            (pf1, dossier_store.InfillAuditRow(did1, 2, 3, "infill-audit/a2", None)),
            (pf3, dossier_store.InfillAuditRow(did2, 0, 1, "infill-audit/b0", None)),
        ]
