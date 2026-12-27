"""The ML determiner: its gates and safety guards, its deferred commits, and `e2e_regression`'s options and checks."""

from contextlib import closing
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
import pytest
from PIL import Image

from manga_pipeline import chapter_checks, config, db, edit, errors, images, library_copy, workflow
from manga_pipeline.junk import (
    canvas,
    decision_store,
    determine,
    dossier_store,
    ml_features,
    ml_scorer,
    ocr,
    propose,
    propose_lookup,
    question_store,
    runner,
    segment,
)
from manga_pipeline.stages import junk as junk_stage

from tests import e2e_regression
from tests.builders import AT, add_chapter, add_series, site_cfg
from tests.timing import budget

if TYPE_CHECKING:
    from manga_pipeline.replies import Json

SIG_A = "0123456789abcdef|1.0"
SIG_B = "fedcba9876543210|1.0"
SIG_NEAR_A = "0123456789abcdee|1.0"  # Hamming distance 1 from SIG_A
SIG_C = "1111222233334444|1.0"
SIG_D = "5555666677778888|1.0"


def _unit(
    uid: int,
    kind: Literal["block", "leaf"],
    rows: tuple[int, int],
    sig: str,
    *,
    extra: tuple[int | None, int | None, Literal["top", "bottom"] | None, canvas.Zone] = (None, None, None, "last"),
) -> segment.Unit:
    parent, page_index, page_end, zone = extra
    return {
        "id": uid,
        "kind": kind,
        "rows": rows,
        "box": (0, rows[0], 1000, rows[1]),
        "pages": [{"page": page_index or 0, "y0": 0, "y1": rows[1] - rows[0]}],
        "zone": zone,
        "ground": "own",
        "signature": sig,
        "parent": parent,
        "members": [],
        "page_index": page_index,
        "page_end": page_end,
        "seams": [],
    }


DEFAULT_JUNK_SCORE = ml_scorer.Score(0.995, "junk")


def _cand(
    u: segment.Unit,
    *,
    v3_kind: str = "block",
    reasons: tuple[str, ...] = ("keyword",),
    score: ml_scorer.Score = DEFAULT_JUNK_SCORE,
    sole_block_sig: str | None = None,
) -> determine.MlScoreCandidate:
    return determine.MlScoreCandidate(
        unit=u,
        v3_kind=v3_kind,
        proposal=propose.Proposal(u["id"], reasons),
        score=score,
        chapters=1,
        semantic_own_series=False,
        sole_block_sig=sole_block_sig,
        unsafe_junk=False,
        junk_text=False,
    )


KEEP_SCORE = ml_scorer.Score(0.01, "keep")


def _decision_row(decision_id: int) -> decision_store.DecisionRow:
    return decision_store.DecisionRow(
        id=decision_id,
        series_key="S",
        nature="junk",
        determiner="human",
        subject=None,
        origin=None,
        tags=(),
        command=None,
        found_by=None,
        resolves=None,
        images=None,
        decided_at=AT,
        retired_by=None,
        superseded_by=None,
        active=True,
        geometry=None,
    )


def _near_only(signature: str, *, cut: str | None = None) -> decision_store.Decisions:
    """Return series "S" with 1 junk decision near `signature` (8 bits off a tile): it proposes, decides nothing.

    cut: the signature of a unit the series has decided junk.
    """
    tiles, aspect = images.sig_from_str(signature)
    near = images.sig_to_str((tuple(t ^ 0xFF for t in tiles), aspect))
    keys = [(501, "signature", near, None)]
    rows = [_decision_row(501)]
    if cut is not None:
        rows.append(_decision_row(502))
        keys.append((502, "signature", cut, None))
    return decision_store.Decisions.of_index(decision_store.Index(rows, keys), "S")


@budget(load="pure")
def test_names_junk_reads_text_reasons_and_weak_words_at_any_height():
    words: ocr.WordLists = {"keywords": [".com", "discord"], "weak": [".com"], "paired": [], "suppress": ["kodansha"]}
    near = propose.Proposal(1, (propose.REASON_NEAR,))
    for reason in ("keyword", "page_end_text", "domain", "qr"):
        assert determine.names_junk(propose.Proposal(1, (reason,)), (), words), f"{reason} is a text reason"
    assert ocr.text_hits("read at site.com", 1200, words) == [], "a weak word proposes nothing on a tall unit"
    assert determine.names_junk(near, ("story", "read at site.com"), words), "a weak word still names junk there"
    assert not determine.names_junk(near, ("a quiet day",), words)
    assert not determine.names_junk(near, (), words)
    assert not determine.names_junk(near, ("site.com kodansha",), words), "a suppress word cancels the hit"


@budget(load="pure")
def test_apply_ml_keep_holds_a_unit_naming_junk_even_when_audited(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    caplog.set_level("INFO", logger="manga_pipeline.junk.determine")
    plain = _cand(_unit(1, "block", (0, 200), SIG_A), score=KEEP_SCORE)
    named = _cand(_unit(2, "block", (300, 500), SIG_B), score=KEEP_SCORE)._replace(junk_text=True)
    monkeypatch.setattr(ml_scorer, "audited", lambda *_: False)
    preds, suppressed = determine.apply_ml_keep("S", [plain, named])
    assert [(p.key_value, p.outcome) for p in preds] == [(SIG_A, "acted"), (SIG_B, "held")]
    assert suppressed == {1}, "the unit naming junk stays proposed"
    assert ["junk ml:text-keep" in r.message for r in caplog.records] == [False, True], "each held unit is logged"
    monkeypatch.setattr(ml_scorer, "audited", lambda *_: True)
    preds, _ = determine.apply_ml_keep("S", [named])
    assert preds[0].outcome == "held", "the audit samples only what Auto-KEEP would have dropped"


@budget(load="pure")
def test_ml_eligible_skips_offered_open_question_and_oversized_block():
    cv = canvas.Canvas(1000, 3000, (), canvas.EndZones(500, 2500, (0,), (0,)), None, "strip", 1.0)
    u_ok = _unit(1, "block", (0, 200), SIG_A)
    u_tall = _unit(2, "block", (0, 1700), SIG_B)
    u_leaf = _unit(3, "leaf", (0, 1700), SIG_C, extra=(None, 0, None, "last"))
    assert determine.ml_eligible(cv, u_ok, None, offered_ids=frozenset(), has_open_question=None) == "block"
    assert determine.ml_eligible(cv, u_ok, None, offered_ids=frozenset({1}), has_open_question=None) is None
    assert (
        determine.ml_eligible(cv, u_ok, None, offered_ids=frozenset(), has_open_question=lambda s: s == SIG_A) is None
    )
    assert determine.ml_eligible(cv, u_tall, None, offered_ids=frozenset(), has_open_question=None) is None
    assert determine.ml_eligible(cv, u_leaf, None, offered_ids=frozenset(), has_open_question=None) == "leaf"


@budget(load="pure")
def test_is_unsafe_junk_flags_semantic_only_and_banded_or_retired_child_leaves():
    leaf_clean = _unit(10, "leaf", (0, 1400), SIG_A, extra=(None, 0, None, "last"))
    leaf_banded = _unit(11, "leaf", (0, 1400), SIG_B, extra=(None, 1, None, "last"))
    retired_band = _unit(12, "block", (0, 200), SIG_C, extra=(11, 1, "top", "last"))
    leaf_margined = _unit(13, "leaf", (0, 1400), SIG_D, extra=(None, 2, None, "last"))
    sole_blk = _unit(14, "block", (100, 1300), SIG_NEAR_A, extra=(13, 2, None, "last"))
    all_units = {u["id"]: u for u in (leaf_clean, leaf_banded, retired_band, leaf_margined, sole_blk)}

    uctx = determine.UnsafeJunkContext(all_units, {13: [14]}, {13: 14}, frozenset())
    assert (
        determine.is_unsafe_junk(leaf_clean, propose.Proposal(10, (propose.REASON_SEMANTIC,)), uctx, norm_height=1400)
        is True
    )
    assert (
        determine.is_unsafe_junk(leaf_clean, propose.Proposal(10, (propose.REASON_KEYWORD,)), uctx, norm_height=1400)
        is False
    )
    assert (
        determine.is_unsafe_junk(leaf_banded, propose.Proposal(11, (propose.REASON_KEYWORD,)), uctx, norm_height=1400)
        is True
    )
    assert (
        determine.is_unsafe_junk(leaf_margined, propose.Proposal(13, (propose.REASON_KEYWORD,)), uctx, norm_height=1400)
        is False
    )
    uctx_prop = determine.UnsafeJunkContext(all_units, {13: [14]}, {13: 14}, frozenset({14}))
    assert (
        determine.is_unsafe_junk(
            leaf_margined, propose.Proposal(13, (propose.REASON_KEYWORD,)), uctx_prop, norm_height=1400
        )
        is True
    )


@budget(load="pure")
def test_is_unsafe_junk_enforces_d61_block_auto_junk_height_cap():
    blk = _unit(1, "block", (0, 200), SIG_A)
    pe = _unit(2, "block", (0, 1200), SIG_B, extra=(None, 0, "top", "first"))
    leaf = _unit(3, "leaf", (0, 1800), SIG_C, extra=(None, 1, None, "last"))
    uctx = determine.UnsafeJunkContext({1: blk, 2: pe, 3: leaf}, {}, {}, frozenset())
    kw = propose.Proposal(1, (propose.REASON_KEYWORD,))
    assert determine.is_unsafe_junk(blk, kw, uctx, norm_height=ml_features.MAX_BLOCK_AUTO_JUNK_PX) is False
    assert determine.is_unsafe_junk(blk, kw, uctx, norm_height=ml_features.MAX_BLOCK_AUTO_JUNK_PX + 1) is True
    assert determine.is_unsafe_junk(blk, kw, uctx, norm_height=1250) is True
    assert determine.is_unsafe_junk(blk, kw, uctx, norm_height=None) is True
    assert determine.is_unsafe_junk(pe, propose.Proposal(2, (propose.REASON_KEYWORD,)), uctx, norm_height=1200) is False
    assert (
        determine.is_unsafe_junk(leaf, propose.Proposal(3, (propose.REASON_KEYWORD,)), uctx, norm_height=1800) is False
    )


@budget(load="fs")
@pytest.mark.parametrize(
    "case",
    [
        ("junk", True, "waiting", "held"),
        ("junk", False, "waiting", "held"),
        ("keep", True, "done", "acted"),
    ],
    ids=["junk-active-held", "junk-shadow-held", "keep-acted"],
)
def test_runner_d61_normalizes_strip_block_height_before_auto_junk_cap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: tuple[Literal["junk", "keep"], bool, str, str],
):
    """On a 720 px wide strip, a 750 px raw block normalizes to 1042 px (>800): held for junk, acted for keep."""
    verdict, auto_junk, want_status, want_outcome = case
    monkeypatch.setattr(ml_scorer, "audited", lambda *_: False)
    rng = np.random.default_rng(17)
    arr = rng.integers(30, 220, size=(750, 720, 3), dtype=np.uint8)
    page_path = tmp_path / "001.png"
    Image.fromarray(arr, "RGB").save(page_path, "PNG")
    seg = segment.segment_chapter([str(page_path)], ["001.png"], [(720, 750)], layout="strip")
    assert seg.cv.width == 720
    blk = next(u for u in seg.units if u["kind"] == "block")
    raw_h = blk["rows"][1] - blk["rows"][0]
    assert raw_h <= ml_features.MAX_BLOCK_AUTO_JUNK_PX
    assert propose.norm_height(raw_h, seg.cv.width) > ml_features.MAX_BLOCK_AUTO_JUNK_PX

    words: ocr.WordLists = {"keywords": ["discord"], "weak": [], "paired": [], "suppress": []}
    score = ml_scorer.Score(0.99 if verdict == "junk" else 0.01, verdict)
    opts = runner.RunOptions(
        series_key="S",
        chapter_id=1,
        content_digest="dig",
        decided_at=AT,
        words=words,
        ml_score_fn=lambda _inp: score,
        ml_auto_junk=auto_junk,
        write_nothing=True,
    )
    res = runner.run_chapter(seg, _near_only(blk["signature"]), opts)
    assert res.status == want_status
    assert len(res.ml_decisions) == 0
    by_key = {p.key_value: p.outcome for p in res.ml_predictions}
    assert by_key[blk["signature"]] == want_outcome


def _run_keep(
    seg: segment.SegmentResult,
    dec: decision_store.Decisions,
    texts: dict[int, str],
    scan: runner.ScanChapterResult | None = None,
) -> runner.RunResult:
    """Run `seg` with every unit scored a keep, `.com` a weak keyword, and each unit's OCR text by its height."""
    opts = runner.RunOptions(
        series_key="S",
        chapter_id=1,
        content_digest="dig",
        decided_at=AT,
        words={"keywords": [".com"], "weak": [".com"], "paired": [], "suppress": []},
        ocr_fn=lambda ims: [texts.get(im.height, "") for im in ims],
        ml_score_fn=lambda _inp: KEEP_SCORE,
        write_nothing=True,
    )
    return runner.run_chapter(seg, dec, opts, scan=scan)


@budget(load="fs")
@pytest.mark.parametrize(("text", "want"), [("read at site.com", "waiting"), ("a quiet day", "done")])
def test_a_tall_strip_unit_naming_a_site_is_asked_not_auto_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, text: str, want: str
):
    monkeypatch.setattr(ml_scorer, "audited", lambda *_: False)
    arr = np.random.default_rng(17).integers(30, 220, size=(1200, 1000, 3), dtype=np.uint8)
    path = tmp_path / "001.png"
    Image.fromarray(arr, "RGB").save(path, "PNG")
    seg = segment.segment_chapter([str(path)], ["001.png"], [(1000, 1200)], layout="strip")
    blk = next(u for u in seg.units if u["kind"] == "block")
    assert blk["rows"][1] - blk["rows"][0] > ocr.MAX_WEAK_PX
    res = _run_keep(seg, _near_only(blk["signature"]), {1200: text})
    assert res.status == want
    assert [q.key_value for q in res.questions] == ([blk["signature"]] if want == "waiting" else [])


def _body_page(tmp_path: Path) -> tuple[segment.SegmentResult, segment.Unit, segment.Unit]:
    """Return a mid-chapter page of art and its 1 block, 900 px of that art: `(segments, page unit, block)`."""
    arr = np.full((1500, 1000, 3), 255, dtype=np.uint8)
    arr[100:1400, 100:900] = np.random.default_rng(5).integers(30, 220, size=(1300, 800, 3), dtype=np.uint8)
    path = tmp_path / "001.png"
    Image.fromarray(arr, "RGB").save(path, "PNG")
    seg = segment.segment_chapter([str(path)], ["001.png"], [(1000, 1500)], layout="pages")
    found = next(u for u in seg.units if u["kind"] == "leaf")
    block = _unit(9001, "block", (300, 1200), SIG_D, extra=(found["id"], None, None, "body"))
    leaf: segment.Unit = {**found, "zone": "body", "members": [block["id"]]}
    return replace(seg, units=(leaf, block)), leaf, block


@budget(load="fs")
@pytest.mark.parametrize(("text", "want"), [("read at site.com", "waiting"), ("a quiet day", "done")])
def test_a_page_never_read_is_asked_when_its_only_block_names_a_site(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, text: str, want: str
):
    monkeypatch.setattr(ml_scorer, "audited", lambda *_: False)
    seg, leaf, block = _body_page(tmp_path)
    res = _run_keep(seg, _near_only(block["signature"]), {900: text})
    assert res.status == want
    assert [q.key_value for q in res.questions] == ([leaf["signature"]] if want == "waiting" else [])


@budget(load="fs")
def test_a_page_whose_only_block_was_cut_is_not_held_for_that_blocks_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(ml_scorer, "audited", lambda *_: False)
    seg, leaf, block = _body_page(tmp_path)
    ad = propose.UnitEvidence(
        ocr_text="read at site.com",
        wording=None,
        unit_height=900,
        text_hits=(),
        domain_hit=False,
        qr_urls=(),
        qr_junk=False,
        clip_b64=None,
        semantic_hit=False,
        semantic_reasons=(),
        band_metrics=None,
    )
    scan = runner.ScanChapterResult(
        seg=seg,
        extras=propose_lookup.PageScanExtras((), (), (), {}),
        evidence={block["id"]: ad},
        sightings=(),
        repeating=propose_lookup.RepeatingResult((), None, frozenset()),
        skipped_ocr_ids=frozenset(),
    )
    res = _run_keep(seg, _near_only(leaf["signature"], cut=block["signature"]), {}, scan)
    assert [(p.key_value, p.outcome) for p in res.ml_predictions] == [(leaf["signature"], "acted")]
    assert res.status == "done"


@budget(load="fs")
def test_e2e_scratch_config_respects_ml_auto_junk_flag(tmp_path: Path):
    base = config.load()
    default_cfg, _ = e2e_regression.e2e_scratch_config(
        base, tmp_path / "active", db_name="mp_test_cfg_a", ml_model="m1"
    )
    shadow_cfg, _ = e2e_regression.e2e_scratch_config(
        base, tmp_path / "shadow", db_name="mp_test_cfg_s", ml_model="m1", ml_auto_junk=False
    )
    assert default_cfg["junk"]["ml_auto_junk"] is True
    assert shadow_cfg["junk"]["ml_auto_junk"] is False


@budget(load="pure")
def test_apply_ml_junk_retired_near_audit_and_symmetric_option_a_dedup(monkeypatch):
    monkeypatch.setattr(ml_scorer, "audited", lambda _sk, _k, key, _v: key == SIG_A)
    u_aud = _unit(1, "block", (0, 100), SIG_A)
    u_near = _unit(2, "block", (100, 200), SIG_NEAR_A)
    u_ret = _unit(3, "block", (200, 300), SIG_B)
    u_leaf = _unit(4, "leaf", (0, 1400), SIG_C, extra=(None, 0, None, "last"))
    u_same_sole = _unit(5, "block", (300, 400), SIG_D)

    retired_sig = images.sig_from_str(SIG_B)
    ctx = determine.MlJunkContext(
        series_key="S",
        ml_auto_junk=True,
        ml_retired_fn=lambda s: images.matches(s, retired_sig),
        acted_ml_sigs=(),
        next_placeholder_id=-1,
        chapter_id=7,
    )
    res = determine.apply_ml_junk(
        ctx,
        [
            _cand(u_aud),
            _cand(u_near),
            _cand(u_ret),
            _cand(u_leaf, v3_kind="leaf", sole_block_sig=SIG_D),
            _cand(u_same_sole),
        ],
    )
    by_key = {p.key_value: p.outcome for p in res.predictions}
    assert by_key == {SIG_A: "audit", SIG_NEAR_A: "held", SIG_B: "held", SIG_C: "acted", SIG_D: "acted"}
    assert len(res.decisions) == 1
    assert res.decisions[0].placeholder_id == -1
    assert {k.key_value for k in res.decisions[0].keys} == {SIG_C, SIG_D}
    assert all(k.key_kind == "signature" for k in res.decisions[0].keys)
    assert res.judgements[4].decision_id == -1
    assert res.judgements[5].decision_id == -1


@budget(load="pure")
def test_cause_label_and_patch_dossier_ml_ids():
    unit_ml: edit.UnitCause = {"kind": "unit", "unit": 1, "decision": -1, "rule": None}
    unit_dec: edit.UnitCause = {"kind": "unit", "unit": 1, "decision": 42, "rule": None}
    cleanup: edit.CleanupCause = {"kind": "cleanup", "reason": "gap_trim"}
    assert runner.cause_label(unit_ml) == "ml"
    assert runner.cause_label(unit_dec) == "decision 42"
    assert runner.cause_label(cleanup) == "cleanup"

    edit_doc: dict[str, Json] = {
        "version": 1,
        "ops": [
            {
                "op": "remove_page",
                "page": 0,
                "cause": {"kind": "unit", "unit": 1, "decision": -1, "rule": None},
            }
        ],
    }
    draft = dossier_store.DossierDraft(
        series_key="S",
        chapter_id=1,
        content_digest="d1",
        decided_at=AT,
        rounds=2,
        units=2,
        proposals=1,
        natures={"junk": 1},
        resolutions={"removed": 1},
        segment_version=segment.SEGMENT_VERSION,
        ocr_version="1",
        document={"edit": edit_doc},
        judged_units=(
            dossier_store.JudgedUnitDraft(0, "signature", SIG_A, "junk", "ml", decision_id=-1, resolution="removed"),
        ),
        infill_audits=(dossier_store.InfillAuditDraft(0, -1, "infill-audit/x"),),
    )
    patched = junk_stage.patch_dossier_ml_ids(draft, {-1: 99})
    assert patched.judged_units[0].decision_id == 99
    assert patched.infill_audits[0].decision_id == 99
    patched_edit = cast("dict[str, Json]", patched.document["edit"])
    patched_ops = cast("list[dict[str, Json]]", patched_edit["ops"])
    patched_cause = cast("dict[str, Json]", patched_ops[0]["cause"])
    assert patched_cause["decision"] == 99
    orig_ops = cast("list[dict[str, Json]]", edit_doc["ops"])
    orig_cause = cast("dict[str, Json]", orig_ops[0]["cause"])
    assert orig_cause["decision"] == -1
    with pytest.raises(ValueError, match="unmapped"):
        junk_stage.patch_dossier_ml_ids(draft, {})


@budget(load="db")
def test_workflow_waiting_and_needs_human_after_commit_semantics(tmp_path):
    cfg = site_cfg(tmp_path)
    fired: list[str] = []
    with closing(db.connect(cfg)) as conn:
        s1 = add_series(conn, "S1")
        s2 = add_series(conn, "S2")
        s3 = add_series(conn, "S3")
        s4 = add_series(conn, "S4")
        c1 = add_chapter(conn, s1, "c1", "junk", number=1)
        c2 = add_chapter(conn, s2, "c2", "junk", number=2)
        c3 = add_chapter(conn, s3, "c3", "junk", number=3)
        c4 = add_chapter(conn, s4, "c4", "junk", number=4)

        def stage(ctx: workflow.Context, ch: db.Row) -> workflow.OUTCOMES:
            cid = int(ch["id"])
            if cid == c1:
                return workflow.Waiting("junk_decision", after_commit=lambda: fired.append("wait"))
            if cid == c2:
                return workflow.NeedsHuman("bad", after_commit=lambda: fired.append("hold"))
            if cid == c3:
                with db.transaction(ctx.conn):
                    ctx.conn.execute("UPDATE chapter SET status='done', claimed_by=NULL WHERE id = %s", (c3,))
                return workflow.Waiting("junk_decision", after_commit=lambda: fired.append("lost"))

            def retry(_conn: db.Connection) -> None:
                raise errors.RecordRetryError

            return workflow.Waiting("junk_decision", record=retry, after_commit=lambda: fired.append("rb"))

        ctx = workflow.context(cfg, conn, "process")
        workflow.drain(ctx, {"junk": stage})
        assert sorted(fired) == ["hold", "wait"]
        rows = dict(
            conn.execute(
                "SELECT id, status FROM chapter WHERE id = ANY(%s) ORDER BY id", ([c1, c2, c3, c4],)
            ).fetchall()
        )
        assert rows == {c1: "waiting", c2: "needs_human", c3: "done", c4: "ready"}


@budget(load="db")
def test_commit_ml_decisions_raises_record_retry_on_conflict(tmp_path):
    cfg = site_cfg(tmp_path)
    with closing(db.connect(cfg)) as conn:
        with db.transaction(conn):
            decision_store.upsert(
                conn,
                decision_store.DecisionWrite(
                    series_key="S",
                    nature="content",
                    determiner="human",
                    decided_at=AT,
                    keys=(decision_store.KeySpec("signature", SIG_A),),
                ),
            )
        draft = runner.MlDecisionDraft(
            placeholder_id=-1,
            unit_id=1,
            unit_kind="block",
            keys=(decision_store.KeySpec("signature", SIG_A),),
            ground="own",
            zone="last",
            page_end=None,
            ocr_text="",
            wording=None,
            unit_height=100,
            chapters=1,
            page=0,
            rows=(0, 100),
            reasons=("keyword",),
            semantic_reasons=(),
            semantic_own_series=False,
            cited=(),
            removed_ranges=(),
        )
        spec = junk_stage.MlCommitSpec("S", 1, "clip_test", AT, {-1: "ml-1-1-1"})
        with pytest.raises(junk_stage.MlDecisionsChanged), db.transaction(conn):
            junk_stage.commit_ml_decisions(conn, spec, [draft])


@budget(load="db")
def test_e2e_check_semantic_only_safety_filters_nature_junk(tmp_path):
    cfg = site_cfg(tmp_path)
    with closing(db.connect(cfg)) as conn:
        with db.transaction(conn):
            conn.execute(
                """INSERT INTO ml_prediction
                    (series_key, key_kind, key_value, model_id, prob, nature, outcome, chapter, predicted_at)
                VALUES ('S', 'signature', %s, 'm1', 0.01, 'content', 'acted', 1, %s)""",
                (SIG_A, AT),
            )
        e2e_regression.check_semantic_only_safety(conn, {("S", "signature", SIG_A)})
        with db.transaction(conn):
            conn.execute(
                """INSERT INTO ml_prediction
                    (series_key, key_kind, key_value, model_id, prob, nature, outcome, chapter, predicted_at)
                VALUES ('S', 'signature', %s, 'm1', 0.99, 'junk', 'acted', 1, %s)""",
                (SIG_B, AT),
            )
        with pytest.raises(e2e_regression.E2EAssertionError, match="non-held"):
            e2e_regression.check_semantic_only_safety(conn, {("S", "signature", SIG_B)})


@budget(load="pure")
def test_e2e_max_process_rounds_cli_validation():
    with pytest.raises(SystemExit) as exc:
        e2e_regression.main(["--max-process-rounds", "0"])
    assert exc.value.code == 2


@budget(load="db")
def test_e2e_process_phase_claude_stop_for_human_runs_reviewable_then_pauses(tmp_path, monkeypatch):
    cfg = site_cfg(tmp_path)
    claude_calls = 0

    def fake_run_part(_cfg, _part, _fakes):
        return None

    def fake_open_rows(_conn):
        unsure = claude_calls >= 1
        return [
            SimpleNamespace(
                id=1,
                series_key="S",
                key_kind="signature",
                key_value=SIG_A,
                unsure=unsure,
                reviews=0,
                meta=question_store.QuestionMeta(unit_kind="block"),
            )
        ]

    def fake_claude(_cfg, _cfg_path, _token, *, allow_unsure=False):
        nonlocal claude_calls
        assert allow_unsure is True
        claude_calls += 1

    monkeypatch.setattr(e2e_regression, "_run_part", fake_run_part)
    monkeypatch.setattr(e2e_regression, "_verify_layouts", lambda *_: None)
    monkeypatch.setattr(e2e_regression.question_store, "open_rows", fake_open_rows)
    monkeypatch.setattr(e2e_regression, "run_claude_review", fake_claude)

    fake_tok = str(tmp_path / "tok")
    pctx = e2e_regression.ProcessCtx(
        cfg=cfg,
        cfg_path=Path("config.yaml"),
        fakes=cast("Any", None),
        selected=(),
        prod_to_scratch_sid={},
        ostate=e2e_regression.OracleState({}, {}, set(), None),
        opts=e2e_regression.RunOptions(
            use_claude=True,
            claude_token=fake_tok,
            stop_for_human=True,
            max_process_rounds=5,
        ),
        timings=e2e_regression.StageTimings(),
    )
    rounds_run, paused = e2e_regression.run_process_phase(pctx)
    assert claude_calls == 1
    assert rounds_run == 2
    assert paused is True


@budget(load="db")
def test_after_junk_drop_discards_ml_drafts_and_cleans_claim_dir(tmp_path, monkeypatch):
    cfg = site_cfg(tmp_path)
    claim_dir = tmp_path / "claim-99"
    (claim_dir / "decided" / "ml-1-1-1").mkdir(parents=True)
    (claim_dir / "decided" / "ml-1-1-1" / "unit.png").write_bytes(b"png")
    done_called: list[str] = []
    closed_called: list[str] = []
    monkeypatch.setattr(library_copy, "after_junk", lambda *_a, **_kw: workflow.Dropped("dup"))

    with closing(db.connect(cfg)) as conn:
        sid = add_series(conn, "S")
        cid = add_chapter(conn, sid, "c1", "junk", number=1)
        ch = db.one_row(conn, "SELECT * FROM chapter WHERE id = %s", (cid,))
        ctx = workflow.context(cfg, conn, "process")
        hooks = chapter_checks.JunkHooks(
            done=workflow.Done(
                record=lambda _c: done_called.append("done"),
                after_commit=lambda: done_called.append("after"),
            ),
            closed=lambda _c: closed_called.append("closed"),
            claim_dir=claim_dir,
        )
        out = chapter_checks.after_junk(ctx, ch, edit.Edit(version=edit.EDIT_VERSION, ops=[]), hooks)
        assert isinstance(out, workflow.Dropped)
        assert not claim_dir.exists(), "claim_dir cleaned when after_junk drops the chapter"
        assert out.record is not None
        with db.transaction(conn):
            out.record(conn)
        assert closed_called == ["closed"]
        assert done_called == []
        assert db.one_row(conn, "SELECT count(*) FROM decision")[0] == 0
        assert db.one_row(conn, "SELECT count(*) FROM ml_prediction")[0] == 0


@budget(load="pure")
def test_patch_dossier_ml_ids_passes_through_rule_infill_audit_none():
    """Rule infill audits (decision_id=None) survive ML placeholder ID remapping without TypeError."""
    draft = dossier_store.DossierDraft(
        series_key="Alpha",
        chapter_id=1,
        content_digest="abc",
        decided_at="2026-12-27T00:00:00+00:00",
        rounds=1,
        units=2,
        proposals=0,
        natures={"junk": 2},
        resolutions={"removed": 1, "infilled": 1},
        segment_version=1,
        ocr_version="v1",
        document={"edit": {"version": 1, "ops": []}},
        judged_units=(
            dossier_store.JudgedUnitDraft(0, "signature", "s1", "junk", "ml", decision_id=-1, resolution="removed"),
            dossier_store.JudgedUnitDraft(
                1, "signature", "s2", "junk", "rule", decision_id=None, rule="ocr_stamp:asura", resolution="infilled"
            ),
        ),
        infill_audits=(dossier_store.InfillAuditDraft(1, None, "infill-audit/rule-1"),),
    )
    patched = junk_stage.patch_dossier_ml_ids(draft, {-1: 42})
    assert patched.judged_units[0].decision_id == 42
    assert patched.judged_units[1].decision_id is None
    assert patched.infill_audits == (dossier_store.InfillAuditDraft(1, None, "infill-audit/rule-1"),)
