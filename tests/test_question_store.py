"""The question store (`manga_pipeline/junk/question_store.py`, schema step `0113_junk_redesign.sql`).

Covers `open_or_join` (exact, near signature/template, monotonic `meta` merge, `question_open_unit` safety), `is_open`
(an `offer` newer than a `content` decision, and `spot_reps`, included), `waited_on`, JSON validators,
image rendering, `cleanup` (`CLOSED_KEEP`, `ORPHAN_KEEP_S`, `RESERVED_DIRS`), and `state.reset` preservation.
"""

import json
import os
import time
from contextlib import closing
from typing import NamedTuple

import numpy as np
import pytest
from PIL import Image

from manga_pipeline import config, db, images, state
from manga_pipeline.junk import canvas, decision_store, marks, question_store, scan_store

from tests.builders import add_chapter, add_series, adopted, one
from tests.timing import budget

OLD_STAMP = "2000-01-01T00:00:00+00:00"
DECIDED_EARLY = "2026-01-01T00:00:00+00:00"
OFFERED_LATER = "2026-01-02T00:00:00+00:00"
DECIDED_AFTER = "2026-01-03T00:00:00+00:00"


@pytest.fixture
def site(tmp_path):
    cfg = adopted(tmp_path)
    with closing(db.connect(cfg)) as conn:
        yield cfg, conn


def _noise_sig(seed: int, size: tuple[int, int] = (120, 160)) -> str:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 256, (size[1], size[0], 3), dtype=np.uint8)
    sig = images.junk_key(Image.fromarray(arr))
    assert sig is not None
    return sig


def _spot_key(seed: int, size: tuple[int, int] = (24, 24)) -> str:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 256, (size[1], size[0], 3), dtype=np.uint8)
    mask = np.ones((size[1], size[0]), dtype=bool)
    return marks.Template(arr, mask).key_text()


class _DraftOpts(NamedTuple):
    key_kind: str = "signature"
    reasons: tuple[str, ...] = ("r1",)
    folder: str = "q-1-1-1"
    offered: bool = False
    unsure: bool = False
    series_key: str = "S"


def _draft(
    key_value: str,
    meta: question_store.QuestionMeta | None = None,
    opts: _DraftOpts | None = None,
) -> question_store.QuestionDraft:
    o = opts or _DraftOpts()
    m = meta or question_store.QuestionMeta(unit_kind="block")
    return question_store.QuestionDraft(
        series_key=o.series_key,
        key_kind=o.key_kind,
        key_value=key_value,
        reasons=o.reasons,
        folder=o.folder,
        meta=m,
        offered=o.offered,
        unsure=o.unsure,
    )


def _make_folder(cfg: config.Config, name: str) -> None:
    d = question_store.folder(cfg, name)
    d.mkdir(parents=True, exist_ok=True)
    (d / "unit.png").write_bytes(b"png")


def _wait_chapter_on(conn: db.Connection, chapter_id: int, q_ids: tuple[int, ...], *, status: str = "waiting") -> None:
    series_id = one(conn, "SELECT series_id FROM chapter WHERE id = %s", (chapter_id,))
    digest = one(conn, "SELECT content_digest FROM chapter WHERE id = %s", (chapter_id,)) or "d"
    with db.transaction(conn):
        waiting_on = "junk_decision" if status == "waiting" else None
        claimed_by = "process@test" if status == "claimed" else None
        conn.execute(
            "UPDATE chapter SET status = %s, waiting_on = %s, claimed_by = %s, content_digest = %s WHERE id = %s",
            (status, waiting_on, claimed_by, digest, chapter_id),
        )
        scan_store.save_scan(
            conn,
            scan_store.ScanRow(
                chapter_id=chapter_id,
                series_id=int(series_id),
                series_key="S",
                content_digest=str(digest),
                layout="pages",
                segment_version=1,
                ocr_version="v1",
                embedding_version=None,
                document={},
                questions=q_ids,
                scanned_at=DECIDED_EARLY,
            ),
        )


def _insert_decision(
    conn: db.Connection,
    write: decision_store.DecisionWrite,
    *,
    supersede: bool = False,
) -> int:
    with db.transaction(conn):
        act_id = decision_store.new_act(conn, "test", write.decided_at)
        res = decision_store.upsert(conn, write, act_id=act_id, supersede=supersede)
        assert res.decision_id is not None
        return res.decision_id


@budget(load="db")
def test_open_or_join_inserts_new_row_and_decodes_meta(site):
    """Opening a fresh question inserts 1 row and round-trips its `meta` JSON column."""
    _cfg, conn = site
    sig = _noise_sig(1)
    extra = (decision_store.KeySpec("wording", "join our discord", 120),)
    meta = question_store.QuestionMeta(unit_kind="leaf", found_by=None, extra_keys=extra)
    with db.transaction(conn):
        row, is_new = question_store.open_or_join(conn, _draft(sig, meta), DECIDED_EARLY)
    assert is_new is True
    assert (row.series_key, row.key_kind, row.key_value, row.reasons) == ("S", "signature", sig, ("r1",))
    assert row.meta == meta
    assert question_store.open_by_ids(conn, [row.id]) == [row]


@budget(load="db")
def test_open_or_join_exact_key_merges_meta_monotonically(site):
    """Joining an open question unions reasons/extra_keys/spot_reps and ORs offered/unsure; keeps opener unit_kind."""
    _cfg, conn = site
    sig = _noise_sig(2)
    k1 = decision_store.KeySpec("wording", "first line", 80)
    k2 = decision_store.KeySpec("wording", "second line", 90)
    m1 = question_store.QuestionMeta(unit_kind="leaf", found_by=None, extra_keys=(k1,), spot_reps=("t1",))
    m2 = question_store.QuestionMeta(unit_kind="block", found_by="spot", extra_keys=(k1, k2), spot_reps=("t1", "t2"))
    with db.transaction(conn):
        first, new1 = question_store.open_or_join(conn, _draft(sig, m1, _DraftOpts(reasons=("r1",))), DECIDED_EARLY)
        joined, new2 = question_store.open_or_join(
            conn,
            _draft(sig, m2, _DraftOpts(reasons=("r1", "r2"), folder="q-9-9-9", offered=True, unsure=True)),
            OFFERED_LATER,
        )
    assert (new1, new2) == (True, False)
    assert joined.id == first.id
    assert joined.folder == first.folder, "joining keeps the opener's image folder"
    assert joined.reasons == ("r1", "r2")
    assert (joined.offered, joined.unsure) == (True, True)
    assert joined.meta == question_store.QuestionMeta(
        unit_kind="leaf",
        found_by="spot",
        extra_keys=(k1, k2),
        spot_reps=("t1", "t2"),
    )


@budget(load="db")
def test_open_or_join_matches_near_signature_and_template(site):
    """Near signatures and matching spot templates join the open row instead of inserting duplicates."""
    _cfg, conn = site
    base_sig = _noise_sig(3)
    tiles_part, aspect_part = base_sig.split("|")
    flipped = f"{int(tiles_part[0], 16) ^ 1:x}"
    near_sig = flipped + tiles_part[1:] + "|" + aspect_part
    tpl = _spot_key(4)
    tpl_meta = question_store.QuestionMeta(unit_kind="spot", found_by="spot", spot_reps=(tpl,))
    with db.transaction(conn):
        s1, s_new1 = question_store.open_or_join(conn, _draft(base_sig, opts=_DraftOpts(folder="q-1")), DECIDED_EARLY)
        s2, s_new2 = question_store.open_or_join(conn, _draft(near_sig, opts=_DraftOpts(folder="q-2")), DECIDED_EARLY)
        t1, t_new1 = question_store.open_or_join(
            conn, _draft(tpl, tpl_meta, _DraftOpts(key_kind="template", folder="q-3")), DECIDED_EARLY
        )
        t2, t_new2 = question_store.open_or_join(
            conn, _draft(tpl, tpl_meta, _DraftOpts(key_kind="template", folder="q-4")), DECIDED_EARLY
        )
    assert (s_new1, s_new2, s2.id) == (True, False, s1.id)
    assert (t_new1, t_new2, t2.id) == (True, False, t1.id)


@budget(load="db")
def test_open_or_join_wording_joins_only_on_exact_value(site):
    """Wording questions skip fuzzy matching and open separate rows for distinct normalized strings."""
    _cfg, conn = site
    opts = _DraftOpts(key_kind="wording")
    with db.transaction(conn):
        w1, n1 = question_store.open_or_join(conn, _draft("discord gg abc", opts=opts), DECIDED_EARLY)
        w2, n2 = question_store.open_or_join(conn, _draft("discord gg abd", opts=opts), DECIDED_EARLY)
        w3, n3 = question_store.open_or_join(conn, _draft("discord gg abc", opts=opts), DECIDED_EARLY)
    assert (n1, n2, n3) == (True, True, False)
    assert w1.id != w2.id
    assert w3.id == w1.id


@budget(load="db")
def test_open_or_join_allows_new_row_after_previous_closed(site):
    """`question_open_unit` is partial (`WHERE closed_at IS NULL`), so a closed row does not block reopening."""
    _cfg, conn = site
    sig = _noise_sig(5)
    with db.transaction(conn):
        first, _ = question_store.open_or_join(conn, _draft(sig, opts=_DraftOpts(folder="q-1")), DECIDED_EARLY)
        conn.execute("UPDATE question SET closed_at = %s WHERE id = %s", (OLD_STAMP, first.id))
        second, is_new = question_store.open_or_join(conn, _draft(sig, opts=_DraftOpts(folder="q-2")), DECIDED_EARLY)
    assert is_new is True
    assert second.id != first.id


@budget(load="db")
def test_is_open_d18_guard_keeps_offered_unsure_open_while_content_predates_offer(site):
    """An offered+unsure question stays open while active `content` decision predates the offer."""
    _cfg, conn = site
    sig = _noise_sig(6)
    key = decision_store.KeySpec("signature", sig)
    _insert_decision(
        conn,
        decision_store.DecisionWrite(
            series_key="S", nature="content", determiner="human", decided_at=DECIDED_EARLY, keys=(key,)
        ),
    )
    with db.transaction(conn):
        q, _ = question_store.open_or_join(conn, _draft(sig, opts=_DraftOpts(offered=True, unsure=True)), OFFERED_LATER)
    decisions = decision_store.Decisions(conn, "S")
    assert question_store.is_open(q, decisions, offer_state=question_store.ActiveOfferState(OFFERED_LATER)) is True
    assert question_store.is_open(q, decisions, offer_state=None) is False
    # A newer content decision resolves the conflict with the offer.
    _insert_decision(
        conn,
        decision_store.DecisionWrite(
            series_key="S", nature="content", determiner="human", decided_at=DECIDED_AFTER, keys=(key,)
        ),
        supersede=True,
    )
    decisions_after = decision_store.Decisions(conn, "S")
    assert (
        question_store.is_open(q, decisions_after, offer_state=question_store.ActiveOfferState(OFFERED_LATER)) is False
    )


@budget(load="db")
def test_is_open_matches_its_own_key_and_spot_reps_only(site):
    """A decision on the question's own key or a `spot_reps` template answers it, one on its page's block does not."""
    _cfg, conn = site
    primary = _noise_sig(7)
    extra_sig = _noise_sig(8)
    tpl = _spot_key(9)
    with db.transaction(conn):
        q_sig, _ = question_store.open_or_join(
            conn,
            _draft(
                primary,
                question_store.QuestionMeta(
                    unit_kind="leaf", extra_keys=(decision_store.KeySpec("signature", extra_sig),)
                ),
            ),
            DECIDED_EARLY,
        )
        q_spot, _ = question_store.open_or_join(
            conn,
            _draft(
                tpl,
                question_store.QuestionMeta(unit_kind="spot", found_by="spot", spot_reps=(tpl,)),
                _DraftOpts(key_kind="template"),
            ),
            DECIDED_EARLY,
        )
    assert question_store.is_open(q_sig, decision_store.Decisions(conn, "S")) is True
    assert question_store.is_open(q_spot, decision_store.Decisions(conn, "S")) is True
    _insert_decision(
        conn,
        decision_store.DecisionWrite(
            series_key="S",
            nature="junk",
            determiner="human",
            decided_at=DECIDED_EARLY,
            keys=(decision_store.KeySpec("signature", extra_sig),),
        ),
    )
    _insert_decision(
        conn,
        decision_store.DecisionWrite(
            series_key="S",
            nature="junk",
            determiner="human",
            decided_at=DECIDED_EARLY,
            keys=(decision_store.KeySpec("template", tpl),),
            found_by="spot",
        ),
    )
    decisions = decision_store.Decisions(conn, "S")
    assert question_store.is_open(q_sig, decisions) is True, "still asked: listed until its own key is decided"
    assert question_store.is_open(q_spot, decisions) is False
    _insert_decision(
        conn,
        decision_store.DecisionWrite(
            series_key="S",
            nature="content",
            determiner="human",
            decided_at=DECIDED_EARLY,
            keys=(decision_store.KeySpec("signature", primary),),
        ),
    )
    assert question_store.is_open(q_sig, decision_store.Decisions(conn, "S")) is False


@budget(load="db")
def test_waited_on_includes_waiting_and_needs_human_junk_chapters(site):
    """`waited_on` collects `scan.questions` ids from both `waiting` and `needs_human` junk chapters."""
    _cfg, conn = site
    sid = add_series(conn, "S")
    ch_wait = add_chapter(conn, sid, "c1", "junk", number=1)
    ch_nh = add_chapter(conn, sid, "c2", "junk", number=2)
    ch_conv = add_chapter(conn, sid, "c3", "convert", number=3)
    with db.transaction(conn):
        q1, _ = question_store.open_or_join(conn, _draft(_noise_sig(10), opts=_DraftOpts(folder="q-1")), DECIDED_EARLY)
        q2, _ = question_store.open_or_join(conn, _draft(_noise_sig(11), opts=_DraftOpts(folder="q-2")), DECIDED_EARLY)
        q3, _ = question_store.open_or_join(conn, _draft(_noise_sig(12), opts=_DraftOpts(folder="q-3")), DECIDED_EARLY)
    _wait_chapter_on(conn, ch_wait, (q1.id,), status="waiting")
    _wait_chapter_on(conn, ch_nh, (q2.id,), status="needs_human")
    _wait_chapter_on(conn, ch_conv, (q3.id,), status="waiting")
    assert question_store.waited_on(conn) == {q1.id, q2.id}


@budget(load="db")
@pytest.mark.parametrize(
    ("reasons", "meta", "match"),
    [
        ("[1, 2]", "{}", "question.reasons must be a JSON array of strings"),
        ("[]", json.dumps({"unit_kind": "bogus"}), "question.meta.unit_kind"),
        ("[]", json.dumps({"found_by": "spot"}), "must include 'unit_kind'"),
        ("[]", json.dumps({"unit_kind": "block", "found_by": "bogus"}), "question.meta.found_by"),
        (
            "[]",
            json.dumps({"unit_kind": "block", "extra_keys": [["signature", "x"]]}),
            "extra_keys entries must be",
        ),
        (
            "[]",
            json.dumps({"unit_kind": "block", "extra_keys": [["wording", "x", 0]]}),
            "invalid extra_key height",
        ),
        ("[]", json.dumps({"unit_kind": "block", "spot_reps": [123]}), "question.meta.spot_reps"),
    ],
)
def test_open_by_ids_rejects_malformed_reasons_and_meta(site, reasons, meta, match):
    """Approved boundary JSON validators raise `ValueError` when reading malformed `reasons` or `meta`."""
    _cfg, conn = site
    with db.transaction(conn):
        qid = int(
            one(
                conn,
                """INSERT INTO question (series_key, key_kind, key_value, reasons, folder, created_at, meta)
                VALUES ('S', 'signature', 'bad|1.0', %s, 'q-bad', %s, %s) RETURNING id""",
                (reasons, DECIDED_EARLY, meta),
            )
        )
    with pytest.raises(ValueError, match=match):
        question_store.open_by_ids(conn, [qid])


@budget(load="fs")
def test_write_images_and_context_renderers_produce_expected_files(site, tmp_path):
    """`write_images` scales images to `UNIT_WIDTH`, writes `info.json`, and context renderers draw markers."""
    cfg, _conn = site
    page_path = tmp_path / "p0.png"
    wide_im = Image.new("RGB", (1400, 600), (240, 240, 240))
    wide_im.save(page_path, "PNG")
    cv = canvas.Canvas(
        layout="pages",
        width=1400,
        height=600,
        pages=(canvas.CanvasPage(page=0, path=page_path, w=1400, h=600, top=0, th=600),),
        end_zones=canvas.EndZones(first_end=600, last_start=0, first_pages=(0,), last_pages=(0,)),
        split=None,
        page_shape=None,
    )
    removed: list[question_store.QuestionRemovedRange] = [{"start": 0, "end": 100, "label": "d1"}]
    strip_ctx = question_store.render_strip_context(wide_im, (0, 600), (120, 260), removed)
    page_ctx = question_store.render_page_context(cv, 0, (10, 20, 300, 200), page_im=wide_im)
    info: question_store.QuestionInfo = {
        "series": "S",
        "unit_kind": "block",
        "ground": "white",
        "zone": "head",
        "reasons": ["ocr"],
        "text": "join our discord",
        "wording": "join our discord",
        "unit_height": 140,
        "chapters": 1,
        "position": {"chapter": 1, "page": 0, "rows": [120, 260], "box": None, "height": 600},
        "removed": removed,
        "cited": [],
        "page_end": None,
        "semantic_own_series": False,
    }
    dest = question_store.write_images(cfg, "q-render-1", wide_im, strip_ctx, info)
    with Image.open(dest / "unit.png") as u_im:
        assert u_im.width == question_store.UNIT_WIDTH
    assert (dest / "context.png").is_file()
    assert page_ctx.width <= question_store.UNIT_WIDTH
    assert json.loads((dest / "info.json").read_text(encoding="utf-8")) == info


@budget(load="fs")
def test_read_info_defaults_and_write_decided_images_dest_root(tmp_path):
    """`read_info` defaults the fields an `info.json` lacks; `write_decided_images` accepts a custom `Path` root."""
    folder = tmp_path / "legacy-q"
    folder.mkdir()
    raw = {
        "series": "S",
        "unit_kind": "block",
        "ground": "white",
        "zone": "head",
        "reasons": ["ocr"],
        "text": "",
        "wording": None,
        "unit_height": 120,
        "chapters": 1,
        "position": {"chapter": 1, "page": 0, "rows": [0, 120], "box": None},
        "removed": [],
        "cited": [],
    }
    (folder / "info.json").write_text(json.dumps(raw), encoding="utf-8")
    parsed = question_store.read_info(folder)
    assert "position" in parsed
    assert parsed["position"]["height"] is None
    assert parsed["page_end"] is None
    assert parsed["semantic_own_series"] is False

    custom_root = tmp_path / "extra-decided"
    im = Image.new("RGB", (64, 64), (255, 255, 255))
    dest = question_store.write_decided_images(custom_root, "dec-1", im, im, parsed)
    assert dest == custom_root / "dec-1"
    assert (dest / "unit.png").is_file()
    assert (dest / "context.png").is_file()
    assert json.loads((dest / "info.json").read_text(encoding="utf-8")) == parsed


@budget(load="db")
def test_cleanup_guards_question_open_unit_on_reopen_and_spares_reserved_dirs(site):
    """`cleanup` never unstamps a closed duplicate when an open row owns the key, and always spares `RESERVED_DIRS`."""
    cfg, conn = site
    sid = add_series(conn, "S")
    ch = add_chapter(conn, sid, "c1", "junk", number=1)
    sig = _noise_sig(20)
    with db.transaction(conn):
        q_open, _ = question_store.open_or_join(conn, _draft(sig, opts=_DraftOpts(folder="q-open")), DECIDED_EARLY)
        conn.execute("UPDATE question SET closed_at = %s WHERE id = %s", (OLD_STAMP, q_open.id))
        q_dup, _ = question_store.open_or_join(conn, _draft(sig, opts=_DraftOpts(folder="q-dup")), DECIDED_EARLY)
    _make_folder(cfg, "q-open")
    _make_folder(cfg, "q-dup")
    _wait_chapter_on(conn, ch, (q_open.id,))
    root = config.abs_path(cfg["paths"]["candidates"])
    orphan = root / "q-orphan"
    audit_dir = root / question_store.INFILL_AUDIT / "ch-1"
    decided_dir = root / question_store.DECIDED / "keep-1"
    for p in (orphan, audit_dir, decided_dir):
        p.mkdir(parents=True, exist_ok=True)
    old_mtime = time.time() - 2 * 86400
    for p in (orphan, root / question_store.INFILL_AUDIT, root / question_store.DECIDED):
        os.utime(p, (old_mtime, old_mtime))

    gone = question_store.cleanup(cfg, conn)
    assert gone == 0, "q_dup is stamped and q_open is reopened in 1 cleanup pass"
    assert one(conn, "SELECT closed_at FROM question WHERE id = %s", (q_dup.id,)) is not None
    assert one(conn, "SELECT closed_at FROM question WHERE id = %s", (q_open.id,)) is None
    assert not orphan.exists(), "aged orphan folder is swept"
    assert audit_dir.exists(), "infill-audit/ is in RESERVED_DIRS and must survive >24h cleanup"
    assert decided_dir.exists(), "decided/ is in RESERVED_DIRS and must survive >24h cleanup"


@budget(load="db")
def test_cleanup_never_unstamps_duplicate_when_other_row_stays_open(site):
    """When `q_active` is still open and waited on, `cleanup` leaves closed `q_closed` closed (no UniqueViolation)."""
    cfg, conn = site
    sid = add_series(conn, "S")
    ch1 = add_chapter(conn, sid, "c1", "junk", number=1)
    ch2 = add_chapter(conn, sid, "c2", "junk", number=2)
    sig = _noise_sig(22)
    with db.transaction(conn):
        q_closed, _ = question_store.open_or_join(conn, _draft(sig, opts=_DraftOpts(folder="q-c1")), DECIDED_EARLY)
        conn.execute("UPDATE question SET closed_at = %s WHERE id = %s", (OLD_STAMP, q_closed.id))
        q_active, _ = question_store.open_or_join(conn, _draft(sig, opts=_DraftOpts(folder="q-c2")), DECIDED_EARLY)
    _wait_chapter_on(conn, ch1, (q_closed.id,))
    _wait_chapter_on(conn, ch2, (q_active.id,))
    question_store.cleanup(cfg, conn)
    assert one(conn, "SELECT closed_at FROM question WHERE id = %s", (q_active.id,)) is None
    assert one(conn, "SELECT closed_at FROM question WHERE id = %s", (q_closed.id,)) == OLD_STAMP


@budget(load="db")
@pytest.mark.parametrize("status", ["ready", "claimed"])
def test_cleanup_spares_questions_of_ready_and_claimed_junk_chapters(site, status):
    """`waited_on` covers `stage='junk' AND status <> 'done'` so retried/claimed chapters keep questions."""
    cfg, conn = site
    sid = add_series(conn, "S")
    ch = add_chapter(conn, sid, "c1", "junk", number=1)
    with db.transaction(conn):
        q, _ = question_store.open_or_join(
            conn, _draft(_noise_sig(23), opts=_DraftOpts(folder="q-live")), DECIDED_EARLY
        )
    _wait_chapter_on(conn, ch, (q.id,), status=status)
    assert q.id in question_store.waited_on(conn)
    assert question_store.cleanup(cfg, conn) == 0
    assert one(conn, "SELECT closed_at FROM question WHERE id = %s", (q.id,)) is None


@budget(load="db")
def test_cleanup_preserves_d18_question_until_newer_decision_lands(site):
    """`cleanup` keeps an `offered AND unsure` question open while `content` predates `offer.offered_at`."""
    cfg, conn = site
    sid = add_series(conn, "S")
    ch = add_chapter(conn, sid, "c1", "junk", number=1)
    sig = _noise_sig(24)
    key = decision_store.KeySpec("signature", sig)
    _insert_decision(
        conn,
        decision_store.DecisionWrite(
            series_key="S", nature="content", determiner="human", decided_at=DECIDED_EARLY, keys=(key,)
        ),
    )
    with db.transaction(conn):
        q, _ = question_store.open_or_join(
            conn, _draft(sig, opts=_DraftOpts(folder="q-d18", offered=True, unsure=True)), OFFERED_LATER
        )
        conn.execute("UPDATE chapter SET content_digest = 'd' WHERE id = %s", (ch,))
        conn.execute(
            "INSERT INTO offer (chapter_id, content_digest, page, region, offered_at) "
            "VALUES (%s, 'd', 0, '{\"kind\": \"page\"}', %s)",
            (ch, OFFERED_LATER),
        )
    _wait_chapter_on(conn, ch, (q.id,), status="needs_human")
    question_store.cleanup(cfg, conn)
    assert one(conn, "SELECT closed_at FROM question WHERE id = %s", (q.id,)) is None, "D18 stays open"
    _insert_decision(
        conn,
        decision_store.DecisionWrite(
            series_key="S", nature="content", determiner="human", decided_at=DECIDED_AFTER, keys=(key,)
        ),
        supersede=True,
    )
    question_store.cleanup(cfg, conn)
    assert one(conn, "SELECT closed_at FROM question WHERE id = %s", (q.id,)) is not None, "newer decision closes D18"


@budget(load="db")
def test_cleanup_orphan_sweep_spares_legacy_candidate_and_decision_folders(site):
    """`question_store.cleanup` spares `junk_candidate.folder` and `junk_decision.images`."""
    cfg, conn = site
    root = config.abs_path(cfg["paths"]["candidates"])
    cand_dir = root / "legacy-cand-1"
    dec_dir = root / "legacy-dec-1"
    for p in (cand_dir, dec_dir):
        p.mkdir(parents=True, exist_ok=True)
        os.utime(p, (time.time() - 2 * 86400, time.time() - 2 * 86400))
    with db.transaction(conn):
        conn.execute(
            "INSERT INTO junk_candidate (series_key, kind, key, reason, folder, created_at) "
            "VALUES ('S', 'page', 'k1|1.0', 'r', 'legacy-cand-1', %s)",
            (DECIDED_EARLY,),
        )
        conn.execute(
            "INSERT INTO junk_decision (series_key, kind, key, verdict, decider, decided_at, images) "
            "VALUES ('S', 'page', 'k2|1.0', 'junk', 'human', %s, 'legacy-dec-1')",
            (DECIDED_EARLY,),
        )
    question_store.cleanup(cfg, conn)
    assert cand_dir.exists(), "open legacy candidate folder survives question_store sweep"
    assert dec_dir.exists(), "legacy decision images folder survives question_store sweep"


@budget(load="fs")
def test_render_page_context_washes_removed_ranges_and_refuses_unknown_page(tmp_path):
    """`render_page_context` washes removed rows grey and raises `ValueError` for missing page."""
    p0 = tmp_path / "p0.png"
    bright = Image.new("RGB", (200, 400), (255, 0, 0))
    bright.save(p0, "PNG")
    cv = canvas.Canvas(
        layout="pages",
        width=200,
        height=400,
        pages=(canvas.CanvasPage(page=0, path=p0, w=200, h=400, top=0, th=400),),
        end_zones=canvas.EndZones(first_end=400, last_start=0, first_pages=(0,), last_pages=(0,)),
        split=None,
        page_shape=None,
    )
    removed: list[question_store.QuestionRemovedRange] = [{"start": 0, "end": 100, "label": "d1"}]
    ctx = question_store.render_page_context(cv, 0, page_im=bright, removed=removed)
    top_px = ctx.getpixel((ctx.width // 2, 20))
    bot_px = ctx.getpixel((ctx.width // 2, ctx.height - 20))
    assert top_px != bot_px, f"removed top band should be washed grey relative to live bottom: {top_px} vs {bot_px}"
    # Calling wash_canvas_ranges must not mutate the input image and must merge overlapping ranges (single wash).
    original = Image.new("RGB", (200, 400), (255, 0, 0))
    ov: list[question_store.QuestionRemovedRange] = [
        {"start": 0, "end": 120, "label": "d1"},
        {"start": 60, "end": 180, "label": "d2"},
    ]
    washed_once = question_store.wash_canvas_ranges(original, cv.pages[0], ov)
    assert original.getpixel((100, 90)) == (255, 0, 0), "wash_canvas_ranges must not mutate input image"
    assert washed_once.getpixel((100, 90)) == washed_once.getpixel((100, 30)), (
        "overlapping removed ranges must merge before washing so overlap is washed only once"
    )
    with pytest.raises(ValueError, match="page 99 not in canvas"):
        question_store.render_page_context(cv, 99)


@budget(load="db")
def test_state_reset_keeps_question_decision_images_and_spares_reserved_dirs(site):
    """`state.reset` moves `decision.images` into `decided/` and preserves both `decided/` and `infill-audit/`."""
    cfg, conn = site
    _make_folder(cfg, "q-decided-1")
    _make_folder(cfg, "q-temp-1")
    root = config.abs_path(cfg["paths"]["candidates"])
    audit_file = root / question_store.INFILL_AUDIT / "ch-9" / "audit.png"
    audit_file.parent.mkdir(parents=True, exist_ok=True)
    audit_file.write_bytes(b"png")
    _insert_decision(
        conn,
        decision_store.DecisionWrite(
            series_key="S",
            nature="junk",
            determiner="human",
            decided_at=DECIDED_EARLY,
            keys=(decision_store.KeySpec("signature", _noise_sig(21)),),
            images="q-decided-1",
        ),
    )
    state.reset(cfg, conn)
    assert (root / question_store.DECIDED / "q-decided-1" / "unit.png").is_file()
    assert audit_file.is_file(), "infill-audit/ survives state.reset"
    assert not (root / "q-temp-1").exists(), "non-reserved candidate folders are removed"
