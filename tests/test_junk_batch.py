"""Series batching, several ids, labels and group sheets of a junk review (SPEC "Junk decisions", review).

Questions are rows made open by a junk chapter waiting on them via `scan.questions`; their images are small PNGs.
"""

import json
import os
import subprocess
from contextlib import closing

import numpy as np
import pytest
from PIL import Image

from manga_pipeline import cli, config, db, errors, images
from manga_pipeline.junk import decision_store, groups, marks, question_store, review, review_run

from tests.builders import add_chapter, add_series, adopted, config_file, one, present
from tests.timing import budget

AT = "2026-01-01T00:00:00+00:00"
FAR = (
    0x0F0F0F0F0F0F0F0F,
    0xF0F0F0F0F0F0F0F0,
    0x00FF00FF00FF00FF,
    0xFF00FF00FF00FF00,
    0x3333333333333333,
)  # >= 32 bits apart


def key(tile, aspect=0.7):
    """Return a 1-tile signature text: tiles 1 bit apart are near, 2 of FAR are not."""
    return f"{tile:016x}|{aspect}"


@pytest.fixture
def site(tmp_path):
    cfg = adopted(tmp_path)
    with closing(db.connect(cfg)) as conn:
        yield cfg, conn


class Series:
    """A series with 1 junk chapter that waits on every question added to it."""

    def __init__(self, cfg, conn, name):
        """Add the series, its chapter at junk waiting on junk_decision, and the chapter's scan row."""
        self.cfg, self.conn, self.name = cfg, conn, name
        self.series_id = add_series(conn, name)
        self.chapter = add_chapter(conn, self.series_id, "c1", "junk", number=1)
        with db.transaction(conn):
            conn.execute("UPDATE series SET rules_key = %s WHERE id = %s", (name, self.series_id))
            conn.execute(
                "UPDATE chapter SET status = 'waiting', waiting_on = 'junk_decision' WHERE id = %s", (self.chapter,)
            )
            conn.execute(
                """INSERT INTO scan (chapter_id, series_id, series_key, layout, content_digest,
                    segment_version, document, questions, scanned_at)
                VALUES (%s, %s, %s, 'strip', 'd', 1, '{}', '[]', %s)""",
                (self.chapter, self.series_id, self.name, AT),
            )

    def question(self, tile, unit_kind="block", size=(200, 100), *, block=None, wording=None):
        """Add an open question of this series with images; return its id.

        `block` is the sole block of the page asked about, `wording` its text key and height.
        """
        k = key(tile)
        folder_name = f"{self.name}-{unit_kind}-{tile:x}"
        extra = [] if block is None else [["signature", key(block), None]]
        if wording is not None:
            extra.append(["wording", *wording])
        meta = json.dumps({"unit_kind": unit_kind, "extra_keys": extra})
        with db.transaction(self.conn):
            qid = one(
                self.conn,
                """INSERT INTO question (series_key, key_kind, key_value, reasons, folder, created_at, meta)
                VALUES (%s, 'signature', %s, '["recurs"]', %s, %s, %s) RETURNING id""",
                (self.name, k, folder_name, AT, meta),
            )
            self.conn.execute(
                """UPDATE scan SET questions = (questions::jsonb || to_jsonb(%s::bigint))::text
                WHERE chapter_id = %s""",
                (qid, self.chapter),
            )
        dest = question_store.folder(self.cfg, folder_name)
        dest.mkdir(parents=True, exist_ok=True)
        im = Image.new("RGB", size, "gray")
        im.save(dest / "unit.png")
        im.save(dest / "context.png")
        info = {
            "series": self.name,
            "unit_kind": unit_kind,
            "reasons": ["recurs"],
            "text": "",
            "chapters": 1,
            "position": {"chapter": self.chapter, "page": 0, "rows": [0, 10], "box": None},
        }
        (dest / "info.json").write_text(json.dumps(info), encoding="utf-8")
        return qid


def listed(cfg, conn, review_id="r1"):
    return [r.id for r in review.listing(conn, cfg, review_id)]


def decisions(conn):
    return conn.execute(
        """SELECT d.series_key, dk.key_value, d.nature, d.determiner, d.subject, d.origin, d.command
        FROM decision d
        JOIN decision_key dk ON dk.decision_id = d.id
        ORDER BY d.id"""
    ).fetchall()


def with_batch(cfg: config.Config, n: int) -> config.Config:
    return {**cfg, "junk": {**cfg["junk"], "review_batch": n}}


@budget(load="db")
def test_listing_takes_whole_series_until_the_batch(site):
    cfg, conn = site
    a, b, c = Series(cfg, conn, "A"), Series(cfg, conn, "B"), Series(cfg, conn, "C")
    ids_a = [a.question(0x0F0F_1000 + i) for i in range(2)]
    ids_b = [b.question(0x0F0F_2000 + i) for i in range(3)]
    [c.question(0x0F0F_3000 + i) for i in range(2)]
    assert listed(with_batch(cfg, 5), conn) == ids_a + ids_b, "whole series, in order, until the batch is full; C waits"


@budget(load="db")
def test_listing_skips_a_series_that_does_not_fit_and_goes_on(site):
    cfg, conn = site
    a, b, c = Series(cfg, conn, "A"), Series(cfg, conn, "B"), Series(cfg, conn, "C")
    ids_a = [a.question(0x0F0F_1000 + i) for i in range(2)]
    [b.question(0x0F0F_2000 + i) for i in range(3)]
    ids_c = [c.question(0x0F0F_3000 + i) for i in range(2)]
    assert listed(with_batch(cfg, 4), conn) == ids_a + ids_c, "B (3) does not fit the room left (2): C (2) does"


@budget(load="db")
def test_a_series_larger_than_the_batch_is_cut_at_the_batch(site):
    cfg, conn = site
    a, b = Series(cfg, conn, "A"), Series(cfg, conn, "B")
    ids_a = [a.question(FAR[0])]
    ids_b = [b.question(0x0F0F_2000 + i) for i in range(5)]
    assert listed(with_batch(cfg, 3), conn) == ids_a + ids_b[:2], "a series over the batch fills the room left"


@budget(load="db")
def test_decide_of_several_ids_writes_the_rows_the_same_ids_decided_alone_write(tmp_path):
    rows = []
    for n, together in enumerate((True, False)):
        cfg = adopted(tmp_path / str(n))
        with closing(db.connect(cfg)) as conn:
            s = Series(cfg, conn, "A")
            ids = [s.question(FAR[0]), s.question(FAR[1])]
            if together:
                review.decide(conn, ids, "junk", None, AT)
            else:
                for i in ids:
                    review.decide(conn, [i], "junk", None, AT)
            rows.append([tuple(r) for r in decisions(conn)])
    assert rows[0] == rows[1], "1 decide of 2 ids writes what 2 decides of 1 id write"
    assert len(rows[0]) == 2, "a row per question"


@budget(load="db")
def test_decide_of_several_ids_refuses_all_and_writes_nothing_when_one_is_not_open(site):
    cfg, conn = site
    s = Series(cfg, conn, "A")
    good = s.question(FAR[0])
    with pytest.raises(errors.Refused, match="999"):
        review.decide(conn, [good, 999], "junk", None, AT)
    assert decisions(conn) == [], "nothing is written when 1 id is refused"


@budget(load="db")
def test_inside_a_review_decide_refuses_all_when_one_id_was_not_listed_by_it(site):
    cfg, conn = site
    a = Series(cfg, conn, "A")
    first = a.question(FAR[0])
    listed(with_batch(cfg, 1), conn)
    second = a.question(FAR[1])
    with pytest.raises(errors.Refused, match="not listed by this review"):
        review.decide(conn, [first, second], "content", "r1", AT)
    assert decisions(conn) == [], "nothing is written"


@budget(load="db")
def test_decide_refuses_a_question_named_twice(site):
    cfg, conn = site
    qid = Series(cfg, conn, "A").question(FAR[0])
    with pytest.raises(errors.Refused, match="twice"):
        review.decide(conn, [qid, qid], "junk", None, AT)


@budget(load="db")
def test_unsure_on_several_ids_marks_each(site):
    cfg, conn = site
    s = Series(cfg, conn, "A")
    ids = [s.question(FAR[0]), s.question(FAR[1])]
    review.decide(conn, ids, "unsure", None, AT)
    flags = conn.execute("SELECT unsure FROM question ORDER BY id").fetchall()
    assert [f[0] for f in flags] == [True, True], "every id is marked unsure"
    assert decisions(conn) == [], "unsure writes no decision"


@budget(load="db")
@pytest.mark.parametrize("review_id", ["r1", None], ids=["Claude", "a person"])
@pytest.mark.parametrize("flip", [0, 1], ids=["the same block", "a near block"])
def test_content_on_a_page_leaves_its_blocks_contains_junk_in_force(site, review_id, flip):
    cfg, conn = site
    a = Series(cfg, conn, "A")
    review.decide(conn, [a.question(FAR[2])], "contains junk", None, AT)
    text = "read this at the site"
    page = a.question(FAR[0], unit_kind="leaf", block=FAR[2] ^ flip, wording=(text, 1500))
    listed(cfg, conn)
    review.decide(conn, [page], "content", review_id, AT)
    now = decision_store.Decisions(conn, "A")
    for tile in (FAR[2], FAR[2] ^ 1):
        hit = present(now.decide_unit("block", sig=images.sig_from_str(key(tile)), wording=text, unit_height=1400))
        assert (hit.row.nature, hit.row.determiner) == ("contains junk", "human")
    hit = present(now.decide_unit("leaf", sig=images.sig_from_str(key(FAR[0]))))
    assert hit.row.nature == "content"


def _batch(*pairs):
    return [review.BatchItem(qid, verdict) for qid, verdict in pairs]


@budget(load="db")
def test_a_batch_conflicts_with_its_own_answers_only(site):
    """An older `contains junk` on a page's block refuses no batch; 2 answers of the batch on 1 block do."""
    cfg, conn = site
    a = Series(cfg, conn, "A")
    marked = a.question(FAR[2])
    review.decide(conn, [marked], "contains junk", None, AT)
    page = a.question(FAR[0], unit_kind="leaf", block=FAR[2])
    other = a.question(FAR[1])
    listed(cfg, conn)
    written = review.decide_batch(conn, _batch((page, "content"), (other, "junk")), "r1", AT)
    assert len(written) == 2, "both answers are recorded"
    p1 = a.question(FAR[3], unit_kind="leaf", block=FAR[4])
    p2 = a.question(FAR[3] ^ 0xFFFF, unit_kind="leaf", block=FAR[4])
    listed(cfg, conn, "r2")
    before = [tuple(r) for r in decisions(conn)]
    with pytest.raises(errors.Refused, match="another verdict in this batch"):
        review.decide_batch(conn, _batch((p1, "content"), (p2, "junk")), "r2", AT)
    assert [tuple(r) for r in decisions(conn)] == before, "nothing is written"


@budget(load="db")
def test_decide_of_a_covered_question_names_the_covering_row(site):
    cfg, conn = site
    a = Series(cfg, conn, "A")
    first = a.question(FAR[0])
    review.decide(conn, [first], "junk", None, AT)
    row = one(conn, "SELECT id FROM decision")
    with pytest.raises(errors.Refused, match=f"closed at|decision {row}"):
        review.get_open(conn, first, None)


def _spot(seed, shade=0):
    """Return a spot template's key; `shade` changes its colour too little to make it another spot."""
    rgb = np.zeros((10, 10, 3), dtype=np.uint8)
    rgb[2:8, 2:8] = (seed * 90 + shade, 0, 200)
    mask = np.zeros((10, 10), dtype=bool)
    mask[1:9, 2:8] = True
    return marks.Template(rgb, mask).key_text()


@budget(load="db")
def test_a_spot_question_is_covered_by_its_content_decision_before_its_junk_one(site):
    cfg, conn = site
    a = Series(cfg, conn, "A")
    qid = a.question(FAR[0], unit_kind="spot")
    meta = {"unit_kind": "spot", "found_by": "spot", "spot_reps": [_spot(0), _spot(2)]}
    with db.transaction(conn):
        conn.execute(
            "UPDATE question SET key_kind = 'template', key_value = %s, meta = %s WHERE id = %s",
            (_spot(0), json.dumps(meta), qid),
        )
        ids = [
            decision_store.upsert(
                conn,
                decision_store.DecisionWrite(
                    "A", nature, "human", AT, (decision_store.KeySpec("template", key_),), found_by="spot"
                ),
            ).decision_id
            for nature, key_ in (("junk", _spot(0)), ("content", _spot(2, shade=1)))
        ]
    with pytest.raises(errors.Refused, match=rf"decision {ids[1]} \(content\)"):
        review.get_open(conn, qid, None)


@budget(load="db")
def test_near_questions_of_1_unit_kind_form_a_group_with_sheets_within_the_bounds(site):
    cfg, conn = site
    a = Series(cfg, conn, "A")
    tall = [a.question(FAR[0] ^ (1 << i), size=(800, 4000)) for i in range(6)]
    wide = [a.question(FAR[4] ^ (1 << i), size=(1000, 200)) for i in range(5)]
    alone = a.question(FAR[2])
    rows = review.listing(conn, cfg, "r1")
    near = groups.near_groups(rows)
    assert [[r.id for r in g] for g in near] == [tall, wide], "2 groups of near blocks; the far one in none"
    written = groups.write_sheets(cfg, "r1", [(f"group-{n}", g, "unit.png") for n, g in enumerate(near, 1)])
    assert [len(members) for members, _ in written] == [6, 5], "every member is on its group's sheets"
    assert [len(s) for _, s in written] == [2, 1], "each group writes the expected sheet count"
    for _, sheets in written:
        for sheet in sheets:
            with Image.open(sheet) as im:
                assert max(im.size) <= groups.SHEET_LONG_EDGE, "no sheet passes the long-edge bound"
                assert im.width * im.height <= groups.SHEET_PIXELS, "no sheet passes the pixel bound"
    assert alone not in {r.id for g in near for r in g}, "the far question is ungrouped"


@budget(load="pure")
def test_template_and_wording_questions_are_never_grouped():
    rows = [
        question_store.QuestionRow(
            id=i,
            series_key="A",
            key_kind=kind,
            key_value="x",
            unsure=False,
            offered=False,
            reasons=("recurs",),
            folder=f"f{i}",
            closed_at=None,
            reviews=0,
            review_id=None,
            review_open=0,
            meta=question_store.QuestionMeta(unit_kind="spot" if kind == "template" else "block"),
        )
        for i, kind in enumerate(("template", "template", "wording", "wording"))
    ]
    assert groups.near_groups(rows) == [], "non-signature questions are never grouped"


@budget(load="db")
def test_questions_of_2_series_or_2_unit_kinds_are_never_grouped(site):
    cfg, conn = site
    a, b = Series(cfg, conn, "A"), Series(cfg, conn, "B")
    a.question(FAR[0], unit_kind="block")
    a.question(FAR[0] ^ 1, unit_kind="leaf")
    b.question(FAR[0] ^ 3, unit_kind="block")
    assert groups.near_groups(review.listing(conn, cfg, "r1")) == [], "groups stay within 1 series and 1 unit_kind"


@budget(load="db")
def test_a_review_lists_once(site):
    cfg, conn = site
    x = Series(cfg, conn, "X")
    ids = [x.question(f) for f in FAR]
    small = with_batch(cfg, 3)
    first = [r.id for r in review.listing(conn, small, "r1")]
    assert first == ids[:3], "a series over the batch is cut to it"
    review.decide(conn, [first[0]], "content", "r1", AT)
    again = [r.id for r in review.listing(conn, small, "r1")]
    assert again == first[1:], "a second list returns what the review listed and is still open, and nothing new"
    assert one(conn, "SELECT count(*) FROM question WHERE review_id = 'r1'") == 3, "nothing new is marked"


@budget(load="db")
def test_show_of_several_ids_prints_each(site, tmp_path, capsys):
    cfg, conn = site
    s = Series(cfg, conn, "A")
    ids = [s.question(FAR[0]), s.question(FAR[1])]
    path = str(config_file(tmp_path, cfg))
    assert cli.main(["--config", path, "junk", "show", *map(str, ids)]) == 0
    out = capsys.readouterr().out
    assert all(f"question {i}:" in out for i in ids), f"each question is shown: {out}"


@budget(load="db")
def test_list_inside_a_review_prints_the_groups_and_their_sheets(site, tmp_path, capsys, monkeypatch):
    cfg, conn = site
    a = Series(cfg, conn, "A")
    ids = [a.question(FAR[0]), a.question(FAR[0] ^ 1)]
    path = str(config_file(tmp_path, cfg))
    monkeypatch.setenv(review.REVIEW_ID_VARIABLE, "r1")
    assert cli.main(["--config", path, "junk", "list"]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert lines[-1].startswith(f"group 1\tids {ids[0]},{ids[1]}\t"), "a line per group names its ids and sheets"
    assert lines[-1].endswith(".png"), "the group line ends with its sheets"
    assert all("\tgroup 1\t" in line for line in lines[:2]), "each member's line names its group"


def queries_of_open_rows(conn, monkeypatch):
    """Return how many statements question_store.open_rows runs on conn."""
    calls = []
    execute = conn.execute

    def counted(*args, **kwargs):
        calls.append(args[0])
        return execute(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(conn, "execute", counted)
        question_store.open_rows(conn)
    return len(calls)


@budget(load="db", seconds=5)
def test_open_rows_issues_the_same_number_of_queries_for_3_and_30_questions_in_3_and_30_series(tmp_path, monkeypatch):
    counts = []
    for n in (3, 30):
        cfg = adopted(tmp_path / str(n))
        with closing(db.connect(cfg)) as conn:
            for i in range(n):
                Series(cfg, conn, f"S{i}").question(FAR[i % len(FAR)])
            assert len(question_store.open_rows(conn)) == n, "every question is open"
            counts.append(queries_of_open_rows(conn, monkeypatch))
    assert counts[0] == counts[1], f"open_rows runs a fixed number of queries: {counts}"


@budget(load="db")
def test_a_decision_made_from_a_question_names_its_images(site):
    cfg, conn = site
    qid = Series(cfg, conn, "A").question(FAR[0])
    review.decide(conn, [qid], "junk", None, AT)
    folder = one(conn, "SELECT folder FROM question WHERE id = %s", (qid,))
    assert one(conn, "SELECT images FROM decision") == folder, "the decision keeps the question's images"


@budget(load="db")
def test_decide_batch_records_mixed_verdicts_and_labels_across_series_in_one_transaction(site):
    """review.decide_batch writes junk, content, contains junk and unsure with labels across series atomically."""
    cfg, conn = site
    c1 = Series(cfg, conn, "A").question(FAR[0])
    c2 = Series(cfg, conn, "B").question(FAR[1])
    c3 = Series(cfg, conn, "B").question(FAR[2])
    c4 = Series(cfg, conn, "B").question(FAR[3])
    review.listing(conn, cfg, "r1")
    subj = decision_store.JUNK_SUBJECTS[0]
    orig = decision_store.ORIGINS[0]
    items = [
        review.BatchItem(c1, "junk", subj, orig),
        review.BatchItem(c2, "content", None, None),
        review.BatchItem(c3, "contains junk", None, None),
        review.BatchItem(c4, "unsure", None, None),
    ]
    written = review.decide_batch(conn, items, "r1", AT)
    assert len(written) == 3, written
    rows = {r["command"]: (r["nature"], r["subject"], r["origin"]) for r in decisions(conn)}
    assert rows == {
        f"question {c1}": ("junk", subj, orig),
        f"question {c2}": ("content", None, None),
        f"question {c3}": ("contains junk", None, None),
    }, rows
    assert one(conn, "SELECT unsure FROM question WHERE id = %s", (c4,)) is True


@budget(load="db")
def test_decide_batch_tags_validation_and_split_open(site):
    """BatchItem.tags validates feedback tags (refused on unsure / non-feedback) and split_open separates closed."""
    cfg, conn = site
    c1 = Series(cfg, conn, "A").question(FAR[0])
    c2 = Series(cfg, conn, "A").question(FAR[1])
    c3 = Series(cfg, conn, "A").question(FAR[2])
    review.listing(conn, cfg, "r1")

    for bad_item in (
        review.BatchItem(c1, "unsure", tags=("hard",)),
        review.BatchItem(c1, "junk", tags=("reviewed",)),
        review.BatchItem(c1, "junk", tags=("no-train",)),
        review.BatchItem(c1, "junk", tags=("bogus",)),
    ):
        with pytest.raises(errors.Refused):
            review.decide_batch(conn, [bad_item], "r1", AT)
    assert one(conn, "SELECT count(*) FROM decision") == 0

    written = review.decide_batch(conn, [review.BatchItem(c1, "junk", tags=("hard", "bad-text"))], "r1", AT)
    d1 = decision_store.get(conn, written[0])
    assert d1 is not None
    assert d1.tags == ("bad-text", "hard")

    opened, refused, _idx = review.split_open(conn, [c1, c2, 999999], "r1")
    assert [r.id for r in opened] == [c2]
    assert set(refused) == {c1, 999999}
    assert "not open" in refused[c1]
    assert "no such question" in refused[999999]
    with pytest.raises(errors.Refused, match="named twice"):
        review.split_open(conn, [c2, c2], "r1")
    assert c3 > 0


@budget(load="db")
def test_decide_batch_is_atomic_and_refuses_duplicates_and_bad_tokens(site):
    """Duplicate IDs, closed IDs or bad tokens refuse the entire batch with nothing written."""
    cfg, conn = site
    c1 = Series(cfg, conn, "A").question(FAR[0])
    review.listing(conn, cfg, "r1")
    with pytest.raises(errors.Refused, match="named twice"):
        review.decide_batch(conn, [review.BatchItem(c1, "junk"), review.BatchItem(c1, "content")], "r1", AT)
    with pytest.raises(errors.Refused, match="no such question"):
        review.decide_batch(conn, [review.BatchItem(c1, "junk"), review.BatchItem(999999, "content")], "r1", AT)
    for bad in ("notanid:junk", "1:bogus", "1:unsure:credits"):
        with pytest.raises(errors.Refused):
            review.parse_batch_item(bad)
    subj0, orig0 = decision_store.JUNK_SUBJECTS[0], decision_store.ORIGINS[0]
    parsed = review.parse_batch_item(f"{c1}:contains-junk:{subj0}:{orig0}")
    assert parsed == review.BatchItem(c1, "contains junk", subj0, orig0)
    assert one(conn, "SELECT count(*) FROM decision") == 0, "nothing written on refusal"


@budget(load="db")
def test_decide_batch_refuses_conflicting_verdicts_on_matching_questions(site):
    """Conflicting verdicts on 2 matching open questions in 1 --batch roll back atomically."""
    cfg, conn = site
    a = Series(cfg, conn, "A")
    c1 = a.question(FAR[0], unit_kind="block")
    c2 = a.question(FAR[0] ^ 1, unit_kind="block")
    review.listing(conn, cfg, "r1")
    with pytest.raises(errors.Refused, match="conflicts with another verdict"):
        review.decide_batch(conn, [review.BatchItem(c1, "junk"), review.BatchItem(c2, "content")], "r1", AT)
    assert one(conn, "SELECT count(*) FROM decision") == 0, "entire batch rolled back"


@budget(load="db")
def test_decide_batch_allows_content_and_unsure_when_two_other_series_in_batch_get_junk(site):
    """2 series getting junk in 1 --batch do not block a 3rd series' content or unsure on a matching key."""
    cfg, conn = site
    c1 = Series(cfg, conn, "A").question(FAR[0])
    c2 = Series(cfg, conn, "B").question(FAR[0])
    c3 = Series(cfg, conn, "C").question(FAR[0])
    c4 = Series(cfg, conn, "D").question(FAR[0])
    review.listing(conn, cfg, "r1")
    items = [
        review.BatchItem(c1, "junk"),
        review.BatchItem(c2, "junk"),
        review.BatchItem(c3, "content"),
        review.BatchItem(c4, "unsure"),
    ]
    assert len(review.decide_batch(conn, items, "r1", AT)) == 3
    got = dict(conn.execute("SELECT series_key, nature FROM decision ORDER BY id").fetchall())
    assert got == {"A": "junk", "B": "junk", "C": "content"}
    assert one(conn, "SELECT unsure FROM question WHERE id = %s", (c4,)) is True


@budget(load="db")
def test_cli_decide_with_subject_origin_and_batch(site, tmp_path):
    cfg, conn = site
    a = Series(cfg, conn, "A")
    q1 = a.question(FAR[0])
    q2 = a.question(FAR[1])
    subj = decision_store.JUNK_SUBJECTS[0]
    orig = decision_store.ORIGINS[0]
    cfg_path = str(config_file(tmp_path, cfg))
    assert cli.main(["--config", cfg_path, "junk", "decide", str(q1), "junk", "--subject", subj, "--origin", orig]) == 0
    assert cli.main(["--config", cfg_path, "junk", "decide", "--batch", f"{q2}:contains-junk"]) == 0
    got = {r["command"]: (r["nature"], r["subject"], r["origin"]) for r in decisions(conn)}
    assert got == {f"question {q1}": ("junk", subj, orig), f"question {q2}": ("contains junk", None, None)}


@budget(load="pure")
def test_near_groups_skips_unrelated_between_matches_and_enforces_group_aspect():
    """Checks near_groups continues past unrelated rows and enforces GROUP_ASPECT (0.10)."""

    def qrow(qid, s, tile, aspect):
        return question_store.QuestionRow(
            id=qid,
            series_key=s,
            key_kind="signature",
            key_value=key(tile, aspect=aspect),
            unsure=False,
            offered=False,
            reasons=("recurs",),
            folder=f"f{qid}",
            closed_at=None,
            reviews=0,
            review_id=None,
            review_open=0,
            meta=question_store.QuestionMeta(unit_kind="block"),
        )

    rows = [
        qrow(1, "A", FAR[0], 1.0),
        qrow(2, "B", FAR[0], 1.0),
        qrow(3, "A", FAR[0], 1.0),
        qrow(4, "A", FAR[0], 1.12),
    ]
    assert [[r.id for r in g] for g in groups.near_groups(rows)] == [[1, 3]]


@budget(load="fs")
def test_tile_sheets_layout_scaling_pagination_and_remove_all(tmp_path):
    """Verifies tile_sheets scaling, white canvas, paste/label placement, exact page-break math, and remove_all."""
    colors = [
        (0, 0, 200),
        (0, 200, 0),
        (0, 200, 200),
        (200, 0, 200),
        (100, 100, 0),
        (0, 100, 100),
        (100, 0, 100),
        (50, 150, 50),
        (20, 20, 180),
        (180, 180, 20),
        (20, 180, 20),
        (180, 20, 180),
    ]
    items = [(Image.new("RGB", (60, 40), c), f"id {i}") for i, c in enumerate(colors)]
    dest = tmp_path / "nested" / "sheets"
    written = groups.tile_sheets(items, dest, "grp")
    assert [p.name for p in written] == ["grp-1.png"]
    cell_w = groups.SHEET_LONG_EDGE // groups.PER_ROW
    row_h = 40 + groups.LABEL_PX
    with Image.open(written[0]) as im:
        assert im.size == (groups.PER_ROW * cell_w, 3 * row_h)
        assert im.getpixel((65, 5)) == (255, 255, 255)
        assert im.getpixel((0, 0)) == colors[0]
        assert im.getpixel((cell_w, 0)) == colors[1]
        assert im.getpixel((0, row_h)) == colors[4]
        assert im.getpixel((0, 2 * row_h)) == colors[8]
        raw = im.crop((4, 44, 50, row_h)).tobytes()
        assert any(raw[i] > 150 and raw[i + 1] < 80 and raw[i + 2] < 80 for i in range(0, len(raw), 3))

    wide = groups.tile_sheets([(Image.new("RGB", (800, 100), (0, 0, 255)), "wide")], tmp_path / "w", "w")
    with Image.open(wide[0]) as im:
        assert im.size == (cell_w, round(100 * (cell_w / 800)) + groups.LABEL_PX)

    exact = [(Image.new("RGB", (100, 339), (10, 20, 30)), "a")] * 4 + [
        (Image.new("RGB", (100, 338), (30, 20, 10)), "b")
    ] * 4
    assert [p.name for p in groups.tile_sheets(exact, tmp_path / "eq", "eq")] == ["eq-1.png"]
    split = [(Image.new("RGB", (100, 216), (10, 20, 30)), f"i{i}") for i in range(16)]
    assert [p.name for p in groups.tile_sheets(split, tmp_path / "sp", "sp")] == ["sp-1.png", "sp-2.png"]

    cfg = adopted(tmp_path / "site")
    cands = config.abs_path(cfg["paths"]["candidates"])
    rev = cands / f"{groups.FOLDER_PREFIX}old"
    keep = cands / "keep-me"
    rev.mkdir(parents=True)
    keep.mkdir(parents=True)
    (rev / "a.png").write_bytes(b"x")
    (keep / "b.png").write_bytes(b"y")
    groups.remove_all(cfg)
    assert not rev.exists()
    assert (keep / "b.png").exists()


class Claude:
    """A stand-in for claude -p: counts its starts and ends each with an ok result."""

    def __init__(self, tmp_path, monkeypatch):
        """Make an executable junk.claude_path names and route review_run's subprocess.run here."""
        self.exe = tmp_path / ("claude.cmd" if os.name == "nt" else "claude")
        self.exe.write_text("", encoding="utf-8")
        self.exe.chmod(0o755)
        self.starts = 0
        monkeypatch.setattr(review_run, "_run_claude", self.run)

    def run(self, *_a, **kw):
        """Count a start; write 1 ok result line to Claude's stdout file."""
        self.starts += 1
        kw["stdout"].write(b'{"type":"result","is_error":false,"subtype":"success","num_turns":1,"duration_ms":1000}\n')
        return subprocess.CompletedProcess(["claude"], 0)


def gated(cfg: config.Config, claude: Claude, review_min: int, batch: int = 20) -> config.Config:
    return {
        **cfg,
        "junk": {
            **cfg["junk"],
            "claude_path": str(claude.exe),
            "review_batch": batch,
            "review_min": review_min,
            "review_max_wait_minutes": 60,
        },
    }


def made_now(conn, *ids):
    """Stamp the questions (all when none named) as created now: under the maximum wait."""
    with db.transaction(conn):
        conn.execute("UPDATE question SET created_at = %s WHERE %s OR id = ANY(%s)", (db.now(conn), not ids, list(ids)))


def review_meta(conn):
    return dict(conn.execute("SELECT key, value FROM meta WHERE key LIKE 'junk-review.%'").fetchall())


@budget(load="db")
def test_fewer_new_questions_than_review_min_start_no_claude(site, tmp_path, monkeypatch):
    cfg, conn = site
    a = Series(cfg, conn, "A")
    [a.question(0x0F0F_1000 + i) for i in range(2)]
    made_now(conn)
    claude = Claude(tmp_path, monkeypatch)
    review_run.run(gated(cfg, claude, 3), conn)
    assert claude.starts == 0, "2 new questions under junk.review_min 3: Claude is not started"
    meta = review_meta(conn)
    assert meta["junk-review.last_result"] == "ok: 2 question(s) waiting, under junk.review_min 3", meta
    assert "junk-review.last_success" in meta, "holding under the minimum is a success"
    assert "junk-review.first_start" not in meta, "as nothing to review, it clears the first start"
    rows = conn.execute("SELECT reviews, review_open FROM question").fetchall()
    assert [tuple(r) for r in rows] == [(0, 0), (0, 0)], "a held review counts no review and leaves none open"


@budget(load="db")
def test_exactly_review_min_new_questions_start_a_review(site, tmp_path, monkeypatch):
    cfg, conn = site
    a = Series(cfg, conn, "A")
    [a.question(0x0F0F_1000 + i) for i in range(3)]
    made_now(conn)
    claude = Claude(tmp_path, monkeypatch)
    review_run.run(gated(cfg, claude, 3), conn)
    assert claude.starts == 1, "3 new questions reach junk.review_min 3: the review runs at once"


@budget(load="db")
def test_the_minimum_counts_every_reviewable_question_not_the_packed_listing(site, tmp_path, monkeypatch):
    cfg, conn = site
    a, b = Series(cfg, conn, "A"), Series(cfg, conn, "B")
    [a.question(0x0F0F_1000 + i) for i in range(2)]
    [b.question(0x0F0F_2000 + i) for i in range(2)]
    made_now(conn)
    claude = Claude(tmp_path, monkeypatch)
    run_cfg = gated(cfg, claude, 3, batch=3)
    assert len(review.listable(conn, run_cfg)) == 2, "B (2) does not fit the room left (1): 2 are listed"
    review_run.run(run_cfg, conn)
    assert claude.starts == 1, "4 reviewable reach junk.review_min 3 though only 2 fit the batch: the review runs"


@budget(load="db")
def test_unsure_and_stuck_questions_do_not_count_toward_the_minimum(site, tmp_path, monkeypatch):
    cfg, conn = site
    a = Series(cfg, conn, "A")
    ids = [a.question(0x0F0F_1000 + i) for i in range(4)]
    made_now(conn)
    with db.transaction(conn):
        conn.execute("UPDATE question SET unsure = TRUE WHERE id = %s", (ids[2],))
        conn.execute("UPDATE question SET reviews = %s WHERE id = %s", (cfg["junk"]["review_limit"], ids[3]))
    claude = Claude(tmp_path, monkeypatch)
    review_run.run(gated(cfg, claude, 3), conn)
    assert claude.starts == 0, "2 open + 1 unsure + 1 stuck is 2 reviewable, under junk.review_min 3"
    assert review_meta(conn)["junk-review.last_result"] == "ok: 2 question(s) waiting, under junk.review_min 3"


@budget(load="db")
def test_the_oldest_question_past_the_max_wait_starts_a_review_under_the_minimum(site, tmp_path, monkeypatch):
    cfg, conn = site
    a = Series(cfg, conn, "A")
    old, new = a.question(0x0F0F_1000), a.question(0x0F0F_1001)
    made_now(conn, new)
    with db.transaction(conn):
        conn.execute("UPDATE question SET reviews = 1 WHERE id = %s", (old,))
    assert [r.id for r in review.listable(conn, cfg)] == [new, old], "the oldest is not the first row"
    claude = Claude(tmp_path, monkeypatch)
    review_run.run(gated(cfg, claude, 3), conn)
    assert claude.starts == 1, "the oldest reviewable question waited junk.review_max_wait_minutes: the review runs"


@budget(load="db")
def test_no_reviewable_question_under_a_minimum_is_nothing_to_review(site, tmp_path, monkeypatch):
    cfg, conn = site
    claude = Claude(tmp_path, monkeypatch)
    review_run.run(gated(cfg, claude, 3), conn)
    assert claude.starts == 0
    assert review_meta(conn)["junk-review.last_result"] == "ok: nothing to review"


@budget(load="db")
def test_review_min_0_starts_a_review_for_1_new_question(site, tmp_path, monkeypatch):
    cfg, conn = site
    Series(cfg, conn, "A").question(0x0F0F_1000)
    made_now(conn)
    claude = Claude(tmp_path, monkeypatch)
    review_run.run(gated(cfg, claude, 0), conn)
    assert claude.starts == 1, "junk.review_min 0 sets no minimum"


# --- junk list --unsure


@budget(load="db")
def test_junk_list_unsure_shows_only_open_unsure_questions_with_held_chapters(site, tmp_path, capsys):
    """`junk list --unsure` lists only open unsure questions with held chapters; default and --all stay unchanged."""
    cfg, conn = site
    a = Series(cfg, conn, "A")
    undecided = a.question(FAR[0])
    unsure_qid = a.question(FAR[1])
    stuck_qid = a.question(FAR[2])
    closed_unsure = a.question(FAR[3])
    ch2 = add_chapter(conn, a.series_id, "c2", "junk", number=2)
    with db.transaction(conn):
        conn.execute("UPDATE chapter SET status = 'needs_human', last_error = 'unsure' WHERE id = %s", (ch2,))
        conn.execute(
            "INSERT INTO scan (chapter_id, series_id, series_key, layout, content_digest,"
            " segment_version, document, questions, scanned_at)"
            " VALUES (%s, %s, %s, 'strip', 'd2', 1, '{}', %s, %s)",
            (ch2, a.series_id, a.name, json.dumps([unsure_qid]), AT),
        )
        conn.execute("UPDATE question SET unsure = TRUE WHERE id = ANY(%s)", ([unsure_qid, closed_unsure],))
        conn.execute("UPDATE question SET reviews = %s WHERE id = %s", (cfg["junk"]["review_limit"], stuck_qid))
        closed_key = one(conn, "SELECT key_value FROM question WHERE id = %s", (closed_unsure,))
        decision_store.upsert(
            conn,
            decision_store.DecisionWrite(
                series_key="A",
                nature="content",
                determiner="human",
                decided_at=AT,
                keys=(decision_store.KeySpec("signature", closed_key),),
            ),
        )

    cfg_path = str(config_file(tmp_path, cfg))
    assert cli.main(["--config", cfg_path, "junk", "list", "--unsure"]) == 0
    unsure_lines = capsys.readouterr().out.splitlines()
    assert len(unsure_lines) == 1, f"only the 1 open unsure question is listed: {unsure_lines}"
    fields = unsure_lines[0].split("\t")
    assert fields[:5] == [str(unsure_qid), "A", "block", "chapters 2", f"held {a.chapter},{ch2}"], fields
    assert fields[-2].endswith("unit.png")
    assert fields[-1].endswith("context.png")

    assert cli.main(["--config", cfg_path, "junk", "list"]) == 0
    plain_lines = capsys.readouterr().out.splitlines()
    assert [ln.split("\t")[:4] for ln in plain_lines] == [[str(undecided), "A", "block", "chapters 1"]]
    assert all("held " not in ln for ln in plain_lines)

    assert cli.main(["--config", cfg_path, "junk", "list", "--all"]) == 0
    all_lines = capsys.readouterr().out.splitlines()
    assert {int(ln.split("\t")[0]) for ln in all_lines} == {undecided, unsure_qid, stuck_qid}
    assert all("held " not in ln for ln in all_lines)
    assert all("\treviews " in ln and "\tunsure " in ln for ln in all_lines)


@budget(load="db")
def test_junk_list_unsure_is_refused_inside_review_and_with_all(site, tmp_path):
    """--unsure is refused inside a review and mutually exclusive with --all."""
    cfg, conn = site
    Series(cfg, conn, "A").question(FAR[0])
    with pytest.raises(errors.Refused, match="refused inside a review"):
        review.listing(conn, cfg, "r1", unsure=True)
    with pytest.raises(errors.Refused, match="not both"):
        review.listing(conn, cfg, None, everything=True, unsure=True)
    cfg_path = str(config_file(tmp_path, cfg))
    with pytest.raises(SystemExit) as exc:
        cli.main(["--config", cfg_path, "junk", "list", "--all", "--unsure"])
    assert exc.value.code == 2, "--all and --unsure are mutually exclusive"


@budget(load="db")
def test_human_content_answer_keeps_unrelated_offers_and_decide_batch_normalizes_contains_junk(site):
    """Answering a question `content` leaves unrelated `offer` rows intact; `decide_batch` accepts `'contains-junk'`."""
    cfg, conn = site
    a = Series(cfg, conn, "A")
    q_other = a.question(FAR[0])
    q_cj = a.question(FAR[1])
    with db.transaction(conn):
        conn.execute("UPDATE chapter SET content_digest = 'd' WHERE id = %s", (a.chapter,))
        conn.execute(
            """INSERT INTO offer (chapter_id, page, content_digest, region, offered_at)
            VALUES (%s, 7, 'd', '{"kind": "page"}', %s)""",
            (a.chapter, AT),
        )
    written = review.decide_batch(
        conn,
        [review.BatchItem(q_other, "content"), review.BatchItem(q_cj, "contains-junk")],
        None,
        AT,
    )
    assert len(written) == 2
    assert [tuple(r) for r in conn.execute("SELECT page FROM offer WHERE chapter_id = %s", (a.chapter,))] == [(7,)]
    cj = decision_store.get(conn, written[1])
    assert cj is not None
    assert cj.nature == "contains junk"


@budget(load="db")
def test_decide_decide_batch_and_refusal_read_index_once(site, monkeypatch):
    """Multi-series decide, decide_batch, and get_open refusal bound decision_store.index reads."""
    cfg, conn = site
    sigs_decide = (0x0000_0000_0000_FFFF, 0x0000_0000_FFFF_0000, 0x0000_FFFF_0000_0000)
    sigs_batch = (0xFFFF_0000_0000_0000, 0x00FF_00FF_00FF_00FF, 0xFF00_FF00_FF00_FF00)
    qids_decide = [Series(cfg, conn, f"A{i}").question(sigs_decide[i]) for i in range(3)]
    qids_batch = [Series(cfg, conn, f"B{i}").question(sigs_batch[i]) for i in range(3)]
    mixed_series = Series(cfg, conn, "Mix")
    qids_mixed = [
        mixed_series.question(0x3333_3333_3333_3333),
        mixed_series.question(0xCCCC_CCCC_CCCC_CCCC),
    ]
    listed(cfg, conn)
    covered_qid = Series(cfg, conn, "Cov").question(0x0F0F_F0F0_0F0F_F0F0)
    with db.transaction(conn):
        covered_key = one(conn, "SELECT key_value FROM question WHERE id = %s", (covered_qid,))
        decision_store.upsert(
            conn,
            decision_store.DecisionWrite(
                series_key="Cov",
                nature="content",
                determiner="human",
                decided_at=AT,
                keys=(decision_store.KeySpec("signature", covered_key),),
            ),
        )

    calls = 0
    real_index = decision_store.index

    def counting_index(c):
        nonlocal calls
        calls += 1
        return real_index(c)

    monkeypatch.setattr(decision_store, "index", counting_index)

    review.decide(conn, qids_decide, "content", None, AT)
    assert calls == 1, f"expected 1 index read for multi-series decide, got {calls}"

    calls = 0
    review.decide_batch(
        conn,
        [
            review.BatchItem(qids_batch[0], "content"),
            review.BatchItem(qids_batch[1], "junk"),
            review.BatchItem(qids_batch[2], "content"),
        ],
        None,
        AT,
    )
    assert calls == 1, f"expected 1 index read for non-conflicting multi-series decide_batch, got {calls}"

    calls = 0
    mixed_written = review.decide_batch(
        conn,
        [review.BatchItem(qids_mixed[0], "junk"), review.BatchItem(qids_mixed[1], "content")],
        None,
        AT,
    )
    assert calls == 2, f"expected 2 index reads for same-series mixed-verdict decide_batch, got {calls}"
    mixed_rows = [decision_store.get(conn, did) for did in mixed_written]
    assert [r.nature if r is not None else None for r in mixed_rows] == ["junk", "content"]

    calls = 0
    with pytest.raises(errors.Refused, match="not open"):
        review.get_open(conn, covered_qid, None)
    assert calls == 1, f"expected 1 index read on get_open refusal, got {calls}"


@budget(load="db")
def test_junk_show_reads_index_once(site, tmp_path, capsys, monkeypatch):
    """Multi-id `junk show` under a read-only snapshot builds decision_store.index once."""
    cfg, conn = site
    ser = Series(cfg, conn, "Show")
    q1 = ser.question(FAR[0])
    q2 = ser.question(FAR[1])
    for tile in (FAR[0], FAR[1]):
        info_path = question_store.folder(cfg, f"Show-block-{tile:x}") / "info.json"
        info = json.loads(info_path.read_text(encoding="utf-8"))
        info.update(removed=[], cited=[])
        info_path.write_text(json.dumps(info), encoding="utf-8")

    calls = 0
    real_index = decision_store.index

    def counting_index(c):
        nonlocal calls
        calls += 1
        return real_index(c)

    monkeypatch.setattr(decision_store, "index", counting_index)
    path = str(config_file(tmp_path, cfg))
    assert cli.main(["--config", path, "junk", "show", str(q1), str(q2)]) == 0
    assert calls == 1, f"expected 1 index read for multi-id junk show, got {calls}"
    out = capsys.readouterr().out
    assert f"question {q1}:" in out
    assert f"question {q2}:" in out


@budget(load="db")
def test_decide_batch_under_review_skips_closed_listed_questions_and_preserves_guards(
    site, tmp_path, monkeypatch, capsys
):
    """Under `review_id`, closed/unwaited listed questions skip; human, duplicate, unlisted, missing still refuse."""
    cfg, conn = site
    ser = Series(cfg, conn, "SkipTest")
    q_open = ser.question(FAR[0])
    q_closed = ser.question(FAR[1])
    q_unwaited = ser.question(FAR[2])
    q_unlisted = Series(cfg, conn, "Other").question(FAR[0])
    review.listing(conn, cfg, "r-skip")
    # Re-pin q_unlisted outside r-skip.
    with db.transaction(conn):
        conn.execute("UPDATE question SET review_id = NULL, review_open = 0 WHERE id = %s", (q_unlisted,))
        conn.execute("UPDATE question SET closed_at = %s WHERE id = %s", (AT, q_closed))
        conn.execute(
            "UPDATE scan SET questions = (SELECT coalesce(jsonb_agg(e), '[]'::jsonb)::text"
            " FROM jsonb_array_elements(questions::jsonb) e WHERE e::bigint <> %s)",
            (q_unwaited,),
        )

    # Human CLI (review_id=None) still refuses closed/unwaited questions atomically.
    with pytest.raises(errors.Refused, match="not open"):
        review.decide_batch(conn, [review.BatchItem(q_open, "junk"), review.BatchItem(q_closed, "content")], None, AT)
    with pytest.raises(errors.Refused, match="not open"):
        review.decide(conn, [q_open, q_unwaited], "junk", None, AT)

    # Duplicates refuse even when one entry is closed.
    with pytest.raises(errors.Refused, match="named twice"):
        review.decide_batch(
            conn, [review.BatchItem(q_closed, "junk"), review.BatchItem(q_closed, "content")], "r-skip", AT
        )
    # Missing and unlisted IDs still refuse.
    with pytest.raises(errors.Refused, match="no such question"):
        review.decide_batch(conn, [review.BatchItem(q_open, "junk"), review.BatchItem(999999, "content")], "r-skip", AT)
    with pytest.raises(errors.Refused, match="not listed by this review"):
        review.decide_batch(
            conn, [review.BatchItem(q_open, "junk"), review.BatchItem(q_unlisted, "content")], "r-skip", AT
        )
    assert one(conn, "SELECT count(*) FROM decision") == 0

    # CLI --batch under review_id skips q_closed and q_unwaited, commits q_open, and prints skipped IDs.
    path = str(config_file(tmp_path, cfg))
    monkeypatch.setenv(review.REVIEW_ID_VARIABLE, "r-skip")
    code = cli.main(
        [
            "--config",
            path,
            "junk",
            "decide",
            "--batch",
            f"{q_closed}:content",
            f"{q_open}:junk",
            f"{q_unwaited}:content",
        ]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert f"skipped 2 question(s): {q_closed} (closed at {AT}), {q_unwaited} (no chapter waits on it)" in out
    assert one(conn, "SELECT count(*) FROM decision WHERE series_key = 'SkipTest' AND nature = 'junk'") == 1

    # All-skipped batch under review_id returns [] cleanly with no error.
    skipped_only: list[tuple[int, str]] = []
    assert review.decide_batch(conn, [review.BatchItem(q_closed, "content")], "r-skip", AT, skipped=skipped_only) == []
    assert skipped_only == [(q_closed, f"closed at {AT}")]

    # Positional CLI `junk decide ID NATURE --subject` and plain `junk decide ID NATURE` also skip under review_id.
    q_pos = Series(cfg, conn, "PosSkip").question(FAR[0])
    q_pos_closed = Series(cfg, conn, "PosSkip").question(FAR[1])
    with db.transaction(conn):
        conn.execute(
            "UPDATE question SET review_id = 'r-skip', review_open = 1 WHERE id = ANY(%s)", ([q_pos, q_pos_closed],)
        )
        conn.execute("UPDATE question SET closed_at = %s WHERE id = %s", (AT, q_pos_closed))
    code_subj = cli.main(
        ["--config", path, "junk", "decide", str(q_pos_closed), str(q_pos), "junk", "--subject", "credit"]
    )
    assert code_subj == 0
    assert f"skipped 1 question(s): {q_pos_closed} (closed at {AT})" in capsys.readouterr().out

    code_pos = cli.main(["--config", path, "junk", "decide", str(q_pos_closed), "content"])
    assert code_pos == 0
    assert f"skipped 1 question(s): {q_pos_closed} (closed at {AT})" in capsys.readouterr().out
    assert review.decide(conn, [q_pos_closed], "content", "r-skip", AT) == []


@budget(load="db")
def test_decide_batch_under_review_handles_answered_reclosed_conflict_and_empty_env(
    site, tmp_path, monkeypatch, capsys
):
    """Answered questions report decision reason; review_open=0 and conflicts refuse; empty env acts as human."""
    cfg, conn = site
    path = str(config_file(tmp_path, cfg))
    monkeypatch.setenv(review.REVIEW_ID_VARIABLE, "r-edge")
    # Already-answered question (still open in DB and waited on) skips with the covering decision reason.
    q_ans = Series(cfg, conn, "AnsSkip").question(FAR[0])
    q_ans_dup = Series(cfg, conn, "AnsSkip").question(FAR[0] ^ 1)
    q_closed = Series(cfg, conn, "AnsSkip").question(FAR[1])
    q_reclosed = Series(cfg, conn, "Reclosed").question(FAR[0])
    q_c1 = Series(cfg, conn, "ConflictSkip").question(FAR[0])
    q_c2 = Series(cfg, conn, "ConflictSkip").question(FAR[0] ^ 1)
    with db.transaction(conn):
        conn.execute(
            "UPDATE question SET review_id = 'r-edge', review_open = 1 WHERE id = ANY(%s)",
            ([q_ans, q_ans_dup, q_closed, q_c1, q_c2],),
        )
        conn.execute("UPDATE question SET closed_at = %s WHERE id = %s", (AT, q_closed))
        conn.execute("UPDATE question SET review_id = 'r-edge', review_open = 0 WHERE id = %s", (q_reclosed,))

    ans_dids = review.decide_batch(conn, [review.BatchItem(q_ans, "junk")], "r-edge", AT)
    assert len(ans_dids) == 1
    assert cli.main(["--config", path, "junk", "decide", str(q_ans_dup), "content"]) == 0
    assert f"skipped 1 question(s): {q_ans_dup} (decided by decision {ans_dids[0]} (junk))" in capsys.readouterr().out

    with pytest.raises(errors.Refused, match="not listed by this review"):
        review.decide_batch(conn, [review.BatchItem(q_reclosed, "content")], "r-edge", AT)

    with pytest.raises(errors.Refused, match="conflicts with another verdict"):
        review.decide_batch(
            conn,
            [
                review.BatchItem(q_closed, "content"),
                review.BatchItem(q_c1, "junk"),
                review.BatchItem(q_c2, "content"),
            ],
            "r-edge",
            AT,
        )
    assert one(conn, "SELECT count(*) FROM decision WHERE series_key = 'ConflictSkip'") == 0

    # Empty MANGA_JUNK_REVIEW_ID="" is normalized to None (human path).
    monkeypatch.setenv(review.REVIEW_ID_VARIABLE, "")
    assert cli.main(["--config", path, "junk", "decide", str(q_closed), "content"]) == 2
    assert f"junk question {q_closed} is not open: closed at {AT}" in capsys.readouterr().err
