"""Series batching, several ids, --keep-rest and group sheets of a junk review (SPEC "Junk decisions", review).

Candidates are rows made open by a junk chapter waiting on them; their images are small PNGs.
"""

import json
import os
import subprocess
from contextlib import closing

import pytest
from PIL import Image

from manga_pipeline import cli, config, db, errors
from manga_pipeline.junk import candidates, groups, review, review_run

from tests.builders import add_chapter, add_series, adopted, config_file, db_row, one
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


# a strip scan with no units: the candidates are added by hand
EMPTY_STRIP = json.dumps(
    {
        "layout": "strip",
        "width": 100,
        "height": 100,
        "gaps": [],
        "spans": [],
        "blocks": [],
        "short": [],
        "measured": {},
        "middle": [],
        "marks": [],
    }
)


class Series:
    """A series with 1 junk chapter that waits on every candidate added to it."""

    def __init__(self, cfg, conn, name):
        """Add the series, its chapter at junk waiting on junk_decision, and the chapter's scan row."""
        self.cfg, self.conn, self.name = cfg, conn, name
        self.chapter = add_chapter(conn, add_series(conn, name), "c1", "junk", number=1)
        with db.transaction(conn):
            conn.execute(
                "UPDATE chapter SET status = 'waiting', waiting_on = 'junk_decision' WHERE id = %s", (self.chapter,)
            )
            conn.execute(
                """INSERT INTO junk_scan (chapter_id, series_id, content_digest, scan, scanned_at, candidates)
                SELECT id, series_id, 'd', %s, %s, '[]' FROM chapter WHERE id = %s""",
                (EMPTY_STRIP, AT, self.chapter),
            )

    def candidate(self, tile, kind="block", size=(200, 100)):
        """Add an open candidate of this series with images; return its id."""
        k = key(tile)
        with db.transaction(self.conn):
            cid = one(
                self.conn,
                """INSERT INTO junk_candidate (series_key, kind, key, reason, folder, created_at)
                VALUES (%s, %s, %s, 'recurs', %s, %s) RETURNING id""",
                (self.name, kind, k, f"{self.name}-{tile:x}", AT),
            )
            self.conn.execute(
                """UPDATE junk_scan SET candidates = (candidates::jsonb || to_jsonb(%s::bigint))::text
                WHERE chapter_id = %s""",
                (cid, self.chapter),
            )
        im = Image.new("RGB", size, "gray")
        candidates.write_images(
            self.cfg,
            f"{self.name}-{tile:x}",
            im,
            im,
            {"series": self.name, "kind": kind, "reason": "recurs", "text": "", "chapters": 1},
        )
        return cid


def listed(cfg, conn, review_id="r1"):
    return [r["id"] for r in review.listing(conn, cfg, review_id)]


def decisions(conn):
    return conn.execute(
        "SELECT series_key, kind, key, verdict, decider, source FROM junk_decision ORDER BY id"
    ).fetchall()


def with_batch(cfg: config.Config, n: int) -> config.Config:
    return {**cfg, "junk": {**cfg["junk"], "review_batch": n}}


@budget(load="db")
def test_listing_takes_whole_series_until_the_batch(site):
    cfg, conn = site
    a, b, c = Series(cfg, conn, "A"), Series(cfg, conn, "B"), Series(cfg, conn, "C")
    ids_a = [a.candidate(0x0F0F_1000 + i) for i in range(2)]
    ids_b = [b.candidate(0x0F0F_2000 + i) for i in range(3)]
    [c.candidate(0x0F0F_3000 + i) for i in range(2)]
    assert listed(with_batch(cfg, 5), conn) == ids_a + ids_b, "whole series, in order, until the batch is full; C waits"


@budget(load="db")
def test_listing_skips_a_series_that_does_not_fit_and_goes_on(site):
    cfg, conn = site
    a, b, c = Series(cfg, conn, "A"), Series(cfg, conn, "B"), Series(cfg, conn, "C")
    ids_a = [a.candidate(0x0F0F_1000 + i) for i in range(2)]
    [b.candidate(0x0F0F_2000 + i) for i in range(3)]
    ids_c = [c.candidate(0x0F0F_3000 + i) for i in range(2)]
    assert listed(with_batch(cfg, 4), conn) == ids_a + ids_c, "B (3) does not fit the room left (2): C (2) does"


@budget(load="db")
def test_a_series_larger_than_the_batch_is_cut_at_the_batch(site):
    cfg, conn = site
    a, b = Series(cfg, conn, "A"), Series(cfg, conn, "B")
    ids_a = [a.candidate(FAR[0])]
    ids_b = [b.candidate(0x0F0F_2000 + i) for i in range(5)]
    assert listed(with_batch(cfg, 3), conn) == ids_a + ids_b[:2], "a series over the batch fills the room left"


@budget(load="db")
def test_decide_of_several_ids_writes_the_rows_the_same_ids_decided_alone_write(tmp_path):
    rows = []
    for n, together in enumerate((True, False)):
        cfg = adopted(tmp_path / str(n))
        with closing(db.connect(cfg)) as conn:
            s = Series(cfg, conn, "A")
            ids = [s.candidate(FAR[0]), s.candidate(FAR[1])]
            if together:
                review.decide(conn, ids, "junk", None, AT)
            else:
                for i in ids:
                    review.decide(conn, [i], "junk", None, AT)
            rows.append([tuple(r) for r in decisions(conn)])
    assert rows[0] == rows[1], "1 decide of 2 ids writes what 2 decides of 1 id write"
    assert len(rows[0]) == 2, "a row per candidate"


@budget(load="db")
def test_decide_of_several_ids_refuses_all_and_writes_nothing_when_one_is_not_open(site):
    cfg, conn = site
    s = Series(cfg, conn, "A")
    good = s.candidate(FAR[0])
    with pytest.raises(errors.Refused, match="999"):
        review.decide(conn, [good, 999], "junk", None, AT)
    assert decisions(conn) == [], "nothing is written when 1 id is refused"


@budget(load="db")
def test_inside_a_review_decide_refuses_all_when_one_id_was_not_listed_by_it(site):
    cfg, conn = site
    a = Series(cfg, conn, "A")
    first = a.candidate(FAR[0])
    listed(with_batch(cfg, 1), conn)
    second = a.candidate(FAR[1])
    with pytest.raises(errors.Refused, match="not listed by this review"):
        review.decide(conn, [first, second], "keep", "r1", AT)
    assert decisions(conn) == [], "nothing is written"


@budget(load="db")
def test_decide_refuses_a_candidate_named_twice(site):
    cfg, conn = site
    cid = Series(cfg, conn, "A").candidate(FAR[0])
    with pytest.raises(errors.Refused, match="twice"):
        review.decide(conn, [cid, cid], "junk", None, AT)


@budget(load="db")
def test_unsure_on_several_ids_marks_each(site):
    cfg, conn = site
    s = Series(cfg, conn, "A")
    ids = [s.candidate(FAR[0]), s.candidate(FAR[1])]
    review.decide(conn, ids, "unsure", None, AT)
    verdicts = conn.execute("SELECT verdict FROM junk_candidate ORDER BY id").fetchall()
    assert [v[0] for v in verdicts] == ["unsure", "unsure"], "every id is marked"
    assert decisions(conn) == [], "unsure writes no decision"


@budget(load="db")
def test_keep_rest_keeps_every_other_listed_open_candidate_of_the_series_but_unsure(site):
    cfg, conn = site
    a, b = Series(cfg, conn, "A"), Series(cfg, conn, "B")
    junk = a.candidate(FAR[0])
    rest = a.candidate(FAR[1])
    unsure = a.candidate(FAR[2])
    b.candidate(FAR[3])
    listed(cfg, conn)
    review.decide(conn, [unsure], "unsure", "r1", AT)
    kept, _ = review.decide_junk_keeping_rest(conn, [junk], "r1", AT)
    assert [r["id"] for r in kept] == [rest], "the rest of A it listed, but the unsure one; B untouched"
    got = {(r["key"], r["verdict"]) for r in decisions(conn)}
    assert got == {(key(FAR[0]), "junk"), (key(FAR[1]), "keep")}, "junk on the named, keep on the rest"
    assert {r["series_key"] for r in decisions(conn)} == {"A"}, "B's candidate is not kept"


@budget(load="db")
def test_keep_rest_skips_a_probe_candidate_the_new_block_junk_covers(site):
    cfg, conn = site
    a = Series(cfg, conn, "A")
    block = a.candidate(FAR[0], kind="block")
    probe = a.candidate(FAR[0] ^ 1, kind="probe")  # a block decision decides probes too, and 1 bit is near
    listed(cfg, conn)
    kept, _ = review.decide_junk_keeping_rest(conn, [block], "r1", AT)
    assert kept == [], "the probe the new junk covers is not kept"
    assert [r["verdict"] for r in decisions(conn)] == ["junk"], "only the junk row"
    row = conn.execute("SELECT * FROM junk_candidate WHERE id = %s", (probe,)).fetchone()
    assert not candidates.is_open(conn, row), "the probe is decided by the block's junk"


@budget(load="db")
def test_keep_rest_refuses_2_series_another_verdict_and_a_person(site, tmp_path, capsys):
    cfg, conn = site
    a, b = Series(cfg, conn, "A"), Series(cfg, conn, "B")
    ia, ib = a.candidate(FAR[0]), b.candidate(FAR[1])
    listed(cfg, conn)
    with pytest.raises(errors.Refused, match="1 series"):
        review.decide_junk_keeping_rest(conn, [ia, ib], "r1", AT)
    with pytest.raises(errors.Refused, match="for a review"):
        review.decide_junk_keeping_rest(conn, [ia], None, AT)
    path = str(config_file(tmp_path, cfg))
    assert cli.main(["--config", path, "junk", "decide", str(ia), "keep", "--keep-rest"]) == 2, "keep is refused"
    assert "goes with junk" in capsys.readouterr().err, "the refusal says why"
    assert decisions(conn) == [], "nothing is written"


@budget(load="db")
def test_decide_of_a_covered_candidate_names_the_covering_row(site):
    cfg, conn = site
    a = Series(cfg, conn, "A")
    first = a.candidate(FAR[0])
    review.decide(conn, [first], "junk", None, AT)
    row = one(conn, "SELECT id FROM junk_decision")
    with pytest.raises(errors.Refused, match=f"decision {row} \\(junk\\) covers it"):
        review.get_open(conn, first, None)


@budget(load="db")
def test_near_candidates_of_1_kind_form_a_group_with_sheets_within_the_bounds(site):
    cfg, conn = site
    a = Series(cfg, conn, "A")
    tall = [a.candidate(FAR[0] ^ (1 << i), size=(800, 4000)) for i in range(6)]  # each 1 bit from FAR[0]: 2 bits apart
    wide = [a.candidate(FAR[4] ^ (1 << i), size=(1000, 200)) for i in range(5)]
    alone = a.candidate(FAR[2])
    rows = review.listing(conn, cfg, "r1")
    near = groups.near_groups(rows)
    assert [[r["id"] for r in g] for g in near] == [tall, wide], "2 groups of near blocks; the far one in none"
    written = groups.write_sheets(cfg, "r1", [(f"group-{n}", g, "unit.png") for n, g in enumerate(near, 1)])
    assert [len(members) for members, _ in written] == [6, 5], "every member is on its group's sheets"
    assert [len(s) for _, s in written] == [2, 1], "each group writes the expected sheet count"
    for _, sheets in written:
        for sheet in sheets:
            with Image.open(sheet) as im:
                assert max(im.size) <= groups.SHEET_LONG_EDGE, "no sheet passes the long-edge bound"
                assert im.width * im.height <= groups.SHEET_PIXELS, "no sheet passes the pixel bound"
    assert alone not in {r["id"] for g in near for r in g}, "the far candidate is ungrouped"


@budget(load="pure")
def test_frames_and_logos_are_never_grouped():
    rows = [
        db_row(id=i, series_key="A", kind=kind, key="x") for i, kind in enumerate(("frame", "frame", "logo", "logo"))
    ]
    assert groups.near_groups(rows) == [], "frames and logos are never grouped"


@budget(load="db")
def test_candidates_of_2_series_or_2_kinds_are_never_grouped(site):
    cfg, conn = site
    a, b = Series(cfg, conn, "A"), Series(cfg, conn, "B")
    a.candidate(FAR[0], kind="block")
    a.candidate(FAR[0] ^ 1, kind="page")
    b.candidate(FAR[0] ^ 3, kind="block")
    assert groups.near_groups(review.listing(conn, cfg, "r1")) == [], "groups stay within 1 series and 1 kind"


@budget(load="db")
def test_a_review_lists_once_and_keep_rest_keeps_only_what_it_was_shown(site):
    cfg, conn = site
    x = Series(cfg, conn, "X")
    ids = [x.candidate(f) for f in FAR]  # 5 candidates
    small = with_batch(cfg, 3)
    first = [r["id"] for r in review.listing(conn, small, "r1")]
    assert first == ids[:3], "a series over the batch is cut to it"
    review.decide(conn, [first[0]], "keep", "r1", AT)
    again = [r["id"] for r in review.listing(conn, small, "r1")]
    assert again == first[1:], "a second list returns what the review listed and is still open, and nothing new"
    kept, _ = review.decide_junk_keeping_rest(conn, [first[1]], "r1", AT)
    assert [r["id"] for r in kept] == [first[2]], "--keep-rest keeps only what the review was shown"
    assert one(conn, "SELECT count(*) FROM junk_candidate WHERE review_id = 'r1'") == 3, "nothing new is marked"


@budget(load="db")
def test_show_of_several_ids_prints_each(site, tmp_path, capsys):
    cfg, conn = site
    s = Series(cfg, conn, "A")
    ids = [s.candidate(FAR[0]), s.candidate(FAR[1])]
    path = str(config_file(tmp_path, cfg))
    assert cli.main(["--config", path, "junk", "show", *map(str, ids)]) == 0
    out = capsys.readouterr().out
    assert all(f"candidate {i}:" in out for i in ids), "each candidate is shown"


@budget(load="db")
def test_list_inside_a_review_prints_the_groups_and_their_sheets(site, tmp_path, capsys, monkeypatch):
    cfg, conn = site
    a = Series(cfg, conn, "A")
    ids = [a.candidate(FAR[0]), a.candidate(FAR[0] ^ 1)]
    path = str(config_file(tmp_path, cfg))
    monkeypatch.setenv(review.REVIEW_ID_VARIABLE, "r1")
    assert cli.main(["--config", path, "junk", "list"]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert lines[-1].startswith(f"group 1\tids {ids[0]},{ids[1]}\t"), "a line per group names its ids and sheets"
    assert lines[-1].endswith(".png"), "the group line ends with its sheets"
    assert all("\tgroup 1\t" in line for line in lines[:2]), "each member's line names its group"


def queries_of_open_rows(conn, monkeypatch):
    """Return how many statements candidates.open_rows runs on conn."""
    calls = []
    execute = conn.execute

    def counted(*args, **kwargs):
        calls.append(args[0])
        return execute(*args, **kwargs)

    with monkeypatch.context() as patch:  # undo only this patch, not the fixture's others
        patch.setattr(conn, "execute", counted)
        candidates.open_rows(conn)
    return len(calls)


@budget(load="db", seconds=5)
def test_open_rows_issues_the_same_number_of_queries_for_3_and_30_candidates_in_3_and_30_series(tmp_path, monkeypatch):
    counts = []
    for n in (3, 30):
        cfg = adopted(tmp_path / str(n))
        with closing(db.connect(cfg)) as conn:
            for i in range(n):
                Series(cfg, conn, f"S{i}").candidate(FAR[i % len(FAR)])
            assert len(candidates.open_rows(conn)) == n, "every candidate is open"
            counts.append(queries_of_open_rows(conn, monkeypatch))
    assert counts[0] == counts[1], f"open_rows runs a fixed number of queries: {counts}"


@budget(load="db")
def test_a_decision_made_from_a_candidate_names_its_images(site):
    cfg, conn = site
    cid = Series(cfg, conn, "A").candidate(FAR[0])
    review.decide(conn, [cid], "junk", None, AT)
    folder = one(conn, "SELECT folder FROM junk_candidate WHERE id = %s", (cid,))
    assert one(conn, "SELECT images FROM junk_decision") == folder, "the decision keeps the candidate's images"


@budget(load="db")
def test_bundle_sheets_tile_context_png_while_group_sheets_tile_unit_png(site):
    """review.format_listing tiles context.png for bundles and unit.png for near groups."""
    cfg, conn = site
    a = Series(cfg, conn, "A")
    c1 = a.candidate(FAR[0])
    c2 = a.candidate(FAR[0] ^ 1)
    with db.transaction(conn):
        conn.execute(
            "UPDATE junk_scan SET bundles = %s WHERE chapter_id = (SELECT min(chapter_id) FROM junk_scan)",
            (json.dumps([{"ids": [c1, c2], "size": 2}]),),
        )
    for cid in (c1, c2):
        folder = candidates.folder(cfg, one(conn, "SELECT folder FROM junk_candidate WHERE id = %s", (cid,)))
        Image.new("RGB", (200, 120), (220, 0, 0)).save(folder / "unit.png")
        Image.new("RGB", (200, 120), (0, 0, 220)).save(folder / "context.png")
    rows = review.listing(conn, cfg, "r1")
    lines = review.format_listing(cfg, conn, rows, "r1")
    group_sheet = next(ln.split("\t")[2] for ln in lines if ln.startswith("group 1\t"))
    bundle_sheet = next(ln.split("\t")[2] for ln in lines if ln.startswith("bundle 1\t"))
    with Image.open(group_sheet) as im:
        assert im.getpixel((10, 10)) == (220, 0, 0), "group sheet tiles unit.png"
    with Image.open(bundle_sheet) as im:
        assert im.getpixel((10, 10)) == (0, 0, 220), "bundle sheet tiles context.png"


@budget(load="db")
def test_decide_batch_records_mixed_verdicts_across_series_in_one_transaction(site):
    """review.decide_batch writes junk, keep and unsure across series in 1 atomic transaction."""
    cfg, conn = site
    c1 = Series(cfg, conn, "A").candidate(FAR[0])
    c2 = Series(cfg, conn, "B").candidate(FAR[1])
    c3 = Series(cfg, conn, "B").candidate(FAR[2])
    review.listing(conn, cfg, "r1")
    overrides = review.decide_batch(conn, [(c1, "junk"), (c2, "keep"), (c3, "unsure")], "r1", AT)
    assert overrides == [], overrides
    decisions = dict(conn.execute("SELECT source, verdict FROM junk_decision ORDER BY id").fetchall())
    assert decisions == {f"candidate {c1}": "junk", f"candidate {c2}": "keep"}, decisions
    assert one(conn, "SELECT verdict FROM junk_candidate WHERE id = %s", (c3,)) == "unsure"


@budget(load="db")
def test_decide_batch_is_atomic_and_refuses_duplicates_and_bad_tokens(site):
    """Duplicate IDs, closed IDs or bad tokens refuse the entire batch with nothing written."""
    cfg, conn = site
    c1 = Series(cfg, conn, "A").candidate(FAR[0])
    review.listing(conn, cfg, "r1")
    with pytest.raises(errors.Refused, match="named twice"):
        review.decide_batch(conn, [(c1, "junk"), (c1, "keep")], "r1", AT)
    with pytest.raises(errors.Refused, match="no such candidate"):
        review.decide_batch(conn, [(c1, "junk"), (999999, "keep")], "r1", AT)
    with pytest.raises(errors.Refused, match="bad --batch item"):
        review.parse_batch_item("notanid:junk")
    with pytest.raises(errors.Refused, match="bad --batch item"):
        review.parse_batch_item("1:bogus")
    assert one(conn, "SELECT count(*) FROM junk_decision") == 0, "nothing written on refusal"


@budget(load="db")
def test_decide_batch_refuses_conflicting_verdicts_on_matching_candidates(site):
    """Conflicting verdicts on 2 matching open candidates in 1 --batch roll back atomically."""
    cfg, conn = site
    a = Series(cfg, conn, "A")
    c1 = a.candidate(FAR[0], kind="block")
    c2 = a.candidate(FAR[0] ^ 1, kind="probe")
    review.listing(conn, cfg, "r1")
    with pytest.raises(errors.Refused, match="conflicts with another verdict"):
        review.decide_batch(conn, [(c1, "junk"), (c2, "keep")], "r1", AT)
    assert one(conn, "SELECT count(*) FROM junk_decision") == 0, "entire batch rolled back"


@budget(load="db")
def test_decide_batch_allows_keep_and_unsure_when_two_other_series_in_batch_get_junk(site):
    """2 series getting junk in 1 --batch do not block a 3rd series' keep or unsure on a matching key."""
    cfg, conn = site
    c1 = Series(cfg, conn, "A").candidate(FAR[0])
    c2 = Series(cfg, conn, "B").candidate(FAR[0])
    c3 = Series(cfg, conn, "C").candidate(FAR[0])
    c4 = Series(cfg, conn, "D").candidate(FAR[0])
    review.listing(conn, cfg, "r1")
    overrides = review.decide_batch(conn, [(c1, "junk"), (c2, "junk"), (c3, "keep"), (c4, "unsure")], "r1", AT)
    assert overrides == []
    decisions = dict(conn.execute("SELECT series_key, verdict FROM junk_decision ORDER BY id").fetchall())
    assert decisions == {"A": "junk", "B": "junk", "C": "keep"}
    assert one(conn, "SELECT verdict FROM junk_candidate WHERE id = %s", (c4,)) == "unsure"


@budget(load="db")
def test_decide_batch_refuses_conflicting_verdicts_in_reverse_block_probe_direction(site):
    """Conflicting [(block, 'keep'), (probe, 'junk')] in 1 series rolls back atomically."""
    cfg, conn = site
    a = Series(cfg, conn, "A")
    c1 = a.candidate(FAR[0], kind="block")
    c2 = a.candidate(FAR[0] ^ 1, kind="probe")
    review.listing(conn, cfg, "r1")
    with pytest.raises(errors.Refused, match="conflicts with another verdict"):
        review.decide_batch(conn, [(c1, "keep"), (c2, "junk")], "r1", AT)
    assert one(conn, "SELECT count(*) FROM junk_decision") == 0, "entire batch rolled back"


@budget(load="pure")
def test_near_groups_skips_unrelated_between_matches_and_enforces_group_aspect():
    """Checks near_groups continues past unrelated rows and enforces GROUP_ASPECT (0.10)."""
    rows = [
        db_row(id=1, series_key="A", kind="block", key=key(FAR[0], aspect=1.0)),
        db_row(id=2, series_key="B", kind="block", key=key(FAR[0], aspect=1.0)),
        db_row(id=3, series_key="A", kind="block", key=key(FAR[0], aspect=1.0)),
        # Aspect 1.12 is > GROUP_ASPECT (0.10) away from 1.0, even with identical pHash
        db_row(id=4, series_key="A", kind="block", key=key(FAR[0], aspect=1.12)),
    ]
    assert [[r["id"] for r in g] for g in groups.near_groups(rows)] == [[1, 3]]


@budget(load="fs")
def test_tile_sheets_layout_scaling_pagination_and_remove_all(tmp_path):
    """Verifies tile_sheets scaling, white canvas, paste/label placement, exact page-break math, and remove_all."""
    # 1. Small images (no upscaling), white background, red labels, 3 rows of 4 for top += h & range(i, ...)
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
        # White canvas outside image area
        assert im.getpixel((65, 5)) == (255, 255, 255)
        # Row 0, 1, 2 top-left pixels match distinct colors (kills top=h, top-=h, range(0,..), range(1,..))
        assert im.getpixel((0, 0)) == colors[0]
        assert im.getpixel((cell_w, 0)) == colors[1]
        assert im.getpixel((0, row_h)) == colors[4]
        assert im.getpixel((0, 2 * row_h)) == colors[8]
        # Label band below row 0 contains red text pixels (not all white)
        raw = im.crop((4, 44, 50, row_h)).tobytes()
        assert any(raw[i] > 150 and raw[i + 1] < 80 and raw[i + 2] < 80 for i in range(0, len(raw), 3))

    # 2. Wide image downscales to cell_w (kills scale omitting cell_w / im.width)
    wide = groups.tile_sheets([(Image.new("RGB", (800, 100), (0, 0, 255)), "wide")], tmp_path / "w", "w")
    with Image.open(wide[0]) as im:
        assert im.size == (cell_w, round(100 * (cell_w / 800)) + groups.LABEL_PX)

    # 3. Exact page-break boundary: cols=4 -> sheet_w=1568, max_h=733; 339+28 + 338+28 = 733 fits 1 page
    exact = [(Image.new("RGB", (100, 339), (10, 20, 30)), "a")] * 4 + [
        (Image.new("RGB", (100, 338), (30, 20, 10)), "b")
    ] * 4
    assert [p.name for p in groups.tile_sheets(exact, tmp_path / "eq", "eq")] == ["eq-1.png"]
    # 4 rows of height 216+28=244: 3*244=732 <= 733, 4*244=976 > 733 -> splits into 2 sheets
    split = [(Image.new("RGB", (100, 216), (10, 20, 30)), f"i{i}") for i in range(16)]
    assert [p.name for p in groups.tile_sheets(split, tmp_path / "sp", "sp")] == ["sp-1.png", "sp-2.png"]

    # 4. remove_all deletes review-* folders only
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
    """Stamp the candidates (all when none named) as created now: under the maximum wait."""
    with db.transaction(conn):
        conn.execute(
            "UPDATE junk_candidate SET created_at = %s WHERE %s OR id = ANY(%s)", (db.now(conn), not ids, list(ids))
        )


def review_meta(conn):
    return dict(conn.execute("SELECT key, value FROM meta WHERE key LIKE 'junk-review.%'").fetchall())


@budget(load="db")
def test_fewer_new_candidates_than_review_min_start_no_claude(site, tmp_path, monkeypatch):
    cfg, conn = site
    a = Series(cfg, conn, "A")
    [a.candidate(0x0F0F_1000 + i) for i in range(2)]
    made_now(conn)
    claude = Claude(tmp_path, monkeypatch)
    review_run.run(gated(cfg, claude, 3), conn)
    assert claude.starts == 0, "2 new candidates under junk.review_min 3: Claude is not started"
    meta = review_meta(conn)
    assert meta["junk-review.last_result"] == "ok: 2 candidate(s) waiting, under junk.review_min 3", meta
    assert "junk-review.last_success" in meta, "holding under the minimum is a success"
    assert "junk-review.first_start" not in meta, "as nothing to review, it clears the first start"
    rows = conn.execute("SELECT reviews, review_open FROM junk_candidate").fetchall()
    assert [tuple(r) for r in rows] == [(0, 0), (0, 0)], "a held review counts no review and leaves none open"


@budget(load="db")
def test_exactly_review_min_new_candidates_start_a_review(site, tmp_path, monkeypatch):
    cfg, conn = site
    a = Series(cfg, conn, "A")
    [a.candidate(0x0F0F_1000 + i) for i in range(3)]
    made_now(conn)
    claude = Claude(tmp_path, monkeypatch)
    review_run.run(gated(cfg, claude, 3), conn)
    assert claude.starts == 1, "3 new candidates reach junk.review_min 3: the review runs at once"


@budget(load="db")
def test_the_minimum_counts_every_reviewable_candidate_not_the_packed_listing(site, tmp_path, monkeypatch):
    cfg, conn = site
    a, b = Series(cfg, conn, "A"), Series(cfg, conn, "B")
    [a.candidate(0x0F0F_1000 + i) for i in range(2)]
    [b.candidate(0x0F0F_2000 + i) for i in range(2)]
    made_now(conn)
    claude = Claude(tmp_path, monkeypatch)
    run_cfg = gated(cfg, claude, 3, batch=3)
    assert len(review.listable(conn, run_cfg)) == 2, "B (2) does not fit the room left (1): 2 are listed"
    review_run.run(run_cfg, conn)
    assert claude.starts == 1, "4 reviewable reach junk.review_min 3 though only 2 fit the batch: the review runs"


@budget(load="db")
def test_unsure_and_stuck_candidates_do_not_count_toward_the_minimum(site, tmp_path, monkeypatch):
    cfg, conn = site
    a = Series(cfg, conn, "A")
    ids = [a.candidate(0x0F0F_1000 + i) for i in range(4)]
    made_now(conn)
    with db.transaction(conn):
        conn.execute("UPDATE junk_candidate SET verdict = 'unsure' WHERE id = %s", (ids[2],))
        conn.execute("UPDATE junk_candidate SET reviews = %s WHERE id = %s", (cfg["junk"]["review_limit"], ids[3]))
    claude = Claude(tmp_path, monkeypatch)
    review_run.run(gated(cfg, claude, 3), conn)
    assert claude.starts == 0, "2 open + 1 unsure + 1 stuck is 2 reviewable, under junk.review_min 3"
    assert review_meta(conn)["junk-review.last_result"] == "ok: 2 candidate(s) waiting, under junk.review_min 3"


@budget(load="db")
def test_the_oldest_candidate_past_the_max_wait_starts_a_review_under_the_minimum(site, tmp_path, monkeypatch):
    cfg, conn = site
    a = Series(cfg, conn, "A")
    old, new = a.candidate(0x0F0F_1000), a.candidate(0x0F0F_1001)  # old keeps its created_at, far past 60 minutes
    made_now(conn, new)
    with db.transaction(conn):  # 1 review already: old sorts after new in open_rows
        conn.execute("UPDATE junk_candidate SET reviews = 1 WHERE id = %s", (old,))
    assert [r["id"] for r in review.listable(conn, cfg)] == [new, old], "the oldest is not the first row"
    claude = Claude(tmp_path, monkeypatch)
    review_run.run(gated(cfg, claude, 3), conn)
    assert claude.starts == 1, "the oldest reviewable candidate waited junk.review_max_wait_minutes: the review runs"


@budget(load="db")
def test_no_reviewable_candidate_under_a_minimum_is_nothing_to_review(site, tmp_path, monkeypatch):
    cfg, conn = site
    claude = Claude(tmp_path, monkeypatch)
    review_run.run(gated(cfg, claude, 3), conn)
    assert claude.starts == 0
    assert review_meta(conn)["junk-review.last_result"] == "ok: nothing to review"


@budget(load="db")
def test_review_min_0_starts_a_review_for_1_new_candidate(site, tmp_path, monkeypatch):
    cfg, conn = site
    Series(cfg, conn, "A").candidate(0x0F0F_1000)
    made_now(conn)
    claude = Claude(tmp_path, monkeypatch)
    review_run.run(gated(cfg, claude, 0), conn)
    assert claude.starts == 1, "junk.review_min 0 sets no minimum"


# --- junk list --unsure


@budget(load="db")
def test_junk_list_unsure_shows_only_open_unsure_candidates_with_held_chapters(site, tmp_path, capsys):
    """`junk list --unsure` lists only open unsure candidates with held chapters; default and --all stay unchanged."""
    cfg, conn = site
    a = Series(cfg, conn, "A")
    undecided = a.candidate(FAR[0])
    unsure_cid = a.candidate(FAR[1])
    stuck_cid = a.candidate(FAR[2])
    closed_unsure = a.candidate(FAR[3])
    # Add a second chapter (needs_human at junk) also held by unsure_cid.
    ch2 = add_chapter(
        conn, one(conn, "SELECT series_id FROM chapter WHERE id = %s", (a.chapter,)), "c2", "junk", number=2
    )
    with db.transaction(conn):
        conn.execute("UPDATE chapter SET status = 'needs_human', last_error = 'unsure' WHERE id = %s", (ch2,))
        conn.execute(
            "INSERT INTO junk_scan (chapter_id, series_id, content_digest, scan, scanned_at, candidates)"
            " VALUES (%s, %s, 'd2', %s, %s, %s)",
            (
                ch2,
                one(conn, "SELECT series_id FROM chapter WHERE id = %s", (a.chapter,)),
                EMPTY_STRIP,
                AT,
                json.dumps([unsure_cid]),
            ),
        )
        conn.execute("UPDATE junk_candidate SET verdict = 'unsure' WHERE id = ANY(%s)", ([unsure_cid, closed_unsure],))
        conn.execute("UPDATE junk_candidate SET reviews = %s WHERE id = %s", (cfg["junk"]["review_limit"], stuck_cid))
        # Close closed_unsure by recording a decision covering its key.
        closed_key = one(conn, "SELECT key FROM junk_candidate WHERE id = %s", (closed_unsure,))
        conn.execute(
            """INSERT INTO junk_decision (series_key, kind, key, verdict, decider, decided_at, source)
            VALUES ('A', 'block', %s, 'keep', 'human', %s, 'test')""",
            (closed_key, AT),
        )

    cfg_path = str(config_file(tmp_path, cfg))
    assert cli.main(["--config", cfg_path, "junk", "list", "--unsure"]) == 0
    unsure_lines = capsys.readouterr().out.splitlines()
    assert len(unsure_lines) == 1, f"only the 1 open unsure candidate is listed: {unsure_lines}"
    fields = unsure_lines[0].split("\t")
    assert fields[:5] == [str(unsure_cid), "A", "block", "chapters 2", f"held {a.chapter},{ch2}"], (
        "unsure line lists id, series, kind, count, and sorted held chapter ids"
    )
    assert fields[-2].endswith("unit.png")
    assert fields[-1].endswith("context.png")

    # Plain `junk list` and `junk list --all` print identically to today (no `held ...` column).
    assert cli.main(["--config", cfg_path, "junk", "list"]) == 0
    plain_lines = capsys.readouterr().out.splitlines()
    assert [ln.split("\t")[:4] for ln in plain_lines] == [[str(undecided), "A", "block", "chapters 1"]], (
        "plain junk list prints only reviewable candidates as today"
    )
    assert all("held " not in ln for ln in plain_lines)

    assert cli.main(["--config", cfg_path, "junk", "list", "--all"]) == 0
    all_lines = capsys.readouterr().out.splitlines()
    assert {int(ln.split("\t")[0]) for ln in all_lines} == {undecided, unsure_cid, stuck_cid}, (
        "junk list --all prints every open candidate as today"
    )
    assert all("held " not in ln for ln in all_lines)
    assert all("\treviews " in ln and "\tverdict " in ln for ln in all_lines)


@budget(load="db")
def test_junk_list_unsure_is_refused_inside_review_and_with_all(site, tmp_path):
    """--unsure is refused inside a review and mutually exclusive with --all."""
    cfg, conn = site
    Series(cfg, conn, "A").candidate(FAR[0])
    with pytest.raises(errors.Refused, match="refused inside a review"):
        review.listing(conn, cfg, "r1", unsure=True)
    with pytest.raises(errors.Refused, match="not both"):
        review.listing(conn, cfg, None, everything=True, unsure=True)
    cfg_path = str(config_file(tmp_path, cfg))
    with pytest.raises(SystemExit) as exc:
        cli.main(["--config", cfg_path, "junk", "list", "--all", "--unsure"])
    assert exc.value.code == 2, "--all and --unsure are mutually exclusive"
