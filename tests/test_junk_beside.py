"""Short blocks and the beside rule (SPEC "Junk decisions": units, candidates; manga_pipeline.junk.strip_units).

A short block (an edge-region line under 40 px) is a scan unit decided by block decisions; an undecided block or short
block under 200 px beside rows a junk decision removed is marked beside (offered as `beside removed junk`).
"""

import numpy as np
import pytest
from PIL import Image

from manga_pipeline.junk import store as junk_store
from manga_pipeline.junk import strip_units as su

from tests import pages as fx
from tests.builders import db_row
from tests.test_junk_strip import DECIDED, flat_block, save_one, store, tsig
from tests.timing import budget

CHAIN = '{"below":[{"ref":[["S","c.cbz",0]],"segments":[{"kind":"edge"}],"src":null}]}'
HEIGHT = 20000  # a strip whose head (0-6000) and tail (14000-20000) regions are apart


def scan(blocks=(), short=(), middle=(), pieces=()) -> su.StripScan:
    """Return a strip scan without pixels.

    blocks [(start, end, id) or (start, end, id, joins)], short [(start, end, id)]: units keyed tsig(id), each at the
    edge its rows lie in; pieces [(start, end, id)]: measured tail runs keyed tsig(id); middle: ids of middle blocks.
    """
    units = sorted([(b[0], b[1]) for b in blocks] + [(s, e) for s, e, _ in short] + [(s, e) for s, e, _ in pieces])
    gaps = [[a, b] for a, b in zip([0] + [e for _, e in units], [s for s, _ in units] + [HEIGHT], strict=True) if b > a]

    def where(e):
        return "head" if e <= su.EDGE_PX else "tail"

    return {
        "layout": "strip",
        "width": 1000,
        "height": HEIGHT,
        "gaps": gaps,
        "spans": [list(u) for u in units],
        "blocks": [
            {"start": b[0], "end": b[1], "where": where(b[1]), "sig": tsig(b[2]), "joins": list(b[3:4] and b[3])}
            for b in blocks
        ],
        "short": [{"start": s, "end": e, "where": where(e), "sig": tsig(i)} for s, e, i in short],
        "measured": {
            f"{s}:{e}": {"std": 25.0, "ink": 200, "uniform": False, "unsignable": False, "sig": tsig(i)}
            for s, e, i in pieces
        },
        "middle": [tsig(i) for i in middle],
    }


def beside_rows(got):
    """Return the rows of the undecided blocks marked beside, and of those not marked, sorted."""
    blocks = [u for u in got["undecided"] if u["kind"] == "block"]
    return (
        sorted((u["start"], u["end"]) for u in blocks if u.get("beside")),
        sorted((u["start"], u["end"]) for u in blocks if not u.get("beside")),
    )


@budget(load="pure")
def test_a_cards_short_lines_below_a_removed_head_block_are_beside_it_together():
    """2 short lines 30 px apart under a removed block: the 1st is beside it, the 2nd beside the 1st (1 round)."""
    sc = scan(blocks=[(1000, 1300, 1)], short=[(1340, 1370, 11), (1400, 1430, 12)])
    got = su.decide(sc, store(("block", tsig(1), "junk", 1)))
    assert beside_rows(got) == ([(1340, 1370), (1400, 1430)], []), got["undecided"]
    assert (1000, 1300, "match") in [(r["start"], r["end"], r["why"]) for r in got["removed"]], got["removed"]


@budget(load="pure")
def test_beside_reaches_80_rows_and_a_short_block_not_beside_is_no_unit():
    """80 blank rows away is beside; 81 is not, and a short block not beside is left out of the undecided units."""
    near = su.decide(scan(blocks=[(1000, 1300, 1)], short=[(1380, 1400, 11)]), store(("block", tsig(1), "junk", 1)))
    far = su.decide(scan(blocks=[(1000, 1300, 1)], short=[(1381, 1400, 11)]), store(("block", tsig(1), "junk", 1)))
    assert beside_rows(near) == ([(1380, 1400)], []), near["undecided"]
    assert far["undecided"] == [], "a short block is undecided only beside removed junk"


@budget(load="pure")
def test_a_tall_block_or_a_unit_between_is_not_beside():
    """A 200 px block is no card line (199 is); a kept short line between stops the walk."""
    decide = store(("block", tsig(1), "junk", 1), ("block", tsig(12), "keep", 12))
    tall = su.decide(scan(blocks=[(1000, 1300, 1), (1340, 1540, 2)]), decide)
    line = su.decide(scan(blocks=[(1000, 1300, 1), (1340, 1539, 2)]), decide)
    kept = su.decide(scan(blocks=[(1000, 1300, 1)], short=[(1310, 1330, 12), (1350, 1370, 11)]), decide)
    assert beside_rows(tall) == ([], [(1340, 1540)]), "200 px is no card line"
    assert beside_rows(line) == ([(1340, 1539)], []), "199 px is"
    assert kept["undecided"] == [], "a decided unit between is a unit: the short line beyond it is not beside"


@budget(load="pure")
def test_a_watermark_removal_is_no_anchor():
    """A head match whose key matches a middle block acts as a watermark: nothing beside it is offered."""
    got = su.decide(scan(blocks=[(1000, 1300, 1), (1340, 1440, 2)], middle=[1]), store(("block", tsig(1), "junk", 1)))
    assert beside_rows(got) == ([], [(1340, 1440)]), got["undecided"]


@budget(load="pure")
def test_a_rest_is_not_beside_and_a_partly_removed_blocks_kept_rows_stop_the_walk():
    """A probe split's rest is offered as a rest, not beside; the rest's kept rows also stop the short line below."""
    joins = [{"start": 1310, "end": 1350, "sig": tsig(5), "uniform": False,
              "rest": {"start": 1350, "end": 1400, "sig": tsig(6)}}]  # fmt: skip
    sc = scan(blocks=[(1000, 1300, 1), (1310, 1400, 2, joins)], short=[(1420, 1440, 11)])
    got = su.decide(sc, store(("block", tsig(1), "junk", 1), ("probe", tsig(5), "junk", 5)))
    rests = [(u["start"], u["end"]) for u in got["undecided"] if u.get("rest")]
    assert rests == [(1350, 1400)], got["undecided"]
    assert beside_rows(got) == ([], [(1350, 1400)]), "neither the rest nor the line past its kept rows is beside"


@budget(load="pure")
def test_a_short_line_above_the_first_tail_band_is_beside_it():
    """Rows before the credit start are no tail piece: the line above the first tail band is offered beside it."""
    got = su.decide(scan(blocks=[(19000, 19300, 1)], short=[(18940, 18970, 11)]), store(("block", tsig(1), "junk", 1)))
    assert beside_rows(got) == ([(18940, 18970)], []), got["undecided"]


@budget(load="pure")
def test_a_short_line_past_the_last_head_removal_is_beside_it():
    """A head removal starts no credit: a line past the last removed range is beside it (no tail pass sees it)."""
    got = su.decide(scan(blocks=[(100, 400, 1)], short=[(420, 450, 11)]), store(("block", tsig(1), "junk", 1)))
    assert beside_rows(got) == ([(420, 450)], []), got["undecided"]


@budget(load="pure")
def test_a_block_decision_removes_a_short_line_which_starts_the_credit():
    """A junk block decision removes a short tail line (match), a tail band: the piece after it is reviewed."""
    sc = scan(short=[(19000, 19030, 2)], pieces=[(19100, 19400, 7)])
    got = su.decide(sc, store(("block", tsig(2), "junk", 2)))
    assert (19000, 19030, "match", 2) in [(r["start"], r["end"], r["why"], r.get("decision")) for r in got["removed"]]
    assert [(u["kind"], u["start"]) for u in got["undecided"]] == [("piece", 19100)], "the credit starts at the line"


@budget(load="pure")
def test_a_short_line_matching_a_short_middle_block_is_a_watermark_not_a_credit():
    """The same short line mid-chapter makes it a watermark: it is removed, the credit does not start there."""
    sc = scan(short=[(19000, 19030, 2)], pieces=[(19100, 19400, 7)], middle=[2])
    got = su.decide(sc, store(("block", tsig(2), "junk", 2)))
    assert got["watermarks"] == [tsig(2)], got["watermarks"]
    assert got["undecided"] == [], "no credit start: the piece after is no tail piece"


@budget(load="pure")
def test_matching_units_finds_a_short_block():
    """The review tools (junk cut, junk show) find a short candidate's rows in the scan."""
    assert su.matching_units(scan(short=[(1340, 1370, 11)]), tsig(11)) == [(1340, 1370)]


@budget(3.0, load="fs")
def test_the_scan_records_a_signable_short_line_and_no_uniform_one(tmp_path):
    """A 30 px line of art in the head region is a short block; a 30 px uniform run is none; blocks are unchanged."""
    line = fx.blob(3, (200, 30))
    im = fx.stack(
        fx.webtoon_page((200, 1000), seed=1), (40,), line, (40,), flat_block(30), (40,),
        fx.webtoon_page((200, 13000), seed=2), (40,),
    )  # fmt: skip
    sc = su.scan(save_one(tmp_path, im))
    assert [(s["start"], s["end"], s["where"]) for s in sc["short"]] == [(1040, 1070, "head")], sc["short"]
    assert [(b["start"], b["end"]) for b in sc["blocks"]] == [(0, 1000)], "blocks are unchanged (the rest is middle)"
    assert np.asarray(line).std() > 0


def flat_run(h, w=200):
    """Return a faint run: background 220, 1 speck a row (250 or 190) at a moving column.

    Every row has ink (no gap row), the run is not of 1 colour and is signable, but its luma std is under 3 and no pixel
    is further than 40 from its median: flat.
    """
    a = np.full((h, w, 3), 220, np.uint8)
    for y in range(h):
        a[y, (y * 37) % w] = 250 if y % 2 else 190
    return Image.fromarray(a)


@budget(3.0, load="fs")
def test_the_scan_records_no_flat_short_line_and_still_measures_a_tail_one(tmp_path):
    """A 30 px flat run in the head and in the tail is no short block; the art line still is.

    The tail run's measure stays recorded (the tail rule reads it).
    """
    im = fx.stack(
        fx.webtoon_page((200, 1000), seed=1), (40,), fx.blob(3, (200, 30)), (40,), flat_run(30), (40,),
        fx.webtoon_page((200, 13000), seed=2), (40,), flat_run(30), (40,), fx.webtoon_page((200, 1000), seed=4),
    )  # fmt: skip
    m = su.measure_piece(flat_run(30))
    assert m["sig"] is not None, f"the run is not uniform and signable (a short block before the change): {m}"
    assert su.flat(m), f"the run is flat: {m}"
    sc = su.scan(save_one(tmp_path, im))
    assert [(s["start"], s["end"]) for s in sc["short"]] == [(1040, 1070)], sc["short"]
    assert "14220:14250" in sc["measured"], "a tail block is measured, flat or not"


@budget(3.0, load="fs")
def test_a_kept_flat_run_no_longer_stops_the_beside_walk(tmp_path):
    """A removed block, a flat run, then a 100 px block 70 rows below the removal: the block is beside the removal.

    The flat run is no unit, so a keep decision on its rows stops nothing.
    """
    a, b = fx.blob(3, (200, 60)), fx.blob(5, (200, 100))
    im = fx.stack(
        fx.webtoon_page((200, 1000), seed=1), (40,), a, (20,), flat_run(30), (20,), b, (40,),
        fx.webtoon_page((200, 13000), seed=2),
    )  # fmt: skip
    sc = su.scan(save_one(tmp_path, im))
    key = next(x["sig"] for x in sc["blocks"] if x["start"] == 1040)
    kept = [
        ("block", s["sig"], "keep", 2) for s in sc["short"]
    ]  # before the change: the flat run, decided keep (now none)
    got = su.decide(sc, store(("block", key, "junk", 1), *kept))
    assert beside_rows(got)[0] == [(1170, 1270)], got["undecided"]
    assert all(u["start"] != 1120 for u in got["undecided"]), "the flat run is offered by nothing"


@budget(load="pure")
def test_a_tail_watermark_removal_is_no_anchor():
    """A decision removing 2 tail bands is a watermark: the short line above the first is not beside it."""
    got = su.decide(
        scan(blocks=[(19000, 19100, 1), (19500, 19600, 1)], short=[(18940, 18970, 11)]),
        store(("block", tsig(1), "junk", 1)),
    )
    assert got["watermarks"] == [tsig(1)], got["watermarks"]
    assert got["undecided"] == [], "no anchor: the short line is no unit offered"


@budget(load="pure")
def test_an_agreed_removal_is_an_anchor():
    """A unit other series' agreement removed is removed junk: the line beside it is offered."""

    def decide_unit(kind, sig):
        if kind == "block" and sig == tsig(1):
            return db_row(
                id=1, verdict="junk", key=sig, chain=None, decided_at=DECIDED, decider=junk_store.AGREEMENT,
                agreeing=(1, 2), agreed_in="S",
            )  # fmt: skip
        return None

    got = su.decide(scan(blocks=[(1000, 1300, 1)], short=[(1340, 1370, 11)]), decide_unit)
    assert beside_rows(got) == ([(1340, 1370)], []), got["undecided"]


@budget(load="pure")
def test_a_block_with_a_probe_decided_keep_is_not_beside():
    """A block one of whose probes a keep decides was judged in part: it is not offered as beside."""
    joins = [
        {
            "start": 1340,
            "end": 1380,
            "sig": tsig(5),
            "uniform": False,
            "rest": {"start": 1380, "end": 1440, "sig": tsig(6)},
        }
    ]
    got = su.decide(
        scan(blocks=[(1000, 1300, 1), (1340, 1440, 2, joins)]),
        store(("block", tsig(1), "junk", 1), ("probe", tsig(5), "keep", 5)),
    )
    assert beside_rows(got) == ([], [(1340, 1440)]), got["undecided"]


def tail_probe(start, end, n):
    """Return a tail block's hard-join piece [start, end) keyed tsig(n), from its join up to the block's edge."""
    return {"start": start, "end": end, "sig": tsig(n), "uniform": False, "rest": None}


@budget(load="pure")
def test_a_kept_probe_ends_the_probes_that_hold_it_and_leaves_the_block():
    """A story panel at the tail with a corner watermark and false hard joins (series 1104, chapter 63980).

    Every probe runs from the block's edge (row 19802) up to a join, so each holds or lies inside the kept one: once
    the 519-row probe is kept, the larger probes (553, 599 rows) are not offered, so no keep has to be given again for
    each next join up. The block stays undecided without probes: the keep did not judge its rows above the join.
    """
    probes = [tail_probe(19283, 19802, 21), tail_probe(19249, 19802, 22), tail_probe(19203, 19802, 23)]
    sc = scan(blocks=[(18000, 19802, 2, probes)])
    before = su.decide(sc, store())
    assert [len(u["probes"]) for u in before["undecided"] if u["kind"] == "block"] == [3], "the block with 3 probes"
    got = su.decide(sc, store(("probe", tsig(21), "keep", 91684)))
    left = [(u["start"], u["end"], u["probes"]) for u in got["undecided"] if u["kind"] == "block"]
    assert left == [(18000, 19802, [])], "a kept probe's block is left, with no probe to offer"
    both = store(("probe", tsig(21), "keep", 91684), ("block", tsig(2), "keep", 91687))
    assert su.decide(sc, both)["undecided"] == [], "a keep on the block ends it"


@budget(load="pure")
def test_a_kept_probe_leaves_the_probes_inside_it():
    """A credit strip under a hard join below a panel: the larger probe (credit and panel) kept, the credit is not.

    The keep judged the 2 together, not the credit alone: the inner probe stays offerable, the larger ones go.
    """
    probes = [tail_probe(19700, 19802, 21), tail_probe(19249, 19802, 22), tail_probe(19203, 19802, 23)]
    got = su.decide(scan(blocks=[(18000, 19802, 2, probes)]), store(("probe", tsig(22), "keep", 7)))
    left = [[p["sig"] for p in u["probes"]] for u in got["undecided"] if u["kind"] == "block"]
    assert left == [[tsig(21)]], "only the probe inside the kept one is left"


@budget(load="pure")
def test_a_short_line_removed_by_a_chained_decision_has_its_chain_tried():
    """A short line removed by a chained block decision: its chain is tried (here: no render, which fails fast)."""
    chained = db_row(id=2, verdict="junk", key=tsig(2), chain=CHAIN, decided_at=DECIDED, decider="claude")
    with pytest.raises(ValueError, match="no render"):
        su.decide(scan(short=[(1000, 1030, 2)]), lambda _kind, sig: chained if sig == tsig(2) else None)
