"""`junk redecide`, `junk undo`, `junk rows` and `junk row --where` (SPEC "Junk decisions", decision commands).

Decisions are rows of junk_decision; sightings rows of junk_seen; series carry their rules key (their first folder's
name).
"""

import json
from contextlib import closing

import numpy as np
import pytest

from manga_pipeline import cli, config, db, errors
from manga_pipeline.junk import badges, candidates, frames, redecide, review, show, store, where
from scripts.human_review import reviewed

from tests.builders import add_chapter, add_series, adopted, config_file, one, present
from tests.timing import budget

AT = "2026-11-25T00:00:00+00:00"
FAR = (0x0F0F0F0F0F0F0F0F, 0xF0F0F0F0F0F0F0F0, 0x00FF00FF00FF00FF)  # >= 32 bits apart


def key(tile):
    """Return a 1-tile signature text; tiles 1 bit apart match, 2 of FAR do not."""
    return f"{tile:016x}|0.7"


@pytest.fixture
def site(tmp_path):
    cfg = adopted(tmp_path)
    with closing(db.connect(cfg)) as conn:
        for name in ("S", "T"):
            series = add_series(conn, name)
            with db.transaction(conn):
                conn.execute("UPDATE series SET folder = %s WHERE id = %s", (f"/lib/{name}", series))  # rules key
        yield cfg, conn


def decide(conn, series_key, tile, verdict, decider="claude"):
    """Write 1 decision on a block key; return its id."""
    with db.transaction(conn):
        store.upsert(
            conn,
            [
                {
                    "series_key": series_key,
                    "kind": "block",
                    "key": key(tile),
                    "verdict": verdict,
                    "decider": decider,
                    "decided_at": "2026-11-01T00:00:00+00:00",
                    "source": None,
                }
            ],
        )
    return one(conn, "SELECT max(id) FROM junk_decision")


def seen(conn, series_key, tile, identity):
    """Record a sighting of a block key in a chapter identity of a series."""
    with db.transaction(conn):
        conn.execute(
            """INSERT INTO junk_seen (series_key, kind, key, identity, first_seen, origin)
            VALUES (%s, 'block', %s, %s, %s, 'pipeline')""",
            (series_key, key(tile), identity, AT),
        )


def active(conn):
    """Return the active decisions, every column, in id order."""
    rows = conn.execute(
        "SELECT * FROM junk_decision WHERE superseded_by IS NULL AND retired_by IS NULL ORDER BY id"
    ).fetchall()
    return [tuple(r) for r in rows]


def deciding(conn, series_key, tile):
    """Return the verdict deciding a block of tile in a series, or None."""
    row = store.Decisions(conn, series_key).decide("block", store.parse_key("block", key(tile)))
    return None if row is None else row["verdict"]


@budget(load="db")
@pytest.mark.parametrize(
    "how", ["claude row", "import row", "global with series", "global by sightings", "retire", "retire series"]
)
def test_undo_of_a_redecide_restores_the_rows_exactly(site, how):
    _cfg, conn = site
    if how == "claude row":
        row, act = decide(conn, "S", FAR[0], "junk"), None
        before = active(conn)
        act = redecide.redecide(conn, [row], "keep", AT)
    elif how == "import row":
        row = decide(conn, "S", FAR[0], "junk", "import")
        before = active(conn)
        act = redecide.redecide(conn, [row], "keep", AT)
    elif how == "global with series":
        row = decide(conn, "", FAR[0], "junk", "import")
        before = active(conn)
        act = redecide.redecide_in(conn, [row], "keep", ["S"], AT)
    elif how == "global by sightings":
        row = decide(conn, "", FAR[0], "junk", "import")
        seen(conn, "S", FAR[0] ^ 1, "c1")
        before = active(conn)
        act = redecide.redecide(conn, [row], "keep", AT)
    elif how == "retire":
        row = decide(conn, "", FAR[0], "junk", "import")
        before = active(conn)
        act = redecide.retire(conn, [row], "keep", AT)
    else:
        row = decide(conn, "S", FAR[0], "keep", "import")
        before = active(conn)
        act = redecide.retire(conn, [row], "junk", AT)
    assert active(conn) != before, "the act changed the active decisions"
    redecide.undo(conn, act, AT)
    assert active(conn) == before, "undo restores the active rows exactly: ids, deciders and every column"


@budget(load="db")
def test_redecide_refuses_all_when_one_row_is_inactive(site):
    _cfg, conn = site
    first, second = decide(conn, "S", FAR[0], "junk"), decide(conn, "S", FAR[1], "junk")
    redecide.redecide(conn, [second], "keep", AT)
    before = active(conn)
    with pytest.raises(errors.Refused, match=f"{second} is not active"):
        redecide.redecide(conn, [first, second], "keep", AT)
    assert active(conn) == before, "nothing is written"


@budget(load="db")
def test_redecide_refuses_when_another_row_of_the_other_verdict_still_decides_a_written_key(site):
    _cfg, conn = site
    first = decide(conn, "S", FAR[0], "keep")
    second = decide(conn, "S", FAR[0] ^ 1, "keep")  # near: it decides the first's key too, and keeps rank first
    before = active(conn)
    with pytest.raises(redecide.Blocked, match=f"decision {second} \\(keep\\) still decides") as refused:
        redecide.redecide(conn, [first], "junk", AT)
    assert refused.value.blockers == (second,), "the refusal carries the decision that blocks it"
    assert active(conn) == before, "a re-decision that changes nothing is refused whole"
    redecide.redecide(conn, [first, *refused.value.blockers], "junk", AT)
    assert deciding(conn, "S", FAR[0]) == "junk", "re-decided with its blockers in 1 act: accepted"


@budget(load="db")
def test_redecide_refusal_names_every_decision_that_still_decides_a_written_key(site):
    _cfg, conn = site
    flipped = [decide(conn, "S", FAR[0], "keep"), decide(conn, "S", FAR[1], "keep")]
    near = [decide(conn, "S", FAR[0] ^ 1, "keep"), decide(conn, "S", FAR[1] ^ 1, "keep")]  # 1 per written key
    with pytest.raises(redecide.Blocked) as refused:
        redecide.redecide(conn, flipped, "junk", AT)
    assert refused.value.blockers == tuple(near), "every blocker is named, not only the first"
    assert all(f"decision {i} (keep)" in str(refused.value) for i in near), "the message lists them all"


@budget(load="db")
def test_redecide_of_2_near_keeps_to_junk_together_is_accepted(site):
    _cfg, conn = site
    rows = [decide(conn, "S", FAR[0], "keep"), decide(conn, "S", FAR[0] ^ 1, "keep")]
    redecide.redecide(conn, rows, "junk", AT)
    assert deciding(conn, "S", FAR[0]) == "junk", "both re-decided together: junk decides"


@budget(load="db")
def test_redecide_global_with_series_writes_series_rows_and_keeps_the_global(site):
    _cfg, conn = site
    g = decide(conn, "", FAR[0], "junk", "import")
    redecide.redecide_in(conn, [g], "keep", ["S"], AT)
    assert deciding(conn, "S", FAR[0]) == "keep", "S opts out"
    assert deciding(conn, "T", FAR[0]) == "junk", "the global junk stays for T"


@budget(load="db")
def test_redecide_global_retire_reopens_its_units_as_candidates(site):
    _cfg, conn = site
    g = decide(conn, "", FAR[0], "junk", "import")
    redecide.retire(conn, [g], "keep", AT)
    assert deciding(conn, "S", FAR[0]) is None, "retired: nothing decides its units, so they become candidates"


@budget(load="db")
def test_redecide_global_junk_discovers_series_from_sightings(site):
    _cfg, conn = site
    g = decide(conn, "", FAR[0], "junk", "import")
    seen(conn, "S", FAR[0] ^ 1, "c1")
    redecide.redecide(conn, [g], "keep", AT)
    keeps = conn.execute(
        "SELECT series_key FROM junk_decision WHERE verdict = 'keep' AND retired_by IS NULL ORDER BY id"
    ).fetchall()
    assert [r[0] for r in keeps] == ["S"], "a keep in the series whose sightings it decided, none in T"
    assert deciding(conn, "T", FAR[0]) is None, "the global junk is retired"


@budget(load="db")
def test_redecide_global_with_no_sighting_is_refused(site):
    _cfg, conn = site
    g = decide(conn, "", FAR[0], "junk", "import")
    with pytest.raises(errors.Refused, match="decides no sighted unit"):
        redecide.redecide(conn, [g], "keep", AT)


@budget(load="db")
def test_redecide_global_keep_to_junk_only_retires(site):
    _cfg, conn = site
    g = decide(conn, "", FAR[0], "keep", "import")
    redecide.redecide(conn, [g], "junk", AT)
    assert one(conn, "SELECT count(*) FROM junk_decision") == 1, "nothing is written"
    assert deciding(conn, "S", FAR[0]) is None, "the global keep is retired"


@budget(load="db")
def test_redecide_refuses_series_with_retire_and_options_on_a_series_row(site, tmp_path, capsys):
    cfg, conn = site
    g = decide(conn, "", FAR[0], "junk", "import")
    s = decide(conn, "S", FAR[1], "junk")
    path = str(config_file(tmp_path, cfg))
    args = ["--config", path, "junk", "redecide", str(g), "keep", "--series", "S", "--retire"]
    assert cli.main(args) == 2, "--series with --retire is refused"
    assert "go apart" in capsys.readouterr().err, "the refusal says why"
    with pytest.raises(errors.Refused, match="own: re-decide it without --series"):
        redecide.redecide_in(conn, [s], "keep", ["S"], AT)
    with pytest.raises(errors.Refused, match="no series has"):
        redecide.redecide_in(conn, [g], "keep", ["Nope"], AT)


@budget(load="db")
def test_undo_refuses_an_undone_act_an_undo_and_an_act_changed_since(site):
    _cfg, conn = site
    row = decide(conn, "S", FAR[0], "junk")
    act = redecide.redecide(conn, [row], "keep", AT)
    written = one(conn, "SELECT max(id) FROM junk_decision")
    later = redecide.redecide(conn, [written], "junk", AT)
    with pytest.raises(errors.Refused, match="has changed since"):
        redecide.undo(conn, act, AT)
    undo = redecide.undo(conn, later, AT)
    with pytest.raises(errors.Refused, match="undone already"):
        redecide.undo(conn, later, AT)
    with pytest.raises(errors.Refused, match="is an undo"):
        redecide.undo(conn, undo, AT)
    redecide.undo(conn, act, AT)
    assert deciding(conn, "S", FAR[0]) == "junk", "with the later act undone, the first is undone too"


@budget(load="db")
def test_where_lists_the_identities_whose_sightings_a_row_decides(site):
    _cfg, conn = site
    g = decide(conn, "", FAR[0], "junk", "import")
    seen(conn, "S", FAR[0] ^ 1, "c1")
    seen(conn, "T", FAR[0], "c7")
    seen(conn, "T", FAR[1], "c8")  # another unit
    decide(conn, "T", FAR[0], "keep")  # T's own keep decides its sighting, not the global
    units = where.decided_by(conn, present(store.get(conn, g)))
    assert units == [where.Unit("S", "c1", "block")], "the units the global decides now, by series and identity"
    assert where.decided_by(conn, present(store.get(conn, g)), ["T"]) == [], "--series narrows a global's search"


@budget(load="db")
def test_rows_lists_history_with_states_and_acts(site, tmp_path, capsys):
    cfg, conn = site
    row = decide(conn, "S", FAR[0], "junk")
    act = redecide.redecide(conn, [row], "keep", AT)
    path = str(config_file(tmp_path, cfg))
    capsys.readouterr()
    assert cli.main(["--config", path, "junk", "rows", "S"]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert lines[0].split("\t")[7:9] == [f"retired by act {act}", f"acts: retired {act}"], (
        "the old row: retired, its act"
    )
    assert lines[1].split("\t")[7:9] == ["active", f"acts: wrote {act}"], "the new row: active, written by the act"


@budget(load="db")
def test_redecide_carries_the_images_and_row_prints_them(site, tmp_path, capsys):
    cfg, conn = site
    row = decide(conn, "S", FAR[0], "junk")
    with db.transaction(conn):
        conn.execute("UPDATE junk_decision SET images = 'S-a-1' WHERE id = %s", (row,))
    kept = config.abs_path(cfg["paths"]["candidates"]) / candidates.DECIDED / "S-a-1"
    kept.mkdir(parents=True)
    redecide.redecide(conn, [row], "keep", AT)
    new = one(conn, "SELECT max(id) FROM junk_decision")
    assert one(conn, "SELECT images FROM junk_decision WHERE id = %s", (new,)) == "S-a-1", "the new row keeps them"
    path = str(config_file(tmp_path, cfg))
    capsys.readouterr()
    assert cli.main(["--config", path, "junk", "row", str(new)]) == 0
    assert str(kept / "unit.png") in capsys.readouterr().out, "junk row prints the kept images' paths"


@budget(load="db")
def test_redecide_refuses_an_unknown_a_twice_named_or_a_same_verdict_decision(site):
    _cfg, conn = site
    row = decide(conn, "S", FAR[0], "junk")
    for ids, verdict, why in (
        ([999], "keep", "no junk decision 999"),
        ([row, row], "keep", "named twice"),
        ([row], "junk", "is junk already"),
    ):
        with pytest.raises(errors.Refused, match=why):
            redecide.redecide(conn, ids, verdict, AT)
    g = decide(conn, "", FAR[1], "junk", "import")
    with pytest.raises(errors.Refused, match="series is named twice"):
        redecide.redecide_in(conn, [g], "keep", ["S", "S"], AT)


@budget(load="db")
def test_redecide_in_refuses_a_series_with_its_own_decision_on_the_key(site):
    _cfg, conn = site
    g = decide(conn, "", FAR[0], "junk", "import")
    own = decide(conn, "S", FAR[0], "junk")
    with pytest.raises(errors.Refused, match=f"its own decision {own}"):
        redecide.redecide_in(conn, [g], "keep", ["S"], AT)


@budget(load="db")
def test_undo_refuses_an_unknown_act(site):
    _cfg, conn = site
    with pytest.raises(errors.Refused, match="no junk act 999"):
        redecide.undo(conn, 999, AT)


@budget(load="db")
def test_the_commands_through_the_cli(site, tmp_path, capsys):
    cfg, conn = site
    g = decide(conn, "", FAR[0], "junk", "import")
    seen(conn, "S", FAR[0] ^ 1, "c1")
    path = str(config_file(tmp_path, cfg))
    capsys.readouterr()
    assert cli.main(["--config", path, "junk", "row", str(g), "--where"]) == 0
    assert "  S\tc1\tblock" in capsys.readouterr().out, "--where names the series, identity and kind"
    assert cli.main(["--config", path, "junk", "row", str(g), "--series", "S"]) == 2, "--series goes with --where"
    assert cli.main(["--config", path, "junk", "row", str(g), "--where", "--series", "Nope"]) == 2, "unknown series"
    assert cli.main(["--config", path, "junk", "rows", "Nope"]) == 2, "rows of an unknown series is refused"
    capsys.readouterr()
    assert cli.main(["--config", path, "junk", "redecide", str(g), "keep"]) == 0
    act = capsys.readouterr().out.split()[2].rstrip(":")
    assert cli.main(["--config", path, "junk", "undo", act]) == 0
    assert deciding(conn, "S", FAR[0]) == "junk", "the act is undone through the CLI"
    capsys.readouterr()
    assert cli.main(["--config", path, "junk", "rows"]) == 0
    assert len(capsys.readouterr().out.strip().splitlines()) == 2, "every decision, history included"


@budget(load="db")
def test_row_says_when_no_images_are_kept_or_they_are_missing(site, tmp_path, capsys):
    cfg, conn = site
    row = decide(conn, "S", FAR[0], "junk")
    path = str(config_file(tmp_path, cfg))
    capsys.readouterr()
    assert cli.main(["--config", path, "junk", "row", str(row)]) == 0
    assert "no images kept" in capsys.readouterr().out, "a decision with no images says so"
    with db.transaction(conn):
        conn.execute("UPDATE junk_decision SET images = 'gone-1' WHERE id = %s", (row,))
    assert cli.main(["--config", path, "junk", "row", str(row)]) == 0
    assert "images missing: gone-1" in capsys.readouterr().out, "a folder gone from the share is named"


CARD = '{"above":[{"ref":[["S","c",0]],"segments":[{"kind":"edge"}],"src":null}]}'  # a held block row's card


@budget(load="db")
def test_a_chained_block_redecided_keep_has_no_chain_and_undo_brings_it_back(site):
    _cfg, conn = site
    with db.transaction(conn):
        act = store.new_act(conn, "test", AT)
        row = store.write(
            conn,
            [
                {
                    "series_key": "S",
                    "kind": "block",
                    "key": key(FAR[0]),
                    "verdict": "junk",
                    "decider": "import",
                    "decided_at": AT,
                    "source": None,
                    "chain": CARD,
                }
            ],
            act,
        )[0]
    keep = redecide.redecide(conn, [row], "keep", AT)
    assert one(conn, "SELECT chain FROM junk_decision WHERE written_by = %s", (keep,)) is None, "a keep has no chain"
    redecide.undo(conn, keep, AT)
    assert one(conn, "SELECT chain FROM junk_decision WHERE id = %s AND retired_by IS NULL", (row,)) == CARD


@budget(load="db")
def test_redecide_refuses_a_cut_decision(site, tmp_path, capsys):
    cfg, conn = site
    cut: store.Decision = {
        "series_key": "S",
        "kind": "cut",
        "key": "c1d84387cf25a7a5|0.5",
        "verdict": "junk",
        "decider": "import",
        "decided_at": AT,
        "source": None,
        "chain": '{"below":[{"ref":[["S","c",0]],"segments":[{"h":0.5,"kind":"cut","tiles":"c1d84387cf25a7a5"}],'
        '"src":{"file":"a.cbz","sha256":"' + "ab" * 32 + '"}}]}',
    }
    with db.transaction(conn):
        row = store.write(conn, [cut], store.new_act(conn, "test", AT))[0]
    args = ["--config", str(config_file(tmp_path, cfg)), "junk", "redecide", str(row), "keep"]
    assert cli.main(args) == 2, "a cut decision is refused"
    assert "is a cut decision" in capsys.readouterr().err, "the refusal says why"
    with pytest.raises(errors.Refused, match="is a cut decision"):
        redecide.redecide(conn, [row], "junk", AT)  # named before "junk already"


# ---------------------------------------------------------------- agreement: its reach and D12 (b) (plan phase-10-6)


def more_series(conn, *names):
    """Add series with these rules keys."""
    for name in names:
        series = add_series(conn, name)
        with db.transaction(conn):
            conn.execute("UPDATE series SET folder = %s WHERE id = %s", (f"/lib/{name}", series))


@budget(load="db")
def test_junk_row_where_lists_the_series_an_agreement_reaches(site, tmp_path, capsys):
    cfg, conn = site
    more_series(conn, "U")
    s, _t = decide(conn, "S", FAR[0], "junk"), decide(conn, "T", FAR[0] ^ 1, "junk")
    seen(conn, "S", FAR[0], "c1")
    seen(conn, "T", FAR[0], "c2")  # T's own decision decides it: no agreement in T
    seen(conn, "U", FAR[0] ^ 1, "c3")  # S and T agree in U
    seen(conn, "U", FAR[1], "c4")  # another unit
    want = [where.Unit("S", "c1", "block"), where.Unit("U", "c3", "block")]
    assert where.decided_by(conn, present(store.get(conn, s))) == want, "its series, and U where it agrees"
    path = str(config_file(tmp_path, cfg))
    capsys.readouterr()
    assert cli.main(["--config", path, "junk", "row", str(s), "--where"]) == 0
    assert "  U\tc3\tblock" in capsys.readouterr().out, "--where names the series an agreement reaches"


@budget(load="db")
def test_redecide_series_writes_a_decision_in_another_series_and_undo_retires_it(site):
    _cfg, conn = site
    more_series(conn, "U", "V")
    s = decide(conn, "S", FAR[0], "junk")
    decide(conn, "T", FAR[0], "junk")
    assert deciding(conn, "U", FAR[0]) == "junk", "S and T agree in U"
    act = redecide.redecide_in(conn, [s], "keep", ["U"], AT)
    assert deciding(conn, "U", FAR[0]) == "keep", "U opts out with a keep of its own"
    assert deciding(conn, "S", FAR[0]) == "junk", "S's decision stays"
    assert deciding(conn, "V", FAR[0]) is None, "U's keep vetoes the agreement everywhere"
    redecide.undo(conn, act, AT)
    assert deciding(conn, "U", FAR[0]) == "junk", "undo retires U's decision: the agreement is back"


@budget(load="db")
def test_redecide_series_refuses_the_rows_own_series_and_a_series_holding_the_key_but_allows_piece(site):
    _cfg, conn = site
    more_series(conn, "U")
    s = decide(conn, "S", FAR[0], "junk")
    held = decide(conn, "U", FAR[0], "junk")
    with db.transaction(conn):
        store.upsert(
            conn,
            [
                {
                    "series_key": "S",
                    "kind": "piece",
                    "key": key(FAR[1]),
                    "verdict": "junk",
                    "decider": "claude",
                    "decided_at": AT,
                    "source": None,
                }
            ],
        )
    piece = one(conn, "SELECT max(id) FROM junk_decision")
    before = active(conn)
    for ids, series, why in (
        ([s], ["S"], "own: re-decide it without --series"),
        ([s], ["U"], f"its own decision {held}"),
    ):
        with pytest.raises(errors.Refused, match=why):
            redecide.redecide_in(conn, ids, "keep", series, AT)
    assert active(conn) == before, "nothing is written"
    redecide.redecide_in(conn, [piece], "keep", ["T"], AT)
    got = store.Decisions(conn, "T").decide("piece", store.parse_key("piece", key(FAR[1])))
    assert got is not None
    assert got["verdict"] == "keep"


@budget(load="db")
def test_redecide_series_refuses_2_rows_on_1_key_for_1_series(site):
    _cfg, conn = site
    more_series(conn, "U")
    s, t = decide(conn, "S", FAR[0], "junk"), decide(conn, "T", FAR[0], "junk")
    before = active(conn)
    with pytest.raises(errors.Refused, match=f"junk decisions {s} and {t} are on 1 key"):
        redecide.redecide_in(conn, [s, t], "keep", ["U"], AT)
    assert active(conn) == before, "refused before any write"


# ---------------------------------------------------------------- A24: page keeps over a frame junk


PAGE_SIG = key(FAR[2])
FRAME = frames.key_text(frames.Frame(np.full(frames.CELLS * 3, 100, np.uint8), 1.42))


def page_chapter(conn, series_key, identity):
    """Add a waiting junk chapter of series series_key with a stored page scan: edge page 5 is PAGE_SIG and FRAME."""
    (series_id,) = conn.execute("SELECT id FROM series WHERE rules_key = %s", (series_key,)).fetchone()
    chapter = add_chapter(conn, series_id, identity, "junk", number=1)
    edges = [{"page": i, "sig": None, "frame": None} for i in (0, 1, 3, 4)]
    scan = {"layout": "pages", "split": False, "edges": [*edges, {"page": 5, "sig": PAGE_SIG, "frame": FRAME}]}
    with db.transaction(conn):
        conn.execute("UPDATE chapter SET status = 'waiting', waiting_on = 'junk_decision' WHERE id = %s", (chapter,))
        conn.execute(
            """INSERT INTO junk_scan (chapter_id, series_id, content_digest, scan, scanned_at, candidates)
            VALUES (%s, %s, 'd', %s, %s, '[]')""",
            (chapter, series_id, json.dumps(scan), AT),
        )
    return chapter


def write(conn, series_key, kind, key_text, verdict):
    """Write 1 decision; return its id."""
    with db.transaction(conn):
        store.upsert(
            conn,
            [
                {
                    "series_key": series_key,
                    "kind": kind,
                    "key": key_text,
                    "verdict": verdict,
                    "decider": "import" if series_key == store.GLOBAL else "claude",  # globals come from the import
                    "decided_at": AT,
                    "source": None,
                }
            ],
        )
    return one(conn, "SELECT max(id) FROM junk_decision")


def frame_candidate(conn, series_key, chapter):
    """Add an open frame candidate on FRAME that chapter waits on; return its id."""
    with db.transaction(conn):
        cid = one(
            conn,
            """INSERT INTO junk_candidate (series_key, kind, key, reason, folder, created_at)
            VALUES (%s, 'frame', %s, 'recurs', 'f', %s) RETURNING id""",
            (series_key, FRAME, AT),
        )
        conn.execute("UPDATE junk_scan SET candidates = %s WHERE chapter_id = %s", (json.dumps([cid]), chapter))
    return cid


@budget(load="db")
@pytest.mark.parametrize("keep_rest", [False, True], ids=["decide", "keep-rest"])
def test_decide_and_keep_rest_warn_of_page_keeps_overriding_a_frame_junk(site, keep_rest):
    cfg, conn = site
    chapter = page_chapter(conn, "S", "c1")
    keep = write(conn, "S", "page", PAGE_SIG, "keep")
    cid = frame_candidate(conn, "S", chapter)
    if keep_rest:
        review.listing(conn, cfg, "r1")
        _kept, got = review.decide_junk_keeping_rest(conn, [cid], "r1", AT)
    else:
        got = review.decide(conn, [cid], "junk", None, AT)
    frame = one(conn, "SELECT id FROM junk_decision WHERE kind = 'frame'")
    assert got == [review.Override(frame, keep, "S", chapter, 5, ())], "the page keep that ranks first on page 5"
    assert "junk redecide" in review.override_text(got[0]), "the warning says how to lift it"


@budget(load="db")
def test_junk_row_lists_the_page_keeps_overriding_a_global_frame_junk_in_every_series(site, tmp_path, capsys):
    cfg, conn = site
    more_series(conn, "U")
    chapters = {s: page_chapter(conn, s, f"c-{s}") for s in ("S", "T", "U")}
    keeps = {s: write(conn, s, "page", PAGE_SIG, "keep") for s in ("S", "T")}  # U has none: S and T agree there
    g = write(conn, "", "frame", FRAME, "junk")
    got = review.page_keeps_over(conn, [present(store.get(conn, g))])
    want = [review.Override(g, keeps[s], s, chapters[s], 5, ()) for s in ("S", "T")]
    agreed = (keeps["S"], keeps["T"])
    want.append(review.Override(g, keeps["T"], "U", chapters["U"], 5, agreed))  # the stand-in: the newest keep
    assert f"junk redecide {keeps['S']} junk --series U opts this series out" in review.override_text(want[-1]), (
        "an agreed keep is lifted in U alone: S's own keep is not changed"
    )
    assert got == want, "each series' own page keep, and in U the agreed keep: each ranks before a global junk"
    path = str(config_file(tmp_path, cfg))
    capsys.readouterr()
    assert cli.main(["--config", path, "junk", "row", str(g)]) == 0
    out = capsys.readouterr().out
    assert all(review.override_text(o) in out for o in want), out


@budget(load="db")
def test_keep_rest_counts_a_page_keep_it_writes_over_the_frame_junk(site):
    """--keep-rest keeps the page candidate the review listed: that keep overrides the frame junk written with it."""
    cfg, conn = site
    chapter = page_chapter(conn, "S", "c1")
    cid = frame_candidate(conn, "S", chapter)
    with db.transaction(conn):
        page = one(
            conn,
            """INSERT INTO junk_candidate (series_key, kind, key, reason, folder, created_at)
            VALUES ('S', 'page', %s, 'recurs', 'p', %s) RETURNING id""",
            (PAGE_SIG, AT),
        )
        conn.execute("UPDATE junk_scan SET candidates = %s WHERE chapter_id = %s", (json.dumps([cid, page]), chapter))
    review.listing(conn, cfg, "r1")
    kept, got = review.decide_junk_keeping_rest(conn, [cid], "r1", AT)
    assert [r["id"] for r in kept] == [page], "the page candidate is kept as the rest"
    keep = one(conn, "SELECT id FROM junk_decision WHERE kind = 'page'")
    frame = one(conn, "SELECT id FROM junk_decision WHERE kind = 'frame'")
    assert got == [review.Override(frame, keep, "S", chapter, 5, ())], "the keep written by --keep-rest counts"


@budget(load="db")
def test_junk_decide_through_the_cli_prints_the_page_keep_warning(site, tmp_path, capsys):
    cfg, conn = site
    chapter = page_chapter(conn, "S", "c1")
    keep = write(conn, "S", "page", PAGE_SIG, "keep")
    cid = frame_candidate(conn, "S", chapter)
    path = str(config_file(tmp_path, cfg))
    capsys.readouterr()
    assert cli.main(["--config", path, "junk", "decide", str(cid), "junk"]) == 0
    captured = capsys.readouterr()
    assert f"page keep {keep} keeps series 'S' chapter {chapter} page 5" in captured.out + captured.err, captured


@budget(load="db")
def test_junk_decide_batch_through_the_cli_prints_the_page_keep_warning(site, tmp_path, capsys):
    """CLI junk decide --batch logs overriding page keeps on frame junk decisions."""
    cfg, conn = site
    chapter = page_chapter(conn, "S", "c1")
    keep = write(conn, "S", "page", PAGE_SIG, "keep")
    cid = frame_candidate(conn, "S", chapter)
    path = str(config_file(tmp_path, cfg))
    capsys.readouterr()
    assert cli.main(["--config", path, "junk", "decide", "--batch", f"{cid}:junk"]) == 0
    captured = capsys.readouterr()
    assert f"page keep {keep} keeps series 'S' chapter {chapter} page 5" in captured.out + captured.err, captured


@budget(load="db")
def test_redecide_series_on_a_series_decision_through_the_cli(site, tmp_path, capsys):
    cfg, conn = site
    more_series(conn, "U")
    s = decide(conn, "S", FAR[0], "junk")
    decide(conn, "T", FAR[0], "junk")
    path = str(config_file(tmp_path, cfg))
    capsys.readouterr()
    assert cli.main(["--config", path, "junk", "redecide", str(s), "keep", "--series", "U"]) == 0
    assert deciding(conn, "U", FAR[0]) == "keep", "U opts out of S and T's agreement through the CLI"
    assert deciding(conn, "S", FAR[0]) == "junk", "S's decision stays"


@budget(load="db")
def test_junk_undo_reverts_an_ml_act_cleanly_without_creating_a_keep(site):
    _cfg, conn = site
    with db.transaction(conn):
        act = store.new_act(conn, "ml auto-junk chapter 1", AT)
        store.write(
            conn,
            [
                {
                    "series_key": "S",
                    "kind": "block",
                    "key": key(FAR[0]),
                    "verdict": "junk",
                    "decider": "ml",
                    "decided_at": AT,
                    "source": None,
                }
            ],
            act,
        )
    assert deciding(conn, "S", FAR[0]) == "junk"
    redecide.undo(conn, act, AT)
    assert deciding(conn, "S", FAR[0]) is None, "undoing an ml act leaves the key undecided, not kept"


@budget(load="db")
def test_retire_series_keep_through_cli_writes_nothing_reopens_unit_and_undo_restores_it(site, tmp_path, capsys):
    """CLI junk redecide --retire retires a series keep without writing; rows shows it and undo restores it."""
    cfg, conn = site
    row = decide(conn, "S", FAR[0], "keep", "import")
    before = active(conn)
    path = str(config_file(tmp_path, cfg))
    capsys.readouterr()
    assert cli.main(["--config", path, "junk", "redecide", str(row), "junk", "--retire"]) == 0, (
        "retiring a series keep succeeds"
    )
    act = capsys.readouterr().out.split()[2].rstrip(":")
    assert one(conn, "SELECT count(*) FROM junk_decision") == 1, "nothing is written"
    assert deciding(conn, "S", FAR[0]) is None, "retired keep leaves the unit undecided so it becomes a candidate"
    assert cli.main(["--config", path, "junk", "rows", "S"]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 1, "only the retired row exists"
    assert lines[0].split("\t")[7:9] == [f"retired by act {act}", f"acts: retired {act}"], (
        "junk rows shows the row retired by the act"
    )
    assert cli.main(["--config", path, "junk", "undo", act]) == 0, "junk undo reverses the retire act"
    assert active(conn) == before, "undo restores the retired series keep exactly"


@budget(load="db")
def test_retire_series_keep_lets_other_series_agreement_decide_again(site):
    """Retiring a series keep lets other series' agreement decide the key again until undo."""
    _cfg, conn = site
    more_series(conn, "U")
    decide(conn, "T", FAR[0], "junk")
    decide(conn, "U", FAR[0], "junk")
    own = decide(conn, "S", FAR[0], "keep", "import")
    assert deciding(conn, "S", FAR[0]) == "keep", "series keep ranks first before retire"
    act = redecide.retire(conn, [own], "junk", AT)
    hit = store.Decisions(conn, "S").decide("block", store.parse_key("block", key(FAR[0])))
    assert hit is not None, "agreement decides the key once the series keep is retired"
    assert (hit["verdict"], hit["decider"]) == ("junk", store.AGREEMENT), "agreed junk decides the retired key"
    redecide.undo(conn, act, AT)
    assert deciding(conn, "S", FAR[0]) == "keep", "undo puts the series keep back on top"


@budget(load="db")
def test_retire_series_keep_lets_global_decision_decide_again(site):
    """Retiring a series keep lets a global decision decide the key again until undo."""
    _cfg, conn = site
    decide(conn, "", FAR[0], "junk", "import")
    own = decide(conn, "S", FAR[0], "keep", "import")
    assert deciding(conn, "S", FAR[0]) == "keep", "series keep ranks first before retire"
    act = redecide.retire(conn, [own], "junk", AT)
    hit = store.Decisions(conn, "S").decide("block", store.parse_key("block", key(FAR[0])))
    assert hit is not None, "global decision decides the key once the series keep is retired"
    assert (hit["verdict"], hit["series_key"]) == ("junk", store.GLOBAL), "global junk decides the retired key"
    redecide.undo(conn, act, AT)
    assert deciding(conn, "S", FAR[0]) == "keep", "undo puts the series keep back on top"


@budget(load="db")
def test_retire_series_ml_row_stops_ml_auto_junk_on_matching_keys(site):
    """Retiring a series ml decision leaves the key undecided and records it for ml_retired_matching."""
    _cfg, conn = site
    with db.transaction(conn):
        ml_act = store.new_act(conn, "ml auto-junk chapter 1", AT)
        ml_row = store.write(
            conn,
            [
                {
                    "series_key": "S",
                    "kind": "block",
                    "key": key(FAR[0]),
                    "verdict": "junk",
                    "decider": "ml",
                    "decided_at": AT,
                    "source": None,
                }
            ],
            ml_act,
        )[0]
    assert not store.ml_retired_matching(conn, "S", "block", key(FAR[0] ^ 1)), "active ml row is not retired"
    redecide.retire(conn, [ml_row], "keep", AT)
    assert deciding(conn, "S", FAR[0]) is None, "retired ml row no longer decides the key"
    assert store.ml_retired_matching(conn, "S", "block", key(FAR[0] ^ 1)), (
        "retired ml row stops ML auto-junk on matching keys"
    )


@budget(load="db")
def test_retire_refuses_cut_inactive_unknown_same_verdict_twice_named_and_series_option(site, tmp_path, capsys):
    """Retiring a series decision keeps every refusal: cut, inactive, unknown, same verdict, duplicate, --series."""
    cfg, conn = site
    row = decide(conn, "S", FAR[0], "keep", "import")
    inactive = decide(conn, "S", FAR[1], "keep", "import")
    redecide.retire(conn, [inactive], "junk", AT)
    cut: store.Decision = {
        "series_key": "S",
        "kind": "cut",
        "key": "c1d84387cf25a7a5|0.5",
        "verdict": "junk",
        "decider": "import",
        "decided_at": AT,
        "source": None,
        "chain": '{"below":[{"ref":[["S","c",0]],"segments":[{"h":0.5,"kind":"cut","tiles":"c1d84387cf25a7a5"}],'
        '"src":{"file":"a.cbz","sha256":"' + "ab" * 32 + '"}}]}',
    }
    with db.transaction(conn):
        cut_row = store.write(conn, [cut], store.new_act(conn, "test", AT))[0]
    with pytest.raises(errors.Refused, match="is a cut decision"):
        redecide.retire(conn, [cut_row], "keep", AT)
    with pytest.raises(errors.Refused, match=f"{inactive} is not active"):
        redecide.retire(conn, [inactive], "junk", AT)
    with pytest.raises(errors.Refused, match="no junk decision 999"):
        redecide.retire(conn, [999], "junk", AT)
    with pytest.raises(errors.Refused, match="is keep already"):
        redecide.retire(conn, [row], "keep", AT)
    with pytest.raises(errors.Refused, match="named twice"):
        redecide.retire(conn, [row, row], "junk", AT)
    path = str(config_file(tmp_path, cfg))
    capsys.readouterr()
    args = ["--config", path, "junk", "redecide", str(row), "junk", "--series", "T", "--retire"]
    assert cli.main(args) == 2, "--series with --retire on a series row is refused"
    err = capsys.readouterr().err
    assert "go apart" in err, "the refusal explains that --series and --retire go apart"
    assert "global" not in err.lower(), "the refusal message no longer restricts --retire to global decisions"


# ---------------------------------------------------------------- the no-train mark (plan human-review, Plan A)

CUT_DECISION: store.Decision = {
    "series_key": "S",
    "kind": "cut",
    "key": "c1d84387cf25a7a5|0.5",
    "verdict": "junk",
    "decider": "import",
    "decided_at": AT,
    "source": None,
    "chain": '{"below":[{"ref":[["S","c",0]],"segments":[{"h":0.5,"kind":"cut","tiles":"c1d84387cf25a7a5"}],'
    '"src":{"file":"a.cbz","sha256":"' + "ab" * 32 + '"}}]}',
}


def columns(conn, decision):
    """Return a decision's columns but those an act sets: id, written_by, the tags and the history links."""
    row = conn.execute("SELECT * FROM junk_decision WHERE id = %s", (decision,)).fetchone()
    drop = {"id", "written_by", "tags", "superseded_by", "retired_by"}
    return {k: v for k, v in dict(row).items() if k not in drop}


@budget(load="db")
def test_no_train_writes_an_exact_copy_with_the_mark_and_undo_restores_it(site):
    _cfg, conn = site
    with db.transaction(conn):
        act = store.new_act(conn, "test", AT)
        row = store.write(
            conn,
            [
                {
                    "series_key": "S",
                    "kind": "block",
                    "key": key(FAR[0]),
                    "verdict": "junk",
                    "decider": "import",
                    "decided_at": "2026-10-01T00:00:00+00:00",
                    "source": "bulk record",
                    "images": "S-block-1",
                    "chain": CARD,
                    "bundle": True,
                }
            ],
            act,
        )[0]
    before = active(conn)
    mark = redecide.no_train(conn, [row], AT)
    copy = one(conn, "SELECT id FROM junk_decision WHERE written_by = %s", (mark,))
    assert columns(conn, copy) == columns(conn, row), (
        "every column but the mark is copied: chain, decider, date, source"
    )
    assert one(conn, "SELECT 'no-train' = ANY(tags) FROM junk_decision WHERE id = %s", (copy,)), (
        "the copy carries the mark"
    )
    assert one(conn, "SELECT retired_by FROM junk_decision WHERE id = %s", (row,)) == mark, "the old row is retired"
    assert deciding(conn, "S", FAR[0]) == "junk", "the marked decision still decides its units"
    redecide.undo(conn, mark, AT)
    assert active(conn) == before, "undo restores the unmarked decision exactly"


@budget(load="db")
def test_no_train_clear_writes_an_unmarked_copy(site):
    _cfg, conn = site
    row = decide(conn, "S", FAR[0], "keep")
    redecide.no_train(conn, [row], AT)
    marked = one(conn, "SELECT id FROM junk_decision WHERE 'no-train' = ANY(tags) AND retired_by IS NULL")
    cleared = redecide.no_train(conn, [marked], AT, clear=True)
    copy = one(conn, "SELECT id FROM junk_decision WHERE written_by = %s", (cleared,))
    assert not one(conn, "SELECT 'no-train' = ANY(tags) FROM junk_decision WHERE id = %s", (copy,)), (
        "--clear writes it unmarked"
    )
    assert columns(conn, copy) == columns(conn, row), "the rest is the original's"


@budget(load="db")
def test_no_train_refuses_ml_cut_already_unknown_inactive_and_repeated_ids(site):
    _cfg, conn = site
    plain = decide(conn, "S", FAR[0], "junk")
    ml = decide(conn, "S", FAR[1], "junk", "ml")
    gone = decide(conn, "S", FAR[2], "junk")
    redecide.redecide(conn, [gone], "keep", AT)
    marked = decide(conn, "T", FAR[0], "keep")
    redecide.no_train(conn, [marked], AT)
    marked = one(conn, "SELECT id FROM junk_decision WHERE 'no-train' = ANY(tags) AND retired_by IS NULL")
    with db.transaction(conn):
        cut = store.write(conn, [CUT_DECISION], store.new_act(conn, "test", AT))[0]
    before = active(conn)
    for ids, clear, why in [
        ([ml], False, "is an ml decision"),
        ([cut], False, "is a cut decision"),
        ([plain, plain], False, "named twice"),
        ([999_999], False, "no junk decision"),
        ([gone], False, "is not active"),
        ([marked], False, "marked no-train already"),
        ([plain], True, "unmarked no-train already"),
        ([plain, marked], False, "marked no-train already"),
    ]:
        with pytest.raises(errors.Refused, match=why):
            redecide.no_train(conn, ids, AT, clear=clear)
    assert active(conn) == before, "a refusal writes nothing"


@budget(load="db")
def test_a_decision_written_in_a_marked_ones_place_carries_the_mark(site):
    _cfg, conn = site
    claimed = decide(conn, "S", FAR[0], "junk")
    redecide.no_train(conn, [claimed], AT)
    marked = one(conn, "SELECT id FROM junk_decision WHERE 'no-train' = ANY(tags) AND retired_by IS NULL")
    act = redecide.redecide(conn, [marked], "keep", AT)
    assert one(conn, "SELECT 'no-train' = ANY(tags) FROM junk_decision WHERE written_by = %s", (act,)), (
        "redecide carries the mark"
    )
    imported = decide(conn, "S", FAR[1], "junk", "import")
    redecide.no_train(conn, [imported], AT)  # the copy stays an import, written by the act
    claude = decide(conn, "S", FAR[1], "junk")
    assert one(conn, "SELECT 'no-train' = ANY(tags) FROM junk_decision WHERE id = %s", (claude,)), (
        "a superseding decision keeps it"
    )


@budget(load="db")
def test_no_train_through_the_cli_and_row_and_show_name_the_mark(site, tmp_path, capsys):
    cfg, conn = site
    row = decide(conn, "S", FAR[0], "junk")
    path = str(config_file(tmp_path, cfg))
    capsys.readouterr()
    assert cli.main(["--config", path, "junk", "no-train", str(row)]) == 0
    act = capsys.readouterr().out.split()[2].rstrip(":")
    copy = one(conn, "SELECT id FROM junk_decision WHERE written_by = %s", (int(act),))
    assert cli.main(["--config", path, "junk", "row", str(copy)]) == 0
    assert "\tno-train" in capsys.readouterr().out, "junk row prints the mark"
    info: candidates.CandidateInfo = {"series": "S", "kind": "block", "reason": "", "text": "", "chapters": 1}
    cited = show.cited_lines(cfg, conn, {**info, "cited": [row]})
    assert f"no-train set: written again as decision {copy};" in cited[0], "a cited decision names its marked copy"
    assert cli.main(["--config", path, "junk", "no-train", str(copy)]) == 2, "marking a marked decision is refused"
    assert cli.main(["--config", path, "junk", "no-train", str(copy), "--clear"]) == 0
    cleared = one(conn, "SELECT id FROM junk_decision WHERE NOT 'no-train' = ANY(tags) AND retired_by IS NULL")
    cited = show.cited_lines(cfg, conn, {**info, "cited": [copy]})
    assert f"no-train cleared: written again as decision {cleared};" in cited[0], "a cleared mark is named cleared"
    cited = show.cited_lines(cfg, conn, {**info, "cited": [row]})
    assert "itself changed since" in cited[0], "a copy changed since is not shown as standing"


# ---------------------------------------------------------------- tags (plan junk-tags)


def tags_of(conn, decision):
    """Return a decision's tags."""
    return one(conn, "SELECT tags FROM junk_decision WHERE id = %s", (decision,))


def review_tag(conn, ids, *, on=True):
    """Set or clear the reviewed tag in 1 transaction; return the ids changed."""
    with db.transaction(conn):
        return reviewed.set_reviewed(conn, ids, on=on)


@budget(load="db")
def test_set_reviewed_is_in_place_idempotent_per_row_and_moves_no_id_act_or_version(site):
    _cfg, conn = site
    first, second = decide(conn, "S", FAR[0], "junk"), decide(conn, "S", FAR[1], "keep")
    acts, version = one(conn, "SELECT count(*) FROM junk_act"), store.version(conn)
    assert review_tag(conn, [first]) == [first], "an untagged row is tagged"
    assert review_tag(conn, [first, second]) == [second], "a partly reviewed set tags the rest, leaving the tagged row"
    assert tags_of(conn, first) == ["reviewed"], "the tag is written on the row itself"
    assert review_tag(conn, [first, second]) == [], "tagging tagged rows changes nothing"
    assert review_tag(conn, [first], on=False) == [first], "clear removes it"
    assert review_tag(conn, [first], on=False) == [], "clearing an untagged row succeeds and changes nothing"
    assert one(conn, "SELECT count(*) FROM junk_act") == acts, "no act is written"
    assert store.version(conn) == version, "no id moves: the store's version stays"
    assert [r[0] for r in active(conn)] == [first, second], "the decision ids stay"


@budget(load="db")
def test_set_reviewed_refuses_an_inactive_or_unknown_id_and_changes_nothing(site):
    _cfg, conn = site
    plain = decide(conn, "S", FAR[0], "junk")
    gone = decide(conn, "S", FAR[1], "junk")
    redecide.redecide(conn, [gone], "keep", AT)
    for ids in ([plain, gone], [plain, 999_999]):
        with pytest.raises(ValueError, match="not active"):
            review_tag(conn, ids)
    assert tags_of(conn, plain) == [], "a refusal tags no row"
    with pytest.raises(RuntimeError, match="caller's transaction"):
        reviewed.set_reviewed(conn, [plain], on=True)


@budget(load="db")
def test_each_tag_carries_through_copy_written_and_supersede_by_its_rule(site):
    _cfg, conn = site
    row = decide(conn, "S", FAR[0], "junk")
    review_tag(conn, [row])
    act = redecide.no_train(conn, [row], AT)  # _copy: an exact copy carries reviewed and sets no-train
    copy = one(conn, "SELECT id FROM junk_decision WHERE written_by = %s", (act,))
    assert tags_of(conn, copy) == ["no-train", "reviewed"], "an act's exact copy carries every tag"
    act = redecide.redecide(conn, [copy], "keep", AT)  # _written: a person's new verdict
    written = one(conn, "SELECT id FROM junk_decision WHERE written_by = %s", (act,))
    assert tags_of(conn, written) == ["no-train"], "a redecide carries no-train and drops reviewed"
    same = decide(conn, "S", FAR[1], "junk", "import")
    review_tag(conn, [same])
    assert tags_of(conn, decide(conn, "S", FAR[1], "junk")) == ["reviewed"], "a same-verdict supersede keeps reviewed"
    flipped = decide(conn, "S", FAR[2], "junk", "import")
    review_tag(conn, [flipped])
    assert tags_of(conn, decide(conn, "S", FAR[2], "keep")) == [], "a flipping supersede drops reviewed"


@budget(load="db")
def test_a_write_refuses_an_unknown_repeated_or_misordered_tag_and_no_train_on_ml(site):
    _cfg, conn = site
    base: store.Decision = {
        "series_key": "S",
        "kind": "block",
        "key": key(FAR[0]),
        "verdict": "junk",
        "decider": "claude",
        "decided_at": AT,
        "source": None,
    }
    for tags, why in [
        (["other"], "not distinct tags"),
        (["reviewed", "reviewed"], "not distinct tags"),
        (["reviewed", "no-train"], "not distinct tags"),
    ]:
        with db.transaction(conn), pytest.raises(ValueError, match=why):
            store.write(conn, [{**base, "tags": tags}], store.new_act(conn, "test", AT))
    with db.transaction(conn), pytest.raises(ValueError, match="no no-train tag"):
        store.write(conn, [{**base, "decider": "ml", "tags": ["no-train"]}], store.new_act(conn, "test", AT))


@budget(load="db")
def test_rows_an_act_writes_are_tagged_reviewed_in_its_transaction(site):
    """The review tool's acts tag the rows they wrote, in the act's own transaction (plan junk-tags)."""
    _cfg, conn = site
    with db.transaction(conn):
        act = store.new_act(conn, "test", AT)
        written = store.write(
            conn,
            [
                {
                    "series_key": "S",
                    "kind": "block",
                    "key": key(FAR[0]),
                    "verdict": "keep",
                    "decider": "human",
                    "decided_at": AT,
                    "source": None,
                }
            ],
            act,
        )
        assert reviewed.set_reviewed(conn, written, on=True) == written, "a row written in the transaction is tagged"
    assert tags_of(conn, written[0]) == ["reviewed"], "the act's row is reviewed once committed"


# ---------------------------------------------------------------- the mixed mark (plan mixed-review, step 1)

NOTE = "credit card at the top, title art below"


def kept(conn, series_key, tile, verdict, *, marked=False):
    """Write 1 decision with a kept image on a block key, by an act (marked: with CARD and the bundle mark)."""
    with db.transaction(conn):
        return store.write(
            conn,
            [
                {
                    "series_key": series_key,
                    "kind": "block",
                    "key": key(tile),
                    "verdict": verdict,
                    "decider": "import",
                    "decided_at": "2026-10-01T00:00:00+00:00",
                    "source": "bulk record",
                    "images": f"{series_key}-block-{tile:x}",
                    "chain": CARD if marked else None,
                    "bundle": marked,
                }
            ],
            store.new_act(conn, "test", AT),
        )[0]


def written(conn, act):
    """Return the 1 decision an act wrote."""
    return conn.execute("SELECT * FROM junk_decision WHERE written_by = %s", (act,)).fetchone()


@budget(load="db")
def test_mixed_writes_a_chainless_no_train_keep_with_the_note_and_undo_restores_it(site):
    _cfg, conn = site
    row = kept(conn, "S", FAR[0], "junk", marked=True)
    before = active(conn)
    act = redecide.mixed(conn, [row], NOTE, AT)
    copy = written(conn, act)
    assert (copy["verdict"], copy["decider"], copy["chain"]) == ("keep", "human", None), "a person's keep, no chain"
    assert (copy["tags"], copy["mixed_note"]) == (["no-train"], NOTE), "the no-train tag and the note"
    assert copy["source"] == f"mixed: {NOTE}", "its source names the note"
    assert (copy["images"], copy["bundle"]) == (f"S-block-{FAR[0]:x}", True), "the image and bundle mark carry over"
    assert one(conn, "SELECT retired_by FROM junk_decision WHERE id = %s", (row,)) == act, "the old row is retired"
    assert deciding(conn, "S", FAR[0]) == "keep", "the marked decision keeps its unit"
    redecide.undo(conn, act, AT)
    assert active(conn) == before, "undo restores the unmarked decision exactly"


@budget(load="db")
def test_an_already_keep_takes_the_mark_and_done_clears_only_the_note(site):
    _cfg, conn = site
    row = kept(conn, "S", FAR[0], "keep")
    marked = written(conn, redecide.mixed(conn, [row], NOTE, AT))
    before = active(conn)
    done = redecide.mixed_done(conn, [marked["id"]], AT)
    cleared = written(conn, done)
    assert cleared["mixed_note"] is None, "--done clears the note"
    same = {k: v for k, v in dict(marked).items() if k not in {"id", "written_by", "retired_by", "mixed_note"}}
    assert {k: cleared[k] for k in same} == same, "the verdict, no-train tag and the rest stay"
    redecide.undo(conn, done, AT)
    assert active(conn) == before, "undo of --done brings the mark back"


@budget(load="db")
def test_a_redecide_ends_the_mark_and_an_upsert_leaves_it(site):
    _cfg, conn = site
    marked = written(conn, redecide.mixed(conn, [kept(conn, "S", FAR[0], "junk")], NOTE, AT))
    for decider in ("claude", "import"):
        decide(conn, "S", FAR[0], "junk", decider)
    assert [r[0] for r in active(conn)] == [marked["id"]], "an upsert never replaces the marked row an act wrote"
    with pytest.raises(errors.Refused, match="keep already"):
        redecide.redecide(conn, [marked["id"]], "keep", AT)
    act = redecide.redecide(conn, [marked["id"]], "junk", AT)
    assert written(conn, act)["mixed_note"] is None, "a redecide ends the mark"


@budget(load="db")
def test_mixed_drops_the_reviewed_tag_and_keeps_no_train(site):
    _cfg, conn = site
    row = kept(conn, "S", FAR[0], "junk")
    review_tag(conn, [row])
    copy = written(conn, redecide.mixed(conn, [row], NOTE, AT))
    assert copy["tags"] == ["no-train"], "a review is of the verdict it saw: the mark drops reviewed"
    marked = written(conn, redecide.no_train(conn, [kept(conn, "S", FAR[1], "keep")], AT))
    assert written(conn, redecide.mixed(conn, [marked["id"]], NOTE, AT))["tags"] == ["no-train"], "no-train stays once"


@budget(load="db")
def test_mixed_and_done_refuse_and_write_nothing(site):
    _cfg, conn = site
    plain = kept(conn, "S", FAR[0], "junk")
    imageless = decide(conn, "S", FAR[1], "junk")
    glob = kept(conn, store.GLOBAL, FAR[2], "junk")
    gone = kept(conn, "T", FAR[0], "junk")
    redecide.redecide(conn, [gone], "keep", AT)
    marked = written(conn, redecide.mixed(conn, [kept(conn, "T", FAR[1], "junk")], NOTE, AT))["id"]
    with db.transaction(conn):
        cut = store.write(conn, [CUT_DECISION], store.new_act(conn, "test", AT))[0]
    before = active(conn)
    for ids, note, why in [
        ([plain], " ", "needs a note"),
        ([plain], "credit card\ttitle art", "needs a note on 1 line"),
        ([plain], "credit card\ntitle art", "needs a note on 1 line"),
        ([cut], NOTE, "is a cut decision"),
        ([glob], NOTE, "is global"),
        ([imageless], NOTE, "no kept image"),
        ([marked], NOTE, "marked mixed already"),
        ([gone], NOTE, "is not active"),
        ([999_999], NOTE, "no junk decision"),
        ([plain, plain], NOTE, "named twice"),
        ([plain, imageless], NOTE, "no kept image"),
    ]:
        with pytest.raises(errors.Refused, match=why):
            redecide.mixed(conn, ids, note, AT)
    for ids, why in [([plain], "not marked mixed"), ([gone], "is not active"), ([marked, marked], "named twice")]:
        with pytest.raises(errors.Refused, match=why):
            redecide.mixed_done(conn, ids, AT)
    with pytest.raises(errors.Refused, match="carries the mixed mark"):
        redecide.no_train(conn, [marked], AT, clear=True)
    assert active(conn) == before, "a refusal writes nothing"


@budget(load="db")
def test_the_store_refuses_a_mark_on_a_row_that_cannot_carry_it(site):
    _cfg, conn = site
    mark: store.Decision = {
        "series_key": "S",
        "kind": "block",
        "key": key(FAR[0]),
        "verdict": "keep",
        "decider": "human",
        "decided_at": AT,
        "source": None,
        "images": "x",
        "tags": ["no-train"],
        "mixed_note": NOTE,
    }
    junk: store.Decision = {**mark, "verdict": "junk"}
    untagged: store.Decision = {**mark, "tags": []}
    glob: store.Decision = {**mark, "series_key": store.GLOBAL}
    two_lines: store.Decision = {**mark, "mixed_note": "a\nb"}
    for row, why in [
        (junk, "a mixed decision is a series keep"),
        (untagged, "a mixed decision is a series keep"),
        (glob, "a mixed decision is a series keep"),
        (two_lines, "not a non-empty printable text"),
    ]:
        with db.transaction(conn), pytest.raises(ValueError, match=why):
            store.write(conn, [row], store.new_act(conn, "test", AT))


@budget(load="db")
def test_mixed_refuses_frame_and_logo_decisions(site):
    _cfg, conn = site
    with db.transaction(conn):
        conn.execute(
            """INSERT INTO junk_decision (series_key, kind, key, verdict, decider, decided_at, images)
            VALUES ('S', 'frame', 'f', 'junk', 'import', %s, 'x'), ('S', 'logo', 'l', 'junk', 'import', %s, 'y')""",
            (AT, AT),
        )
    for kind in ("frame", "logo"):
        row = one(conn, "SELECT id FROM junk_decision WHERE kind = %s", (kind,))
        with pytest.raises(errors.Refused, match=f"is a {kind} decision"):
            redecide.mixed(conn, [row], NOTE, AT)


@budget(load="db", seconds=5)
def test_mixed_through_the_cli_and_row_show_and_status_name_the_mark(site, tmp_path, capsys):
    cfg, conn = site
    row = kept(conn, "S", FAR[0], "junk")
    path = str(config_file(tmp_path, cfg))
    capsys.readouterr()
    assert cli.main(["--config", path, "junk", "mixed", str(row), "--note", NOTE]) == 0
    act = int(capsys.readouterr().out.split()[2].rstrip(":"))
    copy = written(conn, act)["id"]
    assert cli.main(["--config", path, "junk", "row", str(copy)]) == 0
    assert f"\tmixed: {NOTE}" in capsys.readouterr().out, "junk row prints the mark and its note"
    info: candidates.CandidateInfo = {"series": "S", "kind": "block", "reason": "", "text": "", "chapters": 1}
    cited = show.cited_lines(cfg, conn, {**info, "cited": [row]})
    assert f"mixed set: written again as decision {copy};" in cited[0], "a cited decision names its marked copy"
    cited = show.cited_lines(cfg, conn, {**info, "cited": [copy]})
    assert f"mixed: {NOTE};" in cited[0], "a cited marked decision shows its note"
    assert cli.main(["--config", path, "status"]) == 0
    assert "open mixed marks: 1" in capsys.readouterr().out, "status counts the open mark"
    for argv in (["--done", "--note", NOTE], []):
        with pytest.raises(SystemExit, match="2"):  # argparse: exactly 1 of --note and --done
            cli.main(["--config", path, "junk", "mixed", str(copy), *argv])
    assert cli.main(["--config", path, "junk", "mixed", str(copy), "--done"]) == 0
    assert one(conn, "SELECT count(*) FROM junk_decision WHERE mixed_note IS NOT NULL AND retired_by IS NULL") == 0


def badge(conn, series_key, luma=40):
    """Write 1 badge decision of series_key by an act; return (the act, the decision)."""
    mark = badges.Badge(np.full((10, 30), luma, np.uint8), np.ones((10, 30), bool), 800, None, shape=False)
    with db.transaction(conn):
        act = store.new_act(conn, "junk blank test", AT)
        row: store.Decision = {
            "series_key": series_key,
            "kind": "badge",
            "key": mark.key_text(),
            "verdict": "junk",
            "decider": "human",
            "decided_at": AT,
            "source": "junk blank",
            "images": f"{series_key}-badge-{luma}",
        }
        return act, store.write(conn, [row], act)[0]


@budget(load="db")
def test_blanked_writes_an_exact_copy_tagged_blanked_ending_the_mark_and_undo_restores_it(site):
    _cfg, conn = site
    _, mark = badge(conn, "S")
    row = kept(conn, "S", FAR[0], "junk")
    mixed = written(conn, redecide.mixed(conn, [row], NOTE, AT))["id"]
    before = active(conn)
    act = redecide.blanked(conn, [mixed], mark, AT)
    copy = written(conn, act)
    assert (copy["tags"], copy["mixed_note"]) == (["no-train", "blanked"], None), "tagged blanked, the mark ended"
    assert columns(conn, copy["id"]) == {**columns(conn, mixed), "mixed_note": None}, "otherwise an exact copy"
    command = one(conn, "SELECT command FROM junk_act WHERE id = %s", (act,))
    assert command == f"junk blanked {mixed} --badge {mark}", "the act names the badge"
    redecide.undo(conn, act, AT)
    assert active(conn) == before, "undo restores the mixed keep as it was"


@budget(load="db")
def test_blanked_refuses_and_writes_nothing(site):
    _cfg, conn = site
    _, mark = badge(conn, "S")
    _, other = badge(conn, "T")
    keep = kept(conn, "S", FAR[0], "keep")
    junk = kept(conn, "S", FAR[1], "junk")
    t_keep = kept(conn, "T", FAR[2], "keep")
    tagged = written(conn, redecide.blanked(conn, [kept(conn, "S", FAR[2], "keep")], mark, AT))["id"]
    with db.transaction(conn):
        conn.execute(
            """INSERT INTO junk_decision (series_key, kind, key, verdict, decider, decided_at, images)
            VALUES ('S', 'frame', 'f', 'keep', 'import', %s, 'x'), ('', 'block', 'g', 'keep', 'import', %s, 'y')""",
            (AT, AT),
        )
    frame = one(conn, "SELECT id FROM junk_decision WHERE kind = 'frame'")
    glob = one(conn, "SELECT id FROM junk_decision WHERE series_key = ''")
    acts = one(conn, "SELECT count(*) FROM junk_act")
    for ids, by, why in [
        ([keep, keep], mark, "named twice"),
        ([keep, 999999], mark, "no junk decision 999999"),
        ([keep, junk], mark, f"{junk} is junk"),
        ([frame], mark, "is a frame decision"),
        ([glob], mark, "is global"),
        ([tagged], mark, "tagged blanked already"),
        ([t_keep], mark, f"another series than badge {mark}"),
        ([keep], other, f"another series than badge {other}"),
        ([keep], keep, f"{keep} is no active badge decision"),
    ]:
        with pytest.raises(errors.Refused, match=why):
            redecide.blanked(conn, ids, by, AT)
    assert one(conn, "SELECT count(*) FROM junk_act") == acts, "a refusal writes no act"


@budget(load="db")
def test_blanked_carries_on_an_exact_copy_and_a_same_verdict_supersede_and_drops_on_a_new_verdict(site):
    _cfg, conn = site
    _, mark = badge(conn, "S")
    row = written(conn, redecide.blanked(conn, [kept(conn, "S", FAR[0], "keep")], mark, AT))["id"]
    copy = written(conn, redecide.no_train(conn, [row], AT))["id"]
    assert tags_of(conn, copy) == ["no-train", "blanked"], "an exact copy carries blanked"
    remarked = written(conn, redecide.mixed(conn, [copy], NOTE, AT))
    assert (remarked["tags"], remarked["mixed_note"]) == (["no-train"], NOTE), "a new mixed mark drops blanked"
    flipped = written(conn, redecide.redecide(conn, [remarked["id"]], "junk", AT))["id"]
    assert tags_of(conn, flipped) == ["no-train"], "a redecide drops blanked"
    imported = decide(conn, "S", FAR[1], "keep", "import")
    redecide.blanked(conn, [imported], mark, AT)
    assert tags_of(conn, decide(conn, "S", FAR[1], "keep")) == ["blanked"], "a same-verdict supersede keeps it"
    imported = decide(conn, "S", FAR[2], "keep", "import")
    redecide.blanked(conn, [imported], mark, AT)
    assert tags_of(conn, decide(conn, "S", FAR[2], "junk")) == [], "a flipping supersede drops it"


@budget(load="db")
def test_the_store_refuses_blanked_on_a_row_that_cannot_carry_it(site):
    _cfg, conn = site
    base: store.Decision = {
        "series_key": "S",
        "kind": "block",
        "key": key(FAR[0]),
        "verdict": "keep",
        "decider": "human",
        "decided_at": AT,
        "source": None,
        "images": "x",
        "tags": ["no-train", "blanked"],
    }
    rows: list[store.Decision] = [
        {**base, "verdict": "junk"},
        {**base, "series_key": store.GLOBAL},
        {**base, "mixed_note": NOTE},
    ]
    for row in rows:
        with db.transaction(conn), pytest.raises(ValueError, match="a blanked decision is a series keep"):
            store.write(conn, [row], store.new_act(conn, "test", AT))


@budget(load="db")
def test_undo_of_a_badge_is_refused_while_a_keep_of_its_series_is_tagged_blanked(site):
    _cfg, conn = site
    badge_act, mark = badge(conn, "S")
    act = redecide.blanked(conn, [kept(conn, "S", FAR[0], "keep")], mark, AT)
    copy = written(conn, act)["id"]
    with pytest.raises(errors.Refused, match=f"leaves decisions {copy} tagged blanked with no badge"):
        redecide.undo(conn, badge_act, AT)
    redecide.undo(conn, act, AT)
    redecide.undo(conn, badge_act, AT)
    assert not store.is_active(present(store.get(conn, mark))), "the badge undone once no keep is tagged by it"


@budget(load="db")
def test_undo_that_would_restore_a_blanked_keep_after_its_badge_is_undone_is_refused(site):
    _cfg, conn = site
    badge_act, mark = badge(conn, "S")
    copy = written(conn, redecide.blanked(conn, [kept(conn, "S", FAR[0], "keep")], mark, AT))["id"]
    flip = redecide.redecide(conn, [copy], "junk", AT)  # drops the tag: the badge's undo is allowed
    redecide.undo(conn, badge_act, AT)
    acts = one(conn, "SELECT count(*) FROM junk_act")
    with pytest.raises(errors.Refused, match=f"leaves decisions {copy} tagged blanked with no badge"):
        redecide.undo(conn, flip, AT)
    assert one(conn, "SELECT count(*) FROM junk_act") == acts, "the refused undo writes nothing"
    assert not store.is_active(present(store.get(conn, copy))), "the blanked keep stays retired"


@budget(load="db", seconds=5)
def test_blanked_through_the_cli_and_row_and_show_name_it(site, tmp_path, capsys):
    cfg, conn = site
    _, mark = badge(conn, "S")
    row = kept(conn, "S", FAR[0], "keep")
    path = str(config_file(tmp_path, cfg))
    capsys.readouterr()
    with pytest.raises(SystemExit, match="2"):  # argparse: --badge is required
        cli.main(["--config", path, "junk", "blanked", str(row)])
    assert cli.main(["--config", path, "junk", "blanked", str(row), "--badge", str(mark)]) == 0
    act = int(capsys.readouterr().out.split()[2].rstrip(":"))
    copy = written(conn, act)["id"]
    assert cli.main(["--config", path, "junk", "row", str(copy)]) == 0
    assert "\tblanked\t" in capsys.readouterr().out, "junk row prints the tag"
    info: candidates.CandidateInfo = {"series": "S", "kind": "block", "reason": "", "text": "", "chapters": 1}
    cited = show.cited_lines(cfg, conn, {**info, "cited": [row]})
    assert f"blanked set: written again as decision {copy};" in cited[0], "a cited decision names its tagged copy"
