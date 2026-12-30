"""`junk redecide`, `junk no-train`, `junk undo`, `junk rows` and `junk rows --where` (SPEC "Junk decisions").

Decisions live in `decision` / `decision_key` / `act` / `act_row`; sightings live in `sighting`.
"""

import json
from contextlib import closing

import numpy as np
import pytest

from manga_pipeline import cli, db, errors, images
from manga_pipeline.junk import decision_store, marks, question_store, redecide, where

from tests.builders import add_series, adopted, config_file, one, present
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
                conn.execute("UPDATE series SET rules_key = %s WHERE id = %s", (name, series))
        yield cfg, conn


def decide(conn, series_key, tile, nature, determiner="claude", **opts):
    """Write 1 decision on a signature key (optional wording/found_by/geometry/images_name); return its id."""
    wording = opts.get("wording")
    found_by = opts.get("found_by")
    geometry = opts.get("geometry")
    images_name = opts.get("images_name")
    if determiner == "import" or found_by == "search":
        key_kind = "template" if found_by == "search" else "signature"
        key_value = f"tpl-{tile:x}|100" if found_by == "search" else key(tile)
        with db.transaction(conn):
            did = one(
                conn,
                """INSERT INTO decision (series_key, nature, determiner, decided_at, found_by, images, geometry)
                VALUES (%s, %s, %s, '2026-11-01T00:00:00+00:00', %s, %s, %s) RETURNING id""",
                (
                    series_key,
                    nature,
                    determiner,
                    found_by,
                    images_name,
                    json.dumps(geometry) if geometry is not None else None,
                ),
            )
            conn.execute(
                "INSERT INTO decision_key (decision_id, series_key, key_kind, key_value) VALUES (%s, %s, %s, %s)",
                (did, series_key, key_kind, key_value),
            )
        return did
    keys = [decision_store.KeySpec("signature", key(tile))]
    if wording is not None:
        keys.append(decision_store.KeySpec("wording", wording, unit_height=100))
    with db.transaction(conn):
        res = decision_store.upsert(
            conn,
            decision_store.DecisionWrite(
                series_key=series_key,
                nature=nature,
                determiner=determiner,
                decided_at="2026-11-01T00:00:00+00:00",
                keys=tuple(keys),
                found_by=found_by,
                geometry=geometry,
                images=images_name,
            ),
        )
    assert res.decision_id is not None
    return res.decision_id


def seen(conn, series_key, tile, identity):
    """Record a signature sighting in a chapter identity of a series."""
    with db.transaction(conn):
        conn.execute(
            """INSERT INTO sighting (series_key, identity, key_kind, key_value)
            VALUES (%s, %s, 'signature', %s)""",
            (series_key, identity, key(tile)),
        )


def active(conn):
    """Return the active decisions, every column, in id order."""
    rows = conn.execute(
        "SELECT * FROM decision WHERE superseded_by IS NULL AND retired_by IS NULL ORDER BY id"
    ).fetchall()
    return [tuple(r) for r in rows]


def deciding(conn, series_key, tile):
    """Return the nature deciding a block of tile in a series, or None."""
    hit = decision_store.Decisions(conn, series_key).decide_unit("block", sig=images.sig_from_str(key(tile)))
    return None if hit is None else hit.row.nature


@budget(load="db")
@pytest.mark.parametrize("how", ["claude row", "import row", "retire", "contains junk"])
def test_undo_of_a_redecide_restores_the_rows_exactly(site, how):
    _cfg, conn = site
    if how == "claude row":
        row = decide(conn, "S", FAR[0], "junk")
        before = active(conn)
        act = redecide.redecide(conn, [row], "content", AT)
    elif how == "import row":
        row = decide(conn, "S", FAR[0], "junk", "import")
        before = active(conn)
        act = redecide.redecide(conn, [row], "content", AT)
    elif how == "contains junk":
        row = decide(conn, "S", FAR[0], "junk", wording="join our discord server")
        before = active(conn)
        act = redecide.redecide(conn, [row], "contains junk", AT)
    else:
        row = decide(conn, "S", FAR[0], "content", "import")
        before = active(conn)
        act = redecide.retire(conn, [row], AT)
    assert active(conn) != before, "the act changed the active decisions"
    redecide.undo(conn, act, AT)
    assert active(conn) == before, "undo restores the active rows exactly: ids, determiners and every column"


@budget(load="db")
def test_redecide_to_contains_junk_strips_wording_keys_d72(site):
    _cfg, conn = site
    row = decide(conn, "S", FAR[0], "junk", wording="join our discord server")
    assert {k.key_kind for k in decision_store.keys_of(conn, row)} == {"signature", "wording"}
    act = redecide.redecide(conn, [row], "contains-junk", AT)
    new_id = one(conn, "SELECT max(id) FROM decision")
    assert list(decision_store.keys_of(conn, new_id)) == [decision_store.KeySpec("signature", key(FAR[0]))], (
        "D72: wording keys are stripped when re-deciding to contains junk"
    )
    redecide.undo(conn, act, AT)
    assert {k.key_kind for k in decision_store.keys_of(conn, row)} == {"signature", "wording"}


@budget(load="db")
def test_redecide_retire_and_no_train_refuse_search_template_decisions(site):
    _cfg, conn = site
    search_id = decide(
        conn,
        "S",
        FAR[0],
        "junk",
        "human",
        found_by="search",
        geometry={"kind": "cut", "pad_top": 0, "pad_bottom": 0},
    )
    with pytest.raises(errors.Refused, match="search template"):
        redecide.redecide(conn, [search_id], "content", AT)
    with pytest.raises(errors.Refused, match="search template"):
        redecide.retire(conn, [search_id], AT)
    with pytest.raises(errors.Refused, match="search template"):
        redecide.no_train(conn, [search_id], AT)


@budget(load="db")
def test_no_train_preserves_import_determiner_d59(site):
    _cfg, conn = site
    row = decide(conn, "S", FAR[0], "junk", "import")
    act = redecide.no_train(conn, [row], AT)
    new_id = one(conn, "SELECT max(id) FROM decision")
    got = present(decision_store.get(conn, new_id))
    assert got.determiner == "import", "D59: set_no_train preserves determiner='import'"
    assert decision_store.NO_TRAIN in got.tags
    with pytest.raises(errors.Refused, match="marked no-train already"):
        redecide.no_train(conn, [new_id], AT)
    redecide.undo(conn, act, AT)
    assert decision_store.NO_TRAIN not in present(decision_store.get(conn, row)).tags
    clear_set = redecide.no_train(conn, [row], AT)
    set_id = one(conn, "SELECT max(id) FROM decision")
    clear_act = redecide.no_train(conn, [set_id], AT, clear=True)
    cleared_id = one(conn, "SELECT max(id) FROM decision")
    assert decision_store.NO_TRAIN not in present(decision_store.get(conn, cleared_id)).tags
    assert clear_set != clear_act


@budget(load="db")
def test_no_train_refuses_ml_decisions(site):
    _cfg, conn = site
    row = decide(conn, "S", FAR[0], "junk", "ml")
    with pytest.raises(errors.Refused, match="an ml decision"):
        redecide.no_train(conn, [row], AT)


@budget(load="db")
def test_redecide_refuses_all_when_one_row_is_inactive(site):
    _cfg, conn = site
    first, second = decide(conn, "S", FAR[0], "junk"), decide(conn, "S", FAR[1], "junk")
    redecide.redecide(conn, [second], "content", AT)
    before = active(conn)
    with pytest.raises(errors.Refused, match=f"{second} is not active"):
        redecide.redecide(conn, [first, second], "content", AT)
    assert active(conn) == before, "nothing is written"


@budget(load="db")
def test_redecide_refuses_when_another_content_row_still_decides_a_written_key(site):
    _cfg, conn = site
    first = decide(conn, "S", FAR[0], "content")
    second = decide(conn, "S", FAR[0] ^ 1, "content")  # near: it decides the first's key too
    before = active(conn)
    with pytest.raises(redecide.Blocked, match=f"decision {second} \\(content\\) still decides") as refused:
        redecide.redecide(conn, [first], "junk", AT)
    assert refused.value.blockers == (second,), "the refusal carries the decision that blocks it"
    assert active(conn) == before, "a re-decision that changes nothing is refused whole"
    redecide.redecide(conn, [first, *refused.value.blockers], "junk", AT)
    assert deciding(conn, "S", FAR[0]) == "junk", "re-decided with its blockers in 1 act: accepted"


@budget(load="db")
def test_redecide_refusal_names_every_decision_that_still_decides_a_written_key(site):
    _cfg, conn = site
    flipped = [decide(conn, "S", FAR[0], "content"), decide(conn, "S", FAR[1], "content")]
    near = [decide(conn, "S", FAR[0] ^ 1, "content"), decide(conn, "S", FAR[1] ^ 1, "content")]
    with pytest.raises(redecide.Blocked) as refused:
        redecide.redecide(conn, flipped, "junk", AT)
    assert refused.value.blockers == tuple(near), "every blocker is named, not only the first"
    assert all(f"decision {i} (content)" in str(refused.value) for i in near), "the message lists them all"


@budget(load="db")
def test_redecide_of_2_near_content_to_junk_together_is_accepted(site):
    _cfg, conn = site
    rows = [decide(conn, "S", FAR[0], "content"), decide(conn, "S", FAR[0] ^ 1, "content")]
    redecide.redecide(conn, rows, "junk", AT)
    assert deciding(conn, "S", FAR[0]) == "junk", "both re-decided together: junk decides"


@budget(load="db")
def test_undo_checks_all_non_wording_keys_for_conflicts(site):
    _cfg, conn = site
    with db.transaction(conn):
        res = decision_store.upsert(
            conn,
            decision_store.DecisionWrite(
                series_key="S",
                nature="junk",
                determiner="claude",
                decided_at=AT,
                keys=(
                    decision_store.KeySpec("signature", key(FAR[0])),
                    decision_store.KeySpec("signature", key(FAR[1])),
                ),
            ),
        )
    assert res.decision_id is not None
    orig_id = res.decision_id
    retire_act = redecide.retire(conn, [orig_id], AT)
    # Re-occupy only the second key with a new active decision.
    taken_id = decide(conn, "S", FAR[1], "content")
    with pytest.raises(errors.Refused, match=f"decision {taken_id} now holds the key of decision {orig_id}"):
        redecide.undo(conn, retire_act, AT)


@budget(load="db")
def test_undo_refuses_an_undone_act_an_undo_and_an_act_changed_since(site):
    _cfg, conn = site
    row = decide(conn, "S", FAR[0], "junk")
    act = redecide.redecide(conn, [row], "content", AT)
    written = one(conn, "SELECT max(id) FROM decision")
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
def test_where_lists_sighted_units_and_is_empty_for_search_templates(site):
    _cfg, conn = site
    r_s = decide(conn, "S", FAR[0], "junk")
    seen(conn, "S", FAR[0] ^ 1, "c1")
    seen(conn, "T", FAR[0], "c7")
    seen(conn, "T", FAR[1], "c8")
    decide(conn, "T", FAR[0], "content")  # T's own content decision overrides S's agreement
    units = where.decided_by(conn, present(decision_store.get(conn, r_s)))
    assert units == [where.Unit("S", "c1", "signature")], units
    assert where.decided_by(conn, present(decision_store.get(conn, r_s)), ["T"]) == []

    search_id = decide(
        conn,
        "S",
        FAR[2],
        "junk",
        "human",
        found_by="search",
        geometry={"kind": "cut", "pad_top": 0, "pad_bottom": 0},
    )
    seen(conn, "S", FAR[2], "c9")
    assert where.decided_by(conn, present(decision_store.get(conn, search_id))) == []


@budget(load="db")
def test_rows_lists_history_with_states_and_acts(site, tmp_path, capsys):
    cfg, conn = site
    row = decide(conn, "S", FAR[0], "junk")
    act = redecide.redecide(conn, [row], "content", AT)
    path = str(config_file(tmp_path, cfg))
    capsys.readouterr()
    assert cli.main(["--config", path, "junk", "rows", "--series", "S"]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert lines[0].split("\t")[8:10] == [f"retired by act {act}", f"acts: {act} retired"]
    assert lines[1].split("\t")[8:10] == ["active", f"acts: {act} wrote"]


@budget(load="db")
def test_redecide_carries_the_images_and_row_prints_them(site, tmp_path, capsys):
    cfg, conn = site
    row = decide(conn, "S", FAR[0], "junk", images_name="S-a-1")
    kept = question_store.folder(cfg, question_store.DECIDED) / "S-a-1"
    kept.mkdir(parents=True)
    (kept / "unit.png").write_bytes(b"u")
    redecide.redecide(conn, [row], "content", AT)
    new = one(conn, "SELECT max(id) FROM decision")
    assert one(conn, "SELECT images FROM decision WHERE id = %s", (new,)) == "S-a-1", "the new row keeps them"
    path = str(config_file(tmp_path, cfg))
    capsys.readouterr()
    assert cli.main(["--config", path, "junk", "rows", str(new)]) == 0
    assert str(kept) in capsys.readouterr().out, "junk rows ID prints the kept images' folder"


@budget(load="db")
def test_redecide_refuses_an_unknown_a_twice_named_or_a_same_nature_decision(site):
    _cfg, conn = site
    row = decide(conn, "S", FAR[0], "junk")
    for ids, nature, why in (
        ([999], "content", "no junk decision 999"),
        ([row, row], "content", "named twice"),
        ([row], "junk", "is junk already"),
    ):
        with pytest.raises(errors.Refused, match=why):
            redecide.redecide(conn, ids, nature, AT)


@budget(load="db")
def test_cli_redecide_and_row_where(site, tmp_path, capsys, monkeypatch):
    cfg, conn = site
    row = decide(conn, "S", FAR[0], "junk")
    row2 = decide(conn, "S", FAR[1], "junk")
    seen(conn, "S", FAR[0], "c1")
    seen(conn, "S", FAR[1], "c2")
    path = str(config_file(tmp_path, cfg))
    calls = 0
    real_index = decision_store.index

    def counting_index(c):
        nonlocal calls
        calls += 1
        return real_index(c)

    monkeypatch.setattr(decision_store, "index", counting_index)
    assert cli.main(["--config", path, "junk", "rows", str(row), str(row2), "--where"]) == 0
    assert calls == 1, f"expected 1 index read for multi-id junk rows --where, got {calls}"
    out = capsys.readouterr().out
    assert "S\tc1\tsignature" in out
    assert "S\tc2\tsignature" in out
    assert cli.main(["--config", path, "junk", "rows", "--series", "S", str(row), "--where"]) == 0
    assert "S\tc1\tsignature" in capsys.readouterr().out
    assert cli.main(["--config", path, "junk", "rows", "--where"]) == 2
    assert cli.main(["--config", path, "junk", "rows", str(row), "--series", "S"]) == 2
    row_t = decide(conn, "T", FAR[2], "junk")
    assert cli.main(["--config", path, "junk", "rows", "--series", "S", "--series", "T"]) == 0
    both_out = capsys.readouterr().out
    assert f"{row}\tS\t" in both_out
    assert f"{row_t}\tT\t" in both_out
    assert cli.main(["--config", path, "junk", "redecide", str(row), "content"]) == 0
    assert "junk act" in capsys.readouterr().out
    new = one(conn, "SELECT max(id) FROM decision")
    assert cli.main(["--config", path, "junk", "redecide", str(new), "--retire"]) == 0
    assert "junk act" in capsys.readouterr().out
    assert [r[0] for r in active(conn)] == [row2, row_t]


@budget(load="db")
def test_undo_of_superseding_upsert_restores_superseded_decision(site):
    _cfg, conn = site
    old_id = decide(conn, "S", FAR[0], "content")
    with db.transaction(conn):
        act_id = decision_store.new_act(conn, "junk decide 1 junk", AT)
        res = decision_store.upsert(
            conn,
            decision_store.DecisionWrite(
                series_key="S",
                nature="junk",
                determiner="human",
                decided_at=AT,
                keys=(decision_store.KeySpec("signature", key(FAR[0])),),
            ),
            act_id=act_id,
            supersede=True,
        )
    assert res.decision_id is not None
    new_id = res.decision_id
    assert res.superseded_ids == (old_id,)
    assert decision_store.act_rows(conn, act_id, "retired") == []

    undo_act = redecide.undo(conn, act_id, AT)
    assert old_id in decision_store.act_rows(conn, undo_act, "restored")
    restored = decision_store.get(conn, old_id)
    superseded = decision_store.get(conn, new_id)
    assert restored is not None
    assert restored.active is True
    assert restored.superseded_by is None
    assert restored.retired_by is None
    assert superseded is not None
    assert superseded.active is False
    assert deciding(conn, "S", FAR[0]) == "content"


@budget(load="db")
def test_redecide_and_undo_read_index_at_most_once(site, monkeypatch):
    """Multi-series redecide uses own_decisions once (0 full index reads); redecide to content uses neither."""
    _cfg, conn = site
    ids = [decide(conn, f"S{i}", FAR[i], "junk") for i in range(3)]
    index_calls = 0
    own_calls = 0
    real_index = decision_store.index
    real_own = decision_store.own_decisions

    def counting_index(c):
        nonlocal index_calls
        index_calls += 1
        return real_index(c)

    def counting_own(c, skeys):
        nonlocal own_calls
        own_calls += 1
        return real_own(c, skeys)

    monkeypatch.setattr(decision_store, "index", counting_index)
    monkeypatch.setattr(decision_store, "own_decisions", counting_own)

    act_cj = redecide.redecide(conn, ids, "contains junk", AT)
    assert (own_calls, index_calls) == (1, 0), (
        f"expected 1 own_decisions read and 0 index reads, got {(own_calls, index_calls)}"
    )

    cj_ids = decision_store.act_rows(conn, act_cj, "wrote")
    own_calls = 0
    index_calls = 0
    redecide.redecide(conn, cj_ids, "content", AT)
    assert (own_calls, index_calls) == (0, 0), (
        f"expected 0 reads for redecide to content, got {(own_calls, index_calls)}"
    )

    with db.transaction(conn):
        content_act = decision_store.new_act(conn, "junk decide batch content", AT)
        for i in range(3):
            decision_store.upsert(
                conn,
                decision_store.DecisionWrite(
                    series_key=f"C{i}",
                    nature="content",
                    determiner="human",
                    decided_at=AT,
                    keys=(decision_store.KeySpec("signature", key(FAR[i])),),
                ),
                act_id=content_act,
            )
    own_calls = 0
    index_calls = 0
    redecide.undo(conn, content_act, AT)
    assert (own_calls, index_calls) == (0, 1), (
        f"expected 1 index read for multi-series content undo, got {(own_calls, index_calls)}"
    )


@budget(load="db")
def test_redecide_blocks_sig_wording_and_spot_conflicts_with_unrelated_series(site):
    """Scoped own_decisions still raises Blocked on signature, wording, and spot template conflicts."""
    _cfg, conn = site
    # Unrelated series with active decision.
    decide(conn, "OTHER", FAR[2], "content")

    # 1. Signature near-match conflict
    sig_src = decide(conn, "S", FAR[0], "content")
    decide(conn, "S", FAR[0] ^ 1, "content")
    with pytest.raises(redecide.Blocked):
        redecide.redecide(conn, [sig_src], "junk", AT)

    # 2. Wording match conflict
    w_src = decide(conn, "S", FAR[1], "content", wording="scanlator credit banner here")
    decide(conn, "S", FAR[2], "content", wording="scanlator credit banner here")
    with pytest.raises(redecide.Blocked):
        redecide.redecide(conn, [w_src], "junk", AT)

    # 3. Spot template conflict
    rgb = np.full((24, 24, 3), 200, np.uint8)
    mask = np.zeros((24, 24), bool)
    mask[4:20, 4:20] = True
    tpl_key = marks.Template(rgb, mask).key_text()
    rgb2 = rgb.copy()
    rgb2[4:20, 4:20] = 205
    tpl_key2 = marks.Template(rgb2, mask).key_text()
    with db.transaction(conn):
        spot_src = decision_store.upsert(
            conn,
            decision_store.DecisionWrite(
                series_key="S",
                nature="content",
                determiner="human",
                decided_at=AT,
                keys=(decision_store.KeySpec("template", tpl_key),),
                found_by="spot",
            ),
        ).decision_id
        decision_store.upsert(
            conn,
            decision_store.DecisionWrite(
                series_key="S",
                nature="content",
                determiner="human",
                decided_at=AT,
                keys=(decision_store.KeySpec("template", tpl_key2),),
                found_by="spot",
            ),
        )
    assert spot_src is not None
    with pytest.raises(redecide.Blocked):
        redecide.redecide(conn, [spot_src], "junk", AT)
