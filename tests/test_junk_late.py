"""`junk late` (SPEC "Junk decisions", decision commands): published files decided under decisions changed since.

The database-only rule: a decision of the file's series or global whose activity at its kept scan's time differs from
now and that matches a unit of the kept scan (chapter_scan.unit_keys), plus the strip rules (rendered tail pieces, cut
decisions named and gone, watermark keys learned since) and a layout change. Tests publish and confirm real chapters
through the parts (the junk stage keeps their scans), then change decisions, watermarks or rows and list; the pure rule
(reasons, active_at) and unit_keys' completeness are tested without a database. The kept scan's clearing (export) and
published_file.junk_chapter (publish, a replace's settle, a restore, a join) too.
"""

import json
import shutil
from contextlib import closing
from typing import TYPE_CHECKING

import pytest

from manga_pipeline import cli, config, db, errors, export, intake, process, rewrite, state, strip
from manga_pipeline.junk import chains, chapter_scan, ocr, page_units, redecide, review, store, strip_units
from manga_pipeline.junk import late as junk_late
from manga_pipeline.stages import junk as junk_stage
from scripts.human_review import dashboard

from tests import pages as fx
from tests.builders import config_file, db_row, site_cfg
from tests.test_better_copies import copy, through
from tests.test_better_copies import library as bulk_library
from tests.test_joins import SERIES as JOINS_SERIES
from tests.test_joins import published as joins_published
from tests.test_junk_band_cut import SEAM, H, W, stitched_band_cbz
from tests.test_junk_decide_chains import credit_lines, deciding, scanned
from tests.test_junk_stage import (
    KEYWORD_TEXT,
    Site,
    band_cbz,
    chain_text,
    chained_strip,
    imported,
    panels_cbz,
    span_segment,
    strip_logo_cbz,
    strip_rows,
)
from tests.test_rebuilds import file_row, published, rebuild, run_rebuild
from tests.test_restore import converted, reread, restore
from tests.test_rewrites import scan
from tests.timing import budget
from tests.world import World, cbz, decide_junk, logo_cbz

if TYPE_CHECKING:
    from collections.abc import Callable

    from PIL import Image

LATER = "2099-01-01T00:00:00+00:00"  # a decision written after every scan


@pytest.fixture
def site(tmp_path, monkeypatch):
    return Site(tmp_path, monkeypatch)


def confirmed(site):
    """Run the parts until every open chapter is published, then let Kavita read them and export confirm them."""
    world = site.world
    for part in (intake, intake, process, export):
        world.run(part)
    scan(world)
    world.run(export)
    assert site.rows("SELECT count(*) FROM published_file WHERE origin = 'pipeline' AND state <> 'confirmed'") == [
        (0,)
    ], "set up: every pipeline file confirmed"
    for statement in BACKDATE:  # the set-up's decisions long before its scans: a test's decide runs seconds after
        site.rows(statement)


BACKDATE = [
    """UPDATE junk_decision SET decided_at = to_char((CAST(decided_at AS timestamptz) - interval '1 minute')
        AT TIME ZONE 'UTC', 'YYYY-MM-DD"T"HH24:MI:SS"+00:00"') RETURNING 1""",
    """UPDATE junk_act SET at = to_char((CAST(at AS timestamptz) - interval '1 minute')
        AT TIME ZONE 'UTC', 'YYYY-MM-DD"T"HH24:MI:SS"+00:00"') RETURNING 1""",
]


def late(site):
    """Return `junk late`'s lines."""
    with closing(db.read_only(site.cfg)) as conn:
        return junk_late.run(site.cfg, conn)


def listed(site):
    """Return `junk late`'s listed lines, its count line left out."""
    return late(site)[:-1]


def counted(seen, n):
    return f"files with a kept scan {seen}, listed {n} (rewrite rebuild takes their ids)"


def file_id(site, series):
    ((found,),) = site.rows(
        "SELECT id FROM published_file WHERE origin = 'pipeline' AND library_path LIKE %s", f"library/{series}/%%"
    )
    return found


def credit(site, verdict, series="Alpha", number=3):
    """Publish and confirm chapter `number` of `series`: 4 pages and the credit page, decided `verdict`.

    Returns the file's id.
    """
    site.download(series, number, cbz(pages=4, seed=f"{series} {number}", credit=True))
    site.parts()
    decide_junk(site.cfg, verdict)
    confirmed(site)
    return file_id(site, series)


def decision(site):
    """Return the 1 active decision a person made."""
    ((found,),) = site.rows(
        "SELECT id FROM junk_decision WHERE decider = 'human' AND retired_by IS NULL AND superseded_by IS NULL"
    )
    return found


def credit_unit(site):
    """Return (kind, key) of the credit page as the decision a person made on it holds them."""
    ((kind, key),) = site.rows("SELECT kind, key FROM junk_decision WHERE decider = 'human' ORDER BY id LIMIT 1")
    return kind, key


def redecided(site, ids, verdict):
    with closing(db.connect(site.cfg)) as conn:
        return redecide.redecide(conn, ids, verdict, db.now(conn))


def retired(site, ids):
    """Retire decisions in 1 act, as a person's junk redecide --retire does a global one; return the act."""
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        act = store.new_act(conn, "junk redecide --retire", db.now(conn))
        store.retire(conn, ids, act)
    return act


def undone(site, act):
    with closing(db.connect(site.cfg)) as conn:
        return redecide.undo(conn, act, db.now(conn))


def upsert(site, *decisions):
    with closing(db.connect(site.cfg)) as conn, db.transaction(conn):
        store.upsert(conn, list(decisions))


def row(series_key, kind, key, verdict, **more):
    return {
        "series_key": series_key,
        "kind": kind,
        "key": key,
        "verdict": verdict,
        "decider": more.get("decider", "human"),
        "decided_at": more.get("decided_at", "2026-11-28T00:00:00+00:00"),
        "source": "test",
    }


def flipped(key, bits):
    """Return a signature key text whose first tile differs from key's in its lowest `bits` bits."""
    tiles, aspect = key.split("|")
    first, *rest = tiles.split(":")
    return ":".join([f"{int(first, 16) ^ ((1 << bits) - 1):016x}", *rest]) + f"|{aspect}"


# ---------------------------------------------------------------- page chapters


@budget(load="db", seconds=60)
def test_unchanged_decisions_list_nothing_and_a_new_decision_lists_the_page_until_undone(site):
    file = credit(site, "keep")
    keep = decision(site)
    assert late(site) == [counted(1, 0)], "nothing changed since the scan: nothing listed"
    act = redecided(site, [keep], "junk")
    junk = decision(site)
    (line,) = listed(site)
    assert line.startswith(f"file {file} library/Alpha/"), line
    assert line.endswith(f": decisions {keep} gone, {junk} new"), line
    undone(site, act)
    assert listed(site) == [], "the act undone: the keep active then and now, the junk active at neither"


@budget(load="db", seconds=60)
def test_a_retired_junk_decision_lists_the_page_until_undone(site):
    credit(site, "junk")
    junk = decision(site)
    act = retired(site, [junk])
    (line,) = listed(site)
    assert line.endswith(f": decisions {junk} gone"), line
    undone(site, act)
    assert listed(site) == [], "retired then restored: active then and now"


@budget(load="db", seconds=60)
def test_a_retired_keep_is_listed(site):
    credit(site, "keep")
    keep = decision(site)
    retired(site, [keep])
    (line,) = listed(site)
    assert line.endswith(f": decisions {keep} gone"), "a database-only report lists every changed decision"


@budget(load="db", seconds=90)
def test_another_series_decision_is_not_seen(site):
    """D2b: agreement is not counted, the known limit; the own keep's retirement is."""
    credit(site, "keep")
    unit = credit_unit(site)
    upsert(site, row("Beta", *unit, "junk", decided_at=LATER), row("Gamma", *unit, "junk", decided_at=LATER))
    assert listed(site) == [], "other series' decisions matching a unit list nothing"


@budget(load="db", seconds=90)
def test_a_file_an_agreement_decided_is_not_listed_for_a_further_agreeing_row(site):
    credit(site, "junk", series="Beta")
    credit(site, "junk", series="Gamma")
    site.download("Alpha", 3, cbz(pages=4, seed="Alpha 3", credit=True))
    site.parts()
    assert site.rows("SELECT count(*) FROM junk_candidate WHERE closed_at IS NULL AND series_key = 'Alpha'") == [(0,)]
    confirmed(site)
    file = file_id(site, "Alpha")
    assert site.rows(
        "SELECT edit::jsonb -> 'drop_pages' FROM chapter_edit WHERE chapter_id = "
        "(SELECT junk_chapter FROM published_file WHERE id = %s)",
        file,
    ) == [([4],)], "set up: agreed"
    upsert(site, row("Delta", *credit_unit(site), "junk", decided_at=LATER))
    assert [ln for ln in listed(site) if ln.startswith(f"file {file} ")] == [], "another series' row is not seen"


@budget(load="db", seconds=60)
def test_a_claude_decision_superseding_an_import_of_the_same_verdict_is_listed(site):
    """An accepted false positive: the same verdict, but another decision decides the unit."""
    site.download("Alpha", 3, cbz(pages=4, seed="Alpha 3", credit=True))
    site.parts()
    ((kind, key),) = site.rows("SELECT kind, key FROM junk_candidate")
    upsert(site, row("Alpha", kind, key, "junk", decider="import"))
    confirmed(site)
    upsert(site, row("Alpha", kind, key, "junk", decider="claude", decided_at=LATER))
    assert site.rows("SELECT count(*) FROM junk_decision WHERE superseded_by IS NOT NULL") == [(1,)], "set up"
    (line,) = listed(site)
    assert " gone, " in line, line
    assert line.endswith(" new"), line


@budget(load="db", seconds=60)
def test_a_decision_near_a_units_key_lists_the_file_and_one_beyond_the_match_distance_does_not(site):
    file = credit(site, "keep")
    ((text,),) = site.rows("SELECT scan FROM chapter_edit")
    key = max((u for u in json.loads(text)["edges"] if u["sig"]), key=lambda u: u["page"])["sig"]
    upsert(site, row("Alpha", "page", flipped(key, 7), "junk", decided_at=LATER))
    assert listed(site) == [], "7 bits off the unit's tile: no match, as the lookup matches"
    upsert(site, row("Alpha", "page", flipped(key, 6), "junk", decided_at=LATER))
    ((near,),) = site.rows("SELECT id FROM junk_decision WHERE key = %s", flipped(key, 6))
    (line,) = listed(site)
    assert line.startswith(f"file {file} "), line
    assert line.endswith(f": decisions {near} new"), "6 bits off: within the match distance"


@budget(load="db", seconds=60)
def test_a_global_decision_written_after_the_scan_matching_a_unit_lists_the_file(site):
    file = credit(site, "keep")
    upsert(site, row(store.GLOBAL, *credit_unit(site), "junk", decided_at=LATER))
    ((glob,),) = site.rows("SELECT id FROM junk_decision WHERE series_key = %s", store.GLOBAL)
    (line,) = listed(site)
    assert line.startswith(f"file {file} "), line
    assert line.endswith(f": decisions {glob} new"), "a global decision decides the series' units too"


@budget(load="db", seconds=60)
def test_a_changed_layout_is_reported(site):
    credit(site, "keep")
    site.rows("UPDATE series_conversion SET layout = 'strip' RETURNING series_id")
    (line,) = listed(site)
    assert line.endswith(": layout pages -> strip"), line


@budget(load="db", seconds=60)
@pytest.mark.parametrize(
    "change",
    [
        "UPDATE published_file SET joined_parts = 2 WHERE id = %s",
        "UPDATE published_file SET pending_error = 'stuck' WHERE id = %s",
        "UPDATE published_file SET state = 'unconfirmed' WHERE id = %s",
        "UPDATE series SET status = 'needs_human' WHERE id = (SELECT series_id FROM published_file WHERE id = %s)",
        "UPDATE series SET kavita_library_id = 99 WHERE id = (SELECT series_id FROM published_file WHERE id = %s)",
        "UPDATE published_file SET junk_chapter = NULL WHERE id = %s",
    ],
    ids=["joined", "busy", "unconfirmed", "series-not-ok", "out-of-scope", "no-junk-chapter"],
)
def test_a_file_a_rebuild_cannot_take_is_no_candidate(site, change):
    file = credit(site, "keep")
    redecided(site, [decision(site)], "junk")
    site.rows(change + " RETURNING 1", file)
    assert late(site) == [counted(0, 0)]


@budget(load="db", seconds=60)
def test_a_file_whose_original_was_never_recorded_is_listed_saying_so(site):
    file = credit(site, "keep")
    redecided(site, [decision(site)], "junk")
    site.rows("UPDATE published_file SET original = NULL WHERE id = %s RETURNING id", file)
    (line,) = listed(site)
    assert line.endswith(" new; no original recorded"), line


@budget(load="db", seconds=60)
def test_the_split_keeps_the_output_and_the_tabs_rows_are_listeds(site):
    """Plan status-controls: late.run formats late.listed as `junk late` printed before the split."""
    file = credit(site, "keep")
    keep = decision(site)
    redecided(site, [keep], "junk")
    junk = decision(site)
    ((path, series_id),) = site.rows("SELECT library_path, series_id FROM published_file WHERE id = %s", file)
    line = f"file {file} {path}: decisions {keep} gone, {junk} new"
    assert late(site) == [line, counted(1, 1)], "the old output, word for word"
    site.rows("UPDATE published_file SET original = NULL WHERE id = %s RETURNING id", file)
    assert late(site) == [f"{line}; no original recorded", counted(1, 1)]
    with closing(db.read_only(site.cfg)) as conn:
        found = junk_late.listed(site.cfg, conn)
    reasons = [f"decisions {keep} gone, {junk} new"]
    assert found == junk_late.Listing([junk_late.Late(file, series_id, "Alpha", path, reasons, original=False)], 1)
    controls = dashboard.Controls(site.cfg, None, lambda: db.open_database(site.cfg, builds=False))
    result = controls.late()
    assert result["files"] == [
        {"id": file, "series_id": series_id, "series": "Alpha", "path": path, "reasons": reasons, "original": False}
    ], "the tab's rows are listed's"
    assert result["seen"] == 1


@budget(load="db", seconds=60)
def test_the_run_reads_no_share(site):
    credit(site, "keep")
    redecided(site, [decision(site)], "junk")
    before = late(site)
    for key in ("library", "retention"):
        shutil.rmtree(config.abs_path(site.cfg["paths"][key]))
    assert late(site) == before, "the library and retention folders gone: the same lines"


@budget(load="db", seconds=60)
def test_a_kept_scan_missing_a_field_exits_1_naming_the_file(site, tmp_path, capsys):
    file = credit(site, "keep")
    site.rows("UPDATE chapter_edit SET scan = (scan::jsonb - 'edges')::text RETURNING 1")
    path = str(config_file(tmp_path, site.cfg))
    code = cli_main(path, "junk", "late")
    assert code == 1, "a kept scan that cannot be read stops the command"
    err = capsys.readouterr().err
    assert f"error: file {file}: its kept scan cannot be read" in err, "cli's handled path prints the 1 error line"
    # not "Traceback": a logging handler an earlier test in this worker left on a closed stream prints one of its own
    assert "CommandError" not in err, "a handled CommandError, not an unexpected error logged with its traceback"


@budget(load="db", seconds=60)
def test_an_edit_that_cannot_be_read_stops_the_command_naming_the_edit(site):
    file = credit(site, "keep")
    site.rows("UPDATE chapter_edit SET edit = '{}' RETURNING 1")
    with pytest.raises(errors.CommandError, match=f"file {file}: its edit cannot be read"):
        late(site)


@budget(load="db", seconds=10)
def test_junk_late_on_an_unbuilt_database_exits_2(tmp_path, capsys):
    cfg = site_cfg(tmp_path, built=False)
    assert cli_main(str(config_file(tmp_path, cfg)), "junk", "late") == 2
    assert "no database" in capsys.readouterr().err


def cli_main(path, *argv):
    return cli.main(["--config", path, *argv])


@budget(load="pool", seconds=60)
def test_a_new_band_decision_on_a_page_chapter_lists_the_file_naming_it(site):
    site.download("Alpha", 2, band_cbz("m2", on=3))
    site.parts()
    decide_junk(site.cfg, "keep")
    confirmed(site)
    ((band,),) = site.rows("SELECT id FROM junk_decision WHERE kind = 'band'")
    redecided(site, [band], "junk")
    ((junk,),) = site.rows("SELECT id FROM junk_decision WHERE kind = 'band' AND verdict = 'junk'")
    (line,) = listed(site)
    assert f"{junk} new" in line, line


@budget(load="pool", seconds=60)
def test_a_new_logo_decision_on_a_page_chapter_lists_the_file_naming_it(site):
    site.download("Alpha", 2, logo_cbz("k2"))
    site.parts()
    decide_junk(site.cfg, "keep")
    confirmed(site)
    redecided(site, [decision(site)], "junk")
    ((junk,),) = site.rows("SELECT id FROM junk_decision WHERE kind = 'logo' AND verdict = 'junk'")
    (line,) = listed(site)
    assert f"{junk} new" in line, line


# ---------------------------------------------------------------- strip chapters


def strip_series(site, series="Long"):
    if series not in site.mangas:
        site.world.kavita_series(series, layout="strip")
        site.mangas[series] = site.world.manga(series)


def decided(site, verdicts):
    """Decide every open candidate by its kind ({kind: verdict}, else keep) and run process, until none is offered."""
    for _ in range(4):
        with closing(db.connect(site.cfg)) as conn:
            rows = review.listing(conn, site.cfg, everything=True)
            for r in rows:
                review.decide(conn, [r["id"]], verdicts.get(r["kind"], "keep"), None, db.now(conn))
        if not rows:
            return
        site.world.run(process)


@budget(load="pool", seconds=60)
def test_a_new_logo_decision_on_a_strip_chapter_lists_the_file_naming_it(site, monkeypatch):
    monkeypatch.setattr(ocr, "text", lambda _im, _device: "")
    strip_series(site)
    site.download("Long", 2, strip_logo_cbz("s2"))
    site.parts()
    decided(site, {})
    confirmed(site)
    assert late(site) == [counted(1, 0)], "a strip file with nothing changed: nothing listed"
    ((logo,),) = site.rows("SELECT id FROM junk_decision WHERE kind = 'logo'")
    redecided(site, [logo], "junk")
    ((junk,),) = site.rows("SELECT id FROM junk_decision WHERE kind = 'logo' AND verdict = 'junk'")
    (line,) = listed(site)
    assert f"{logo} gone, {junk} new" in line, line


MARK_ROWS = 2600  # panels_cbz: a row of the 5th panel (page 2's first, rows 2500-2900)


def mark_block(site):
    """Return the scan's edge block holding MARK_ROWS: the band the tests decide junk."""
    ((text,),) = site.rows("SELECT scan FROM junk_scan ORDER BY chapter_id DESC LIMIT 1")
    return next(b for b in json.loads(text)["blocks"] if b["start"] <= MARK_ROWS < b["end"])


def marked(site, panels, number=3):
    """Publish chapter `number` of Long (panels_cbz(panels)) with its mark band an imported junk block decision.

    Every other candidate is kept, a tail piece judged junk. Returns the file's id.
    """
    strip_series(site)
    site.download("Long", number, panels_cbz(panels))
    site.parts()
    upsert(site, row("Long", "block", mark_block(site)["sig"], "junk", decider="import"))
    site.world.run(process)
    decided(site, {"piece": "junk"})
    confirmed(site)
    return file_id(site, "Long")


@budget(load="pool", seconds=90)
def test_a_strip_removals_decision_retired_lists_the_file_until_undone(site, monkeypatch):
    monkeypatch.setattr(ocr, "text", lambda _im, _device: KEYWORD_TEXT)
    file = marked(site, ["a2", "b2", "c2", "d2", "mark", "mark"])
    assert late(site) == [counted(1, 0)], "a strip file with nothing changed: nothing listed"
    ((mark,),) = site.rows("SELECT id FROM junk_decision WHERE decider = 'import'")
    act = retired(site, [mark])
    (line,) = listed(site)
    assert line.startswith(f"file {file} "), line
    assert f"{mark} gone" in line, line
    undone(site, act)
    assert listed(site) == [], "the decision active again"


@budget(load="pool", seconds=90)
def test_a_watermark_learned_since_lists_the_strip(site, monkeypatch):
    monkeypatch.setattr(ocr, "text", lambda _im, _device: KEYWORD_TEXT)
    marked(site, ["a3", "b3", "c3", "d3", "mark", "f3"])
    ((edit, watermarks),) = site.rows("SELECT edit, scan_watermarks FROM chapter_edit")
    assert "piece" in {r["why"] for r in json.loads(edit)["strip_removed"]}, "set up: a tail piece removed"
    assert watermarks == [], "set up: no watermark known at its decide"
    ((key,),) = site.rows("SELECT key FROM junk_decision WHERE decider = 'import'")
    site.rows("INSERT INTO junk_watermark (series_key, key) VALUES ('Long', %s) RETURNING key", key)
    (line,) = listed(site)
    assert line.endswith(": watermark keys 1"), line


@budget(load="pool", seconds=90)
def test_a_watermark_the_files_own_decide_found_is_not_listed(site, monkeypatch):
    """Chapter 2 ends with the mark band twice, decided junk in the review that leads to Done: its own watermark."""
    monkeypatch.setattr(ocr, "text", lambda _im, _device: KEYWORD_TEXT)
    strip_series(site)
    site.download("Long", 2, panels_cbz(["a2", "b2", "c2", "d2", "mark", "mark"]))
    site.parts()
    sig = mark_block(site)["sig"]
    for _ in range(4):
        with closing(db.connect(site.cfg)) as conn:
            rows = review.listing(conn, site.cfg, everything=True)
            for r in rows:
                review.decide(conn, [r["id"]], "junk" if r["key"] == sig else "keep", None, db.now(conn))
        if not rows:
            break
        site.world.run(process)
    confirmed(site)
    assert site.rows("SELECT count(*) FROM junk_watermark") == [(1,)], "set up: the decide found the watermark"
    assert late(site) == [counted(1, 0)], "the file's own watermark is no key learned since"


@budget(load="pool", seconds=90)
def test_a_retired_piece_decision_the_edit_names_lists_the_strip(site, monkeypatch):
    """The edit's removed tail pieces are units: their signatures, though the kept scan measured none of them."""
    monkeypatch.setattr(ocr, "text", lambda _im, _device: KEYWORD_TEXT)
    marked(site, ["a3", "b3", "c3", "d3", "mark", "f3"])
    site.rows("UPDATE chapter_edit SET scan = jsonb_set(scan::jsonb, '{measured}', '{}')::text RETURNING 1")
    ((piece,),) = site.rows("SELECT id FROM junk_decision WHERE kind = 'piece' AND verdict = 'junk'")
    retired(site, [piece])
    (line,) = listed(site)
    assert line.endswith(f": decisions {piece} gone"), line


@budget(load="pool", seconds=90)
def test_a_cut_decision_the_edit_names_retired_lists_the_strip_and_one_recorded_after_does_not(site, monkeypatch):
    data, sc = chained_strip(site, monkeypatch)

    def cut(rows, at):
        text = chain_text("below", span_segment(strip_rows(data), rows), src={"file": "c.cbz", "sha256": "a" * 64})
        return {**row("Long", "cut", chains.key_span(chains.parse(text)), "junk", decided_at=at), "chain": text}

    imported(site.cfg, {**cut(tuple(sc["spans"][-1]), "2026-11-01T00:00:00+00:00"), "credit": False})
    decide_junk(site.cfg, "keep")
    confirmed(site)
    ((cut_id,),) = site.rows("SELECT id FROM junk_decision WHERE kind = 'cut'")
    assert late(site) == [counted(1, 0)], "set up: nothing changed"
    imported(site.cfg, {**cut(tuple(sc["spans"][-2]), LATER), "credit": False})
    assert listed(site) == [], "D5b: a cut decision recorded after the scan is not seen"
    act = retired(site, [cut_id])
    (line,) = listed(site)
    assert line.endswith(f": cut decisions gone {cut_id}"), line
    undone(site, act)
    assert listed(site) == [], "the cut decision active again"


@budget(load="pool", seconds=90)
def test_a_strip_edit_with_a_cut_range_is_listed_for_a_later_global_piece_decision_or_series_block_keep(
    site, monkeypatch
):
    """D8: its decide may have rendered tail pieces the kept scan does not hold; neither decision matches a unit."""
    data, sc = chained_strip(site, monkeypatch)
    src = {"file": "c.cbz", "sha256": "a" * 64}
    text = chain_text("below", span_segment(strip_rows(data), tuple(sc["spans"][-1])), src=src)
    cut = row("Long", "cut", chains.key_span(chains.parse(text)), "junk", decided_at="2026-11-01T00:00:00+00:00")
    imported(site.cfg, {**cut, "chain": text, "credit": False})
    decide_junk(site.cfg, "keep")
    confirmed(site)
    ((edit,),) = site.rows("SELECT edit FROM chapter_edit")
    assert "cut" in {r["why"] for r in json.loads(edit)["strip_removed"]}, "set up: a cut range"
    upsert(site, row("Beta", "block", FAR, "keep", decided_at=LATER))
    assert listed(site) == [], "another series' block keep is not the series'"
    upsert(site, row(store.GLOBAL, "piece", FAR, "junk", decided_at=LATER))
    ((piece,),) = site.rows("SELECT id FROM junk_decision WHERE kind = 'piece' AND series_key = %s", store.GLOBAL)
    (line,) = listed(site)
    assert line.endswith(f": decisions {piece} new"), line
    upsert(site, row("Long", "block", FAR, "keep", decided_at=LATER))
    ((keep,),) = site.rows(
        "SELECT id FROM junk_decision WHERE kind = 'block' AND series_key = 'Long' AND key = %s", FAR
    )
    (line,) = listed(site)
    assert line.endswith(f": decisions {piece} new, {keep} new"), line
    site.rows(
        """UPDATE chapter_edit SET edit = jsonb_set(edit::jsonb, '{strip_removed}', (SELECT coalesce(jsonb_agg(x),
            '[]') FROM jsonb_array_elements(edit::jsonb -> 'strip_removed') x WHERE x ->> 'why' <> 'cut'))::text
        RETURNING 1"""
    )
    assert listed(site) == [], "the cut range taken out: neither decision matches a unit"


@budget(load="pool", seconds=90)
def test_a_strip_edit_whose_match_names_a_chained_decision_is_listed_for_a_later_piece_decision(site, monkeypatch):
    """D8: a chained decision's match may have rendered tail pieces; the edit's other ranges taken out of it."""
    _, sc = chained_strip(site, monkeypatch)
    band = sc["blocks"][-2]  # panel e, in the tail half
    imported(
        site.cfg,
        {
            **row("Long", "block", band["sig"], "junk", decider="import"),
            "chain": chain_text("below", {"kind": "edge"}, src=None),
        },
    )
    decide_junk(site.cfg, "keep")
    confirmed(site)
    site.rows(
        """UPDATE chapter_edit SET edit = jsonb_set(edit::jsonb, '{strip_removed}', (SELECT jsonb_agg(x)
            FROM jsonb_array_elements(edit::jsonb -> 'strip_removed') x WHERE x ->> 'why' = 'match'))::text
        RETURNING 1"""
    )
    ((edit,),) = site.rows("SELECT edit FROM chapter_edit")
    assert {r["why"] for r in json.loads(edit)["strip_removed"]} == {"match"}, "set up: the chained match alone"
    assert listed(site) == [], "set up: nothing changed"
    upsert(site, row(store.GLOBAL, "piece", FAR, "junk", decided_at=LATER))
    ((piece,),) = site.rows("SELECT id FROM junk_decision WHERE kind = 'piece'")
    (line,) = listed(site)
    assert line.endswith(f": decisions {piece} new"), "the named decision's chain counts"
    site.rows(
        """UPDATE chapter_edit SET edit = jsonb_set(edit::jsonb, '{strip_removed,0,decision}', '999999')::text
        RETURNING 1"""
    )
    file = file_id(site, "Long")
    with pytest.raises(errors.CommandError, match=f"file {file}: its edit names junk decision 999999"):
        late(site)


# ---------------------------------------------------------------- the kept scan's clearing and state reset


@budget(load="db", seconds=60)
def test_export_clears_the_kept_scans_past_retention_and_keeps_younger_ones(site):
    credit(site, "keep")
    credit(site, "keep", series="Beta")
    ((alpha,),) = site.rows("SELECT junk_chapter FROM published_file WHERE id = %s", file_id(site, "Alpha"))
    site.rows("UPDATE chapter_edit SET scan_at = '2000-01-01T00:00:00+00:00' WHERE chapter_id = %s RETURNING 1", alpha)
    site.world.run(export)
    assert site.rows(
        "SELECT scan IS NULL, scan_watermarks IS NULL, scan_at IS NULL FROM chapter_edit WHERE chapter_id = %s", alpha
    ) == [(True, True, True)], "the old scan cleared, its 3 columns"
    assert site.rows("SELECT count(*) FROM chapter_edit WHERE scan IS NOT NULL") == [(1,)], "the younger one kept"
    assert late(site) == [counted(1, 0)], "a cleared scan's file is no candidate"
    site.world.cfg = {**site.world.cfg, "export": {**site.world.cfg["export"], "retention_days": 0}}
    site.world.run(export)
    assert site.rows("SELECT count(*) FROM chapter_edit WHERE scan IS NOT NULL") == [(0,)], "retention 0 clears all"


@budget(load="db", seconds=60)
def test_after_state_reset_nothing_is_listed(site):
    credit(site, "keep")
    redecided(site, [decision(site)], "junk")
    assert len(listed(site)) == 1, "set up: listed"
    with closing(db.connect(site.cfg)) as conn:
        state.reset(site.cfg, conn)
    assert late(site) == [counted(0, 0)], "the edits and their scans are gone"


# ---------------------------------------------------------------- the rule (pure)

SCAN_AT = "2026-12-01T12:00:00+00:00"
SIG = "aeca58e54e629627:13a5c4d7f0e1b2c3|1.3333333333333333"  # a signable key
FAR = "51359a1ab19d69d8:ec5a3b280f1e4d3c|1.3333333333333333"  # a signable key no tile of SIG matches


def change(n, *, verdict="junk", decided_at=LATER, active=True, **more):
    return junk_late.Change(
        n,
        "Long",
        more.get("kind", "block"),
        SIG,
        verdict,
        "human",
        more.get("chained", False),
        decided_at,
        more.get("superseded_at"),
        tuple(more.get("events", ())),
        active,
    )


def kept(units=(), removed=(), **more):
    """Return a strip file's facts: units [(rows, changes)] of key SIG, the edit's removed [(start, end, why)]."""
    return junk_late.Facts(
        [(chapter_scan.Unit(more.get("kind", "block"), SIG, rows), list(hits)) for rows, hits in units],
        [(s, e) for s, e, _ in removed],
        {why for _, _, why in removed},
        list(more.get("named_cuts", ())),
        list(more.get("named_matches", ())),
        SCAN_AT,
        more.get("layout", "strip"),
        list(more.get("watermarks", ())),
        more.get("layout_now", more.get("layout", "strip")),
    )


def reasons(k, pieces=(), marks=()):
    return junk_late.reasons(k, list(pieces), set(marks))


@budget(load="pure")
@pytest.mark.parametrize(
    ("c", "active"),
    [
        (change(1, decided_at="2026-12-02T00:00:00+00:00"), False),
        (change(1, decided_at="2026-11-01T00:00:00+00:00", superseded_at="2026-12-02T00:00:00+00:00"), True),
        (change(1, decided_at="2026-11-01T00:00:00+00:00", superseded_at="2026-11-30T00:00:00+00:00"), False),
        (change(1, decided_at="2026-11-01T00:00:00+00:00", events=[("2026-12-02T00:00:00+00:00", "retired")]), True),
        (change(1, decided_at="2026-11-01T00:00:00+00:00", events=[("2026-11-30T00:00:00+00:00", "retired")]), False),
        (
            change(
                1,
                decided_at="2026-11-01T00:00:00+00:00",
                events=[("2026-11-30T00:00:00+00:00", "retired"), ("2026-12-02T00:00:00+00:00", "restored")],
            ),
            False,
        ),
        (
            change(
                1,
                decided_at="2026-11-01T00:00:00+00:00",
                events=[("2026-11-29T00:00:00+00:00", "retired"), ("2026-11-30T00:00:00+00:00", "restored")],
            ),
            True,
        ),
    ],
    ids=[
        "written-after",
        "superseded-after",
        "superseded-before",
        "retired-after",
        "retired-before",
        "retired-before-restored-after",
        "retired-and-restored-before",
    ],
)
def test_a_decisions_activity_at_a_time(c, active):
    assert junk_late.active_at(c, SCAN_AT) is active


@budget(load="pure")
def test_written_and_retired_both_after_the_scan_is_no_change():
    c = change(1, events=[("2099-01-02T00:00:00+00:00", "retired")], active=False)
    assert reasons(kept([((100, 200), [c])])) == [], "inactive then and now"


@budget(load="pure")
def test_a_new_junk_on_a_unit_the_edit_removed_lists_the_strip():
    """F1: no junk is skipped: a new chainless junk can move cards, watermarks and seeds."""
    assert reasons(kept([((100, 200), [change(7)])], [(100, 200, "match")])) == ["decisions 7 new"]


@budget(load="pure")
def test_a_new_keep_on_a_unit_the_edit_removed_no_row_of_is_skipped_and_on_a_removed_one_it_lists():
    keep = change(7, verdict="keep")
    assert reasons(kept([((100, 200), [keep])], [(300, 400, "match")])) == [], "D6: its rows stay kept"
    assert reasons(kept([((100, 200), [keep])], [(100, 200, "match")])) == ["decisions 7 new"]
    assert reasons(kept([((100, 200), [keep])], [(150, 300, "match")])) == ["decisions 7 new"], "partly removed"
    chained = change(7, verdict="keep", chained=True)
    assert reasons(kept([((100, 200), [chained])])) == ["decisions 7 new"], "a keep with a chain is not skipped"


@budget(load="pure")
def test_a_new_keep_on_a_block_a_rule_removed_lists_the_strip():
    """M1: a rule-removed block's range has no hash: judged by its rows."""
    assert reasons(kept([((100, 200), [change(7, verdict="keep")])], [(100, 200, "rule:domain-junk")])) == [
        "decisions 7 new"
    ]


@budget(load="pure")
def test_a_page_units_new_keep_is_never_skipped():
    k = kept([(None, [change(7, verdict="keep")])], layout="pages", kind="page")
    assert reasons(k) == ["decisions 7 new"]


@budget(load="pure")
def test_a_changed_piece_decision_lists_a_strip_whose_decide_may_have_rendered_pieces():
    """D8: an edit with a card or cut range, or a match naming a chained decision, may hold rendered tail pieces."""
    piece = change(8, kind="piece")
    keep = change(9, kind="block", verdict="keep")
    assert reasons(kept(removed=[(0, 10, "card")]), [piece]) == ["decisions 8 new"]
    assert reasons(kept(removed=[(0, 10, "cut")]), [keep]) == ["decisions 9 new"], "the series' new block keep"
    assert reasons(kept(removed=[(0, 10, "match")], named_matches=[(SIG, True)]), [piece]) == ["decisions 8 new"]
    assert reasons(kept(removed=[(0, 10, "match")], named_matches=[(SIG, False)]), [piece]) == [], "no render"
    assert reasons(kept(removed=[(0, 10, "card")], layout="pages"), [piece]) == [], "a page file renders no piece"


@budget(load="pure")
def test_a_cut_decision_the_edit_names_lists_the_strip_once_gone():
    """D5b."""
    gone = change(9, kind="cut", active=False, decided_at="2026-11-01T00:00:00+00:00")
    assert reasons(kept(removed=[(0, 10, "cut")], named_cuts=[gone])) == ["cut decisions gone 9"]
    active = change(9, kind="cut", decided_at="2026-11-01T00:00:00+00:00")
    assert reasons(kept(removed=[(0, 10, "cut")], named_cuts=[active])) == []


@budget(load="pure")
def test_a_watermark_learned_since_lists_the_strip_when_it_matches_a_unit_or_a_named_match():
    assert reasons(kept([((100, 200), [])]), marks=[SIG]) == ["watermark keys 1"], "it matches a unit"
    assert reasons(kept(named_matches=[(SIG, False)]), marks=[SIG]) == ["watermark keys 1"], "F3: a named match's key"
    assert reasons(kept([((100, 200), [])]), marks=[FAR]) == [], "matching nothing"
    assert reasons(kept([((100, 200), [])], watermarks=[SIG]), marks=[SIG]) == [], "known at the scan"


@budget(load="pure")
def test_changes_count_from_10_seconds_before_the_scan():
    """D9b: a decide reads its decisions up to MARGIN before Done stamps scan_at."""
    inside = change(7, decided_at="2026-12-01T11:59:55+00:00")
    outside = change(7, decided_at="2026-12-01T11:59:49+00:00")
    assert reasons(kept([((100, 200), [inside])])) == ["decisions 7 new"], "5 s before: inside the margin"
    assert reasons(kept([((100, 200), [outside])])) == [], "11 s before: seen by the decide"


@budget(load="pure")
def test_a_line_names_5_decisions_and_counts_the_rest_with_how_each_changed():
    old = "2026-11-01T00:00:00+00:00"
    hits = [change(n) for n in range(1, 6)]
    back = change(3, decided_at=old, events=[("2026-11-30T00:00:00+00:00", "retired"), (LATER, "restored")])
    hits += [change(6, decided_at=old, active=False), back._replace(id=7)]
    assert reasons(kept([((100, 200), hits)])) == ["decisions 1 new, 2 new, 3 new, 4 new, 5 new (+2 more)"]
    assert reasons(kept([((100, 200), [back, change(6, decided_at=old, active=False)])])) == [
        "decisions 3 back, 6 gone"
    ]


@budget(load="pure")
def test_a_layout_change_is_a_reason():
    assert reasons(kept(layout="pages", layout_now="strip")) == ["layout pages -> strip"]


# ---------------------------------------------------------------- unit_keys: every unit a decide looks up


def fake(n, kind, key, verdict):
    return db_row(
        id=n,
        series_key="S",
        kind=kind,
        key=key,
        verdict=verdict,
        decider="human",
        decided_at="2026-01-01T00:00:00+00:00",
        chain=None,
        credit=False,
        bundle=False,
    )


POLICIES = {  # verdicts a recording decide returns, so the decide walks each of its paths
    "none": lambda _kind, _key: None,
    "junk": lambda _kind, _key: "junk",
    "keep": lambda _kind, _key: "keep",
    "probe-junk": lambda kind, _key: "junk" if kind == "probe" else None,
    "half-junk": lambda _kind, key: "junk" if sum(key.encode()) % 2 else None,
}


def recording(answer):
    """Return (decide_unit, lookups): a decide_unit recording every (kind, key) it is asked, answering by answer."""
    seen = []

    def decide_unit(kind, key):
        seen.append((kind, key))
        found = answer(kind, key)
        return found if found is None or not isinstance(found, str) else fake(len(seen), kind, key, found)

    return decide_unit, seen


def extracted(tmp_path, name, data):
    work = tmp_path / name
    work.mkdir()
    (work / "x.cbz").write_bytes(data)
    paths, names, sizes, measured = junk_stage.extract(work / "x.cbz", {}, work / "pages")
    return chapter_scan.Extracted(paths, names, sizes), [m["junk_signature"] is None for m in measured]


def joined_strip(tmp_path):
    """Return a strip with a head block, a short line, a tail block of 2 hard joins and a joined banner block."""
    im = fx.stack(
        fx.manga_page((800, 950), seed=1), (40, 800), fx.blob(3, (800, 30)), (40, 800),
        fx.manga_page((800, 3000), seed=3), (60, 800),
        fx.stack(fx.manga_page((800, 500), seed=4), fx.warning_banner(width=800, height=200)),
    )  # fmt: skip
    work = tmp_path / "joined"
    work.mkdir()
    im.save(work / "001.png")
    return chapter_scan.Extracted([work / "001.png"], ["001.png"], [im.size])


def stage_scans(tmp_path):
    """Return [(scan, render)] the stage's scan functions make of strip, page and stitched chapters."""
    out: list[tuple[chapter_scan.Scan, Callable[[int, int], Image.Image] | None]] = [
        (chapter_scan.scan_strip(pages, "cpu", 1, want={}), chapter_scan.renderer(pages))
        for pages in (joined_strip(tmp_path), extracted(tmp_path, "logo", strip_logo_cbz("s2"))[0])
    ]
    for name, data in (
        ("credit", cbz(pages=4, seed="A 3", credit=True)),
        ("band", band_cbz("m2", on=3)),
        ("page-logo", logo_cbz("k2")),
    ):
        pages, uniform = extracted(tmp_path, name, data)
        out.append((chapter_scan.scan_pages(pages, uniform, strip.page_aspect([pages.sizes]) or [], {}), None))
    pages, uniform = extracted(tmp_path, "stitched", stitched_band_cbz())
    offers = page_units.PageOffers({0}, {0: page_units.BandOffer("bottom", 3 * H + SEAM)})
    sc = chapter_scan.scan_pages(pages, uniform, [H / W], {}, chapter_scan.PageScanOptions(offers))
    assert sc["split"] is True, "set up: the chapter is stitched"
    out.append((sc, None))
    return out


@budget(load="fs", seconds=60)
def test_unit_keys_hold_every_unit_a_decide_of_the_scan_looks_up(tmp_path, monkeypatch):
    """The decide owns what is looked up; unit_keys follows it. A tail piece the decide renders is in no scan."""
    monkeypatch.setattr(ocr, "text", lambda _im, _device: KEYWORD_TEXT)
    looked: set[str] = set()
    for made_scan, render in stage_scans(tmp_path):
        keys = {(u.kind, u.key) for u in chapter_scan.unit_keys(made_scan)}
        for name, policy in POLICIES.items():
            decide_unit, seen = recording(policy)
            chapter_scan.apply(made_scan, decide_unit, chapter_scan.ApplyOptions(render=render))
            assert set(seen) <= keys, f"{made_scan['layout']} scan, {name}: looked up but not in unit_keys"
            looked |= {kind for kind, _ in seen}
    assert looked == set(store.AGREE_KINDS), f"set up: every unit kind is looked up ({looked})"

    (tmp_path / "chains").mkdir()
    x = scanned(tmp_path / "chains")
    made: set[tuple[str, str]] = set()

    def rendering(start, end):
        im = x.render(start, end)
        m = strip_units.measure_piece(im)
        if m["sig"] is not None:
            made.add(("piece", m["sig"]))
        return im

    decide_unit, seen = recording(deciding(x.sc))
    sc: chapter_scan.StoredStripScan = {**x.sc, "marks": [], "badge_keys": [], "badges": [], "badge_skipped": []}
    chapter_scan.apply(sc, decide_unit, chapter_scan.ApplyOptions(cuts=[credit_lines(x, "s5a")], render=rendering))
    assert made & set(seen), "set up: a tail piece the scan never measured is rendered and looked up"
    assert set(seen) - made <= {(u.kind, u.key) for u in chapter_scan.unit_keys(sc)}, "but the rendered ones"


# ---------------------------------------------------------------- published_file.junk_chapter


def junk_chapter(world, file):
    ((found,),) = world.rows("SELECT junk_chapter FROM published_file WHERE id = %s", file)
    return found


def newest_download(world):
    ((found,),) = world.rows("SELECT max(id) FROM chapter WHERE kind = 'download'")
    return found


@pytest.fixture
def world(tmp_path):
    return World(tmp_path)


@budget(load="db", seconds=60)
def test_a_rebuild_sets_junk_chapter_when_it_settles_not_while_queued_and_a_restore_puts_it_back(world, monkeypatch):
    first = published(world)
    assert first["junk_chapter"] == newest_download(world), "set at publish: the chapter whose edit it carries"
    rebuild(world, first["id"])
    with monkeypatch.context() as m:
        m.setattr(rewrite, "finish_all", lambda _ctx: None)
        run_rebuild(world)
        assert world.rows("SELECT pending_copy IS NOT NULL FROM published_file WHERE id = %s", first["id"]) == [
            (True,)
        ], "set up: queued"
        assert junk_chapter(world, first["id"]) == first["junk_chapter"], "a queued replace leaves it"
    world.run(export)
    rebuilt = newest_download(world)
    assert rebuilt != first["junk_chapter"], "set up: the rebuild is its own chapter"
    assert junk_chapter(world, first["id"]) == rebuilt, "set at settle with the replace's values"
    reread(world)
    assert restore(world, first["id"]) == (1, [])
    world.run(export)
    assert junk_chapter(world, first["id"]) == first["junk_chapter"], "a restore puts it back"


@budget(load="db", seconds=60)
def test_a_dropped_replace_leaves_junk_chapter(world, monkeypatch):
    first = published(world)
    rebuild(world, first["id"])
    with monkeypatch.context() as m:
        m.setattr(rewrite, "finish_all", lambda _ctx: None)
        run_rebuild(world)
    world.rows("UPDATE published_file SET pending_attempts = 99 WHERE id = %s RETURNING id", first["id"])
    with closing(db.connect(world.cfg)) as conn:
        rewrite.drop(conn, first["id"], 3)
    world.run(export)
    assert junk_chapter(world, first["id"]) == first["junk_chapter"]


@budget(load="db", seconds=60)
def test_a_restore_of_a_version_recorded_without_junk_chapter_writes_null(world):
    first = published(world)
    rebuild(world, first["id"])
    run_rebuild(world)
    reread(world)
    world.rows(  # as previous_values recorded before schema 0084
        "UPDATE published_file SET previous_values = previous_values #- '{before,junk_chapter}' WHERE id = %s"
        " RETURNING id",
        first["id"],
    )
    assert restore(world, first["id"]) == (1, [])
    world.run(export)
    assert junk_chapter(world, first["id"]) is None


@budget(load="db", seconds=60)
def test_a_better_copy_sets_junk_chapter_at_settle(world):
    bulk_library(world)
    copy(world, width=20)
    through(world)
    ((file, found),) = world.rows("SELECT id, junk_chapter FROM published_file WHERE origin = 'pipeline'")
    assert found == newest_download(world), f"file {file}: the copy's chapter"


@budget(load="db", seconds=60)
def test_a_conversion_sets_junk_chapter_at_settle(world):
    _kid, adopted, _ = converted(world)
    file = adopted["Ch.1.cbz"]["id"]
    assert adopted["Ch.1.cbz"]["junk_chapter"] is None, "an adopted file passed no junk"
    ((conversion,),) = world.rows("SELECT id FROM chapter WHERE published_file_id = %s", file)
    assert junk_chapter(world, file) == conversion


@budget(load="db", seconds=60)
def test_a_join_clears_junk_chapter(world):
    joins_published(world, "Chapter 3.1", "Chapter 3.2")
    assert world.rows("SELECT count(junk_chapter) FROM published_file WHERE origin = 'pipeline'") == [(2,)], "set up"
    world.run(export)  # joins them
    assert world.rows(
        "SELECT junk_chapter FROM published_file WHERE library_path = %s", f"library/{JOINS_SERIES}/Ch.3.cbz"
    ) == [(None,)], "its pages come from several downloads: no single junk edit"


@budget(load="db", seconds=60)
def test_after_state_reset_a_queued_replace_settles_and_an_older_version_is_restored(world, monkeypatch):
    first = published(world)
    rebuild(world, first["id"])
    with monkeypatch.context() as m:
        m.setattr(rewrite, "finish_all", lambda _ctx: None)
        run_rebuild(world)
    rebuilt = newest_download(world)
    with closing(db.connect(world.cfg)) as conn:
        state.reset(world.cfg, conn)
    world.run(export)
    assert junk_chapter(world, first["id"]) == rebuilt, "settled: a chapter id that names nothing now, no key broken"
    reread(world)
    assert restore(world, first["id"]) == (1, [])
    world.run(export)
    after = file_row(world, first["id"])
    assert (after["junk_chapter"], after["pending_path"]) == (first["junk_chapter"], None), "restored"
