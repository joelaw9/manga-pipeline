"""Page removal (SPEC "Retroactive updates", page removal): named pages taken out of a published file."""

import io
import json
import zipfile
from contextlib import closing

import numpy as np
import psycopg
import pytest
from PIL import Image

from manga_pipeline import (
    archive,
    cli,
    comicinfo,
    config,
    db,
    errors,
    export,
    images,
    intake,
    page_removal,
    process,
    rewrite,
    workflow,
)
from manga_pipeline.errors import Unreachable
from manga_pipeline.junk import frames, page_units, redecide, store

from tests.builders import config_file
from tests.test_better_copies import library
from tests.test_rebuilds import file_row, manga, published
from tests.test_restore import restore
from tests.test_rewrites import crash_after, progress, read, scan
from tests.timing import budget
from tests.world import World


@pytest.fixture
def world(tmp_path):
    return World(tmp_path)


def remove(world, file_id, *pages, decide=False):
    with closing(db.connect(world.cfg)) as conn:
        return page_removal.run(world.context(conn, "export"), file_id, list(pages), decide=decide)


def preview(world, file_id, *pages, decide=False):
    with closing(db.connect(world.cfg)) as conn:
        return page_removal.preview(world.cfg, conn, file_id, list(pages), decide=decide)


def path_of(world, row):
    return config.to_local(world.cfg, row["library_path"])


def page_bytes(path):
    with zipfile.ZipFile(path) as z:
        return [z.read(n) for n in archive.archive_pages(z.namelist())]


def staged_removals(world):
    return sorted(p.name for p in config.abs_path(world.cfg["paths"]["staging"]).glob("remove-*"))


def kid_of(world, row):
    return world.rows("SELECT kavita_series_id FROM series WHERE id = %s", row["series_id"])[0][0]


def settled(world):
    """Finish the queued removals and let Kavita re-read the files (their waits end)."""
    world.run(export)
    scan(world)
    world.run(export)


@pytest.fixture
def file(world):
    """Return a confirmed 4-page pipeline file of a page-layout series, Kavita listing it."""
    row = published(world)
    assert world.rows("SELECT layout FROM series_conversion WHERE series_id = %s", row["series_id"]) == [("pages",)]
    return row


@budget(load="db", seconds=60)
def test_removed_pages_leave_the_others_byte_for_byte_renumbered_and_recorded_as_a_restorable_replace(world, file):
    old = page_bytes(path_of(world, file))
    lines = remove(world, file["id"], 2, 0)
    assert len(lines) == 1, "without --decide, run returns only the removal line"
    assert lines[0].startswith(f"file {file['id']}: removing 2 page(s): "), lines
    assert file_row(world, file["id"])["carry_cover"] is True, "page 0 goes: Kavita's cover is regenerated"
    settled(world)
    after = file_row(world, file["id"])
    assert page_bytes(path_of(world, after)) == [old[1], old[3]], "the other pages, byte for byte, in order"
    xml = archive.read_comicinfo(path_of(world, after))
    assert xml is not None
    fields, before_fields = comicinfo.read_all(xml), comicinfo.read_all(archive.read_comicinfo(
        config.to_local(world.cfg, after["previous"])) or b"")  # fmt: skip
    assert fields["PageCount"] == "2", "PageCount set"
    assert {k: v for k, v in fields.items() if k != "PageCount"} == {
        k: v for k, v in before_fields.items() if k != "PageCount"
    }, "every other field kept"
    entries = comicinfo.read_pages(xml)
    assert [e["Image"] for e in entries] == ["0", "1"], "Page entries renumbered"
    assert after["junk"] == file["junk"], "junk counts junk decisions only"
    assert page_bytes(config.to_local(world.cfg, after["previous"])) == old, "the file before it is its previous"
    assert after["previous_values"]["before"]["library_path"] == file["library_path"], "its row recorded"
    assert after["pending_removed"] is None, "nothing left queued"


@budget(load="db", seconds=60)
@pytest.mark.parametrize(
    ("removed", "pages_read", "want"),
    [([0], 3, 2), ([3], 3, 3), ([1], 4, None)],
    ids=["before-the-read-page", "after-it", "read-in-full"],
)
def test_the_readers_progress_loses_the_removed_pages_it_had_read(world, file, removed, pages_read, want):
    kid = kid_of(world, file)
    name = path_of(world, file).name
    read(world, kid, name, pages_read)
    remove(world, file["id"], *removed)
    settled(world)
    got, pages = progress(world, kid)[name]
    if want is None:
        assert got >= pages == 3, "a file read in full stays read"
    else:
        assert (got, pages) == (want, 3), "the pages read less the removed ones among them"


@budget(load="db", seconds=60)
def test_rewrite_restore_puts_the_removed_pages_back(world, file):
    old = page_bytes(path_of(world, file))
    remove(world, file["id"], 1)
    settled(world)
    assert restore(world, file["id"]) == (1, []), "a removal is a replace: restorable"
    settled(world)
    assert page_bytes(path_of(world, file_row(world, file["id"]))) == old, "every page back"


@budget(load="db", seconds=60)
def test_a_joined_file_keeps_its_parts_and_original(world, file):
    world.rows(
        "UPDATE published_file SET joined_parts = 2, original = 'retention/x.cbz' WHERE id = %s RETURNING id",
        file["id"],
    )
    remove(world, file["id"], 3)
    settled(world)
    after = file_row(world, file["id"])
    assert (after["joined_parts"], after["original"]) == (2, "retention/x.cbz"), "the rest of the row stays"


@budget(load="db", seconds=60)
def test_a_bulk_files_pages_out_loses_the_removed_pages(world):
    library(world)
    ((row,),) = world.rows("SELECT to_jsonb(p) FROM published_file p WHERE library_path LIKE '%%Vol.1 Ch.2.cbz'")
    assert row["origin"] == "bulk"
    remove(world, row["id"], 3)
    settled(world)
    after = file_row(world, row["id"])
    assert row["pages_out"] is not None, "the bulk row records its pages_out"
    assert after["pages_out"] == row["pages_out"] - 1, "pages_out loses the removed page"
    assert len(page_bytes(path_of(world, after))) == 3


def _sql(query, key="id"):
    def change(world, row):
        world.rows(query, row[key])

    return change


def _missing(world, row):
    path_of(world, row).unlink()


def _no_comicinfo(world, row):
    path = path_of(world, row)
    with zipfile.ZipFile(path) as z:
        members = [(n, z.read(n)) for n in z.namelist() if not archive.is_comicinfo(n)]
    archive.write(path, members)


def _unreadable(world, row):
    path_of(world, row).write_bytes(b"not a zip")


def _bad_page_entry(world, row):
    path = path_of(world, row)
    xml = archive.read_comicinfo(path)
    assert xml is not None
    rewrite.copy_replacing(path, path.with_suffix(".x"), archive.COMICINFO, xml.replace(b'Image="1"', b'Image="x"'))
    path.with_suffix(".x").replace(path)


REFUSALS = {
    "not-confirmed": (_sql("UPDATE published_file SET state = 'unconfirmed' WHERE id = %s RETURNING id"), [1]),
    "adopted": (_sql("UPDATE published_file SET origin = 'library' WHERE id = %s RETURNING id"), [1]),
    "busy": (_sql("UPDATE published_file SET indexed_since = now()::text WHERE id = %s RETURNING id"), [1]),
    "series-not-ok": (_sql("UPDATE series SET status = 'needs_human' WHERE id = %s RETURNING id", "series_id"), [1]),
    "strip": (_sql("UPDATE series_conversion SET layout = 'strip' WHERE series_id = %s RETURNING 1", "series_id"), [1]),
    "no-layout": (_sql("DELETE FROM series_conversion WHERE series_id = %s RETURNING 1", "series_id"), [1]),
    "not-in-kavita": (_sql("UPDATE series SET kavita_series_id = NULL WHERE id = %s RETURNING id", "series_id"), [1]),
    "out-of-scope": (_sql("UPDATE series SET kavita_library_id = 999 WHERE id = %s RETURNING id", "series_id"), [1]),
    "missing": (_missing, [1]),
    "unreadable": (_unreadable, [1]),
    "bad-page-entry": (_bad_page_entry, [1]),
    "no-comicinfo": (_no_comicinfo, [1]),
    "negative": (None, [-1]),
    "out-of-range": (None, [4]),
    "twice": (None, [1, 1]),
    "every-page": (None, [0, 1, 2, 3]),
}


@budget(load="db", seconds=60)
@pytest.mark.parametrize("case", list(REFUSALS), ids=list(REFUSALS))
def test_a_refused_removal_queues_nothing_and_writes_nothing(world, file, case):
    change, pages = REFUSALS[case]
    if change is not None:
        change(world, file)
    with pytest.raises(errors.CommandError):
        remove(world, file["id"], *pages)
    assert file_row(world, file["id"])["pending_path"] is None, "nothing queued"
    assert staged_removals(world) == [], "nothing left in staging"


@budget(load="db", seconds=60)
def test_an_unknown_file_is_refused(world, file):
    with pytest.raises(errors.CommandError, match="no such published file"):
        remove(world, file["id"] + 1000, 0)


@budget(load="db", seconds=60)
def test_a_cover_page_is_the_cover_rewrites(world):
    library(world, cover=("Vol.1 Ch.2.cbz",))
    ((fid,),) = world.rows("SELECT id FROM published_file WHERE library_path LIKE '%%Vol.1 Ch.2.cbz'")
    with pytest.raises(errors.CommandError, match="volume covers"):
        remove(world, fid, 0)


@budget(load="db", seconds=60)
def test_kavitas_page_count_must_be_the_library_files(world, file, monkeypatch):
    real = world.kavita.series_files

    def files(kid):
        return [f | {"pages": f["pages"] + 1} for f in real(kid)]

    monkeypatch.setattr(world.kavita, "series_files", files)
    with pytest.raises(errors.CommandError, match="let Kavita read it first"):
        remove(world, file["id"], 1)
    assert staged_removals(world) == []


@budget(load="db", seconds=60)
def test_a_file_replaced_between_the_reads_is_refused_and_its_staged_copy_removed(world, file, monkeypatch):
    real = rewrite.copy_replacing

    def copying(*args, **kwargs):
        size = real(*args, **kwargs)
        world.rows("UPDATE published_file SET size = size + 1 WHERE id = %s RETURNING id", file["id"])
        return size

    monkeypatch.setattr(rewrite, "copy_replacing", copying)
    with pytest.raises(errors.CommandError, match="changed since it was read"):
        remove(world, file["id"], 1)
    assert file_row(world, file["id"])["pending_path"] is None
    assert staged_removals(world) == [], "its staged copy removed"


@budget(load="db", seconds=60)
def test_kavita_unreachable_stops_it_before_anything_is_written(world, file, monkeypatch):
    def down(_kid):
        service, why = "kavita", "down"
        raise Unreachable(service, why)

    monkeypatch.setattr(world.kavita, "series_files", down)
    with pytest.raises(Unreachable):
        remove(world, file["id"], 1)
    assert staged_removals(world) == []


@budget(load="db", seconds=60)
def test_retention_days_0_refuses(world, file):
    world.cfg["export"]["retention_days"] = 0
    with pytest.raises(workflow.Refused):
        remove(world, file["id"], 1)


@budget(load="db", seconds=60)
def test_a_staged_copy_gone_before_its_rename_gives_the_removal_up(world, file):
    remove(world, file["id"], 1)
    config.to_local(world.cfg, file_row(world, file["id"])["pending_staged"]).unlink()
    world.run(export)
    after = file_row(world, file["id"])
    assert (after["pending_path"], after["pending_removed"], after["size"]) == (None, None, file["size"])
    assert len(page_bytes(path_of(world, after))) == 4, "the file as it was"


@budget(load="db", seconds=60)
def test_a_crash_after_the_rename_settles_by_inode_even_when_the_volume_differs(world, file, monkeypatch):
    world.rows("UPDATE published_file SET comicinfo_volume = '7' WHERE id = %s RETURNING id", file["id"])
    remove(world, file["id"], 1)
    crash_after(monkeypatch, rewrite.STEP_RENAMED, path_of(world, file).name)
    with pytest.raises(KeyboardInterrupt):
        world.run(export)
    monkeypatch.undo()
    world.run(export)
    after = file_row(world, file["id"])
    assert after["pending_path"] is None, "settled"
    assert after["previous_values"] is not None, "as a replace"
    assert len(page_bytes(path_of(world, after))) == 3


@budget(load="db", seconds=60)
def test_dry_run_writes_the_pages_and_neighbours_and_queues_nothing(world, file):
    lines = preview(world, file["id"], 2)
    assert [line[:3] for line in lines] == ["  1", "* 2", "  3"], "the named page marked, its neighbours beside it"
    assert all(line.endswith(".png") for line in lines)
    out = config.abs_path(world.cfg["paths"]["scratch"]) / "remove-pages" / str(file["id"])
    assert sorted(p.name for p in out.iterdir()) == ["0001.png", "0002.png", "0003.png"]
    assert file_row(world, file["id"])["pending_path"] is None
    assert staged_removals(world) == []


@budget(load="db", seconds=30)
def test_a_removal_cannot_stay_queued_without_its_rewrite(world, file):
    with pytest.raises(psycopg.errors.CheckViolation):
        world.rows("UPDATE published_file SET pending_removed = ARRAY[1] WHERE id = %s RETURNING id", file["id"])


@budget(load="db", seconds=60)
def test_kavita_not_listing_the_file_refuses(world, file, monkeypatch):
    monkeypatch.setattr(world.kavita, "series_files", lambda _kid: [])
    with pytest.raises(errors.CommandError, match="Kavita does not list it"):
        remove(world, file["id"], 1)
    assert staged_removals(world) == []


def _cover_named(world, row, index):
    """Rename the file's page `index` to a name Kavita takes as a cover (not 000_cover), keeping its place."""
    path = path_of(world, row)
    with zipfile.ZipFile(path) as z:
        named = archive.archive_pages(z.namelist())[index]
        members = [(n, z.read(n)) for n in z.namelist()]
    stem, dot, ext = named.rpartition(".")
    archive.write(path, [((f"{stem}_cover{dot}{ext}" if n == named else n), d) for n, d in members])
    world.rows("UPDATE published_file SET size = %s WHERE id = %s RETURNING id", path.stat().st_size, row["id"])


@budget(load="db", seconds=60)
@pytest.mark.parametrize(("cover_named", "removed", "want"), [(None, 3, False), (2, 2, True)], ids=["plain", "named"])
def test_kavitas_cover_is_regenerated_when_page_0_or_a_cover_named_page_goes(world, file, cover_named, removed, want):
    if cover_named is not None:
        _cover_named(world, file, cover_named)
    remove(world, file["id"], removed)
    assert file_row(world, file["id"])["carry_cover"] is want


@budget(load="db", seconds=60)
def test_the_command_prints_its_preview_and_its_queued_line(world, file, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(workflow, "context", lambda _cfg, conn, part: world.context(conn, part))
    path = str(config_file(tmp_path, world.cfg))
    assert cli.main(["--config", path, "rewrite", "remove-pages", str(file["id"]), "1", "--dry-run"]) == 0
    assert "* 1 " in capsys.readouterr().out, "the named page's line"
    assert file_row(world, file["id"])["pending_path"] is None, "a dry run queues nothing"
    assert cli.main(["--config", path, "rewrite", "remove-pages", str(file["id"]), "1"]) == 0
    assert f"file {file['id']}: removing 1 page(s)" in capsys.readouterr().out
    assert cli.main(["--config", path, "rewrite", "remove-pages", str(file["id"]), "1"]) == 1, "busy now: not queued"


# ---------------------------------------------------------------- --decide


def textured_cbz(seed, count=4):
    """Return a CBZ of `count` distinct 100x150 RGB noise PNGs (signable whole-page key and inked frame)."""
    rng = np.random.default_rng(seed)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:
        for i in range(count):
            pixels = rng.integers(40, 200, (150, 100, 3), dtype=np.uint8)
            z.writestr(f"{i + 1:03d}.png", png_bytes(Image.fromarray(pixels)))
    return buf.getvalue()


@pytest.fixture
def textured_file(world):
    """Return a confirmed 4-page pipeline file whose pages are distinct textured images (signable + frame content)."""
    row = published(world, data=textured_cbz(seed=1, count=4))
    assert world.rows("SELECT layout FROM series_conversion WHERE series_id = %s", row["series_id"]) == [("pages",)]
    return row


def rules_key_of(world, row):
    return world.rows("SELECT rules_key FROM series WHERE id = %s", row["series_id"])[0][0]


def put_decision(world, series_key, unit, verdict, *, decider="human"):
    """Insert 1 active junk decision for `unit` = (kind, key) and return its id."""
    kind, key = unit
    with closing(db.connect(world.cfg)) as conn, db.transaction(conn):
        act = store.new_act(conn, "test seed", db.now(conn))
        ids = store.write(
            conn,
            [
                {
                    "series_key": series_key,
                    "kind": kind,
                    "key": key,
                    "verdict": verdict,
                    "decider": decider,
                    "decided_at": db.now(conn),
                    "source": "test",
                }
            ],
            act,
        )
    return ids[0]


def replace_pages(world, row, replacements):
    """Replace named page indexes in the library CBZ with new bytes and update published_file.size."""
    path = path_of(world, row)
    with zipfile.ZipFile(path) as z:
        page_names = archive.archive_pages(z.namelist())
        by_name = {page_names[i]: data for i, data in replacements.items()}
        members = [(n, by_name.get(n, z.read(n))) for n in z.namelist()]
    archive.write(path, members)
    world.rows("UPDATE published_file SET size = %s WHERE id = %s RETURNING id", path.stat().st_size, row["id"])


def png_bytes(im):
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


def unsignable_page():
    """Non-uniform RGB page whose pixels share one grayscale luma (130), so junk_key is set yet unsignable."""
    im = Image.new("RGB", (100, 142), (200, 100, 100))
    im.putpixel((0, 0), (86, 158, 100))
    return png_bytes(im)


def run_cli(world, tmp_path, monkeypatch, capsys, *argv):
    monkeypatch.setattr(workflow, "context", lambda _cfg, conn, part: world.context(conn, part))
    path = str(config_file(tmp_path, world.cfg))
    code = cli.main(["--config", path, "rewrite", "remove-pages", *map(str, argv)])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def page_sig_and_frame(raw):
    im = images.open_flat(raw)[0].convert("RGB")
    sig = images.junk_key(im)
    f = frames.frame(im)
    return sig, frames.key_text(f) if sig is not None and frames.has_content(f) else None


@budget(load="db", seconds=60)
def test_decide_on_two_pages_writes_two_human_page_junk_rows_in_one_act_and_undo_keeps_removal(world, textured_file):
    """--decide writes 2 human page junk rows in 1 act; junk undo retires both without touching the queued removal."""
    lines = remove(world, textured_file["id"], 0, 2, decide=True)
    acts = world.rows("SELECT id, command FROM junk_act ORDER BY id")
    assert len(acts) == 1, "both decisions are written under 1 junk act"
    act_id, command = acts[0]
    assert command.startswith(f"rewrite remove-pages {textured_file['id']}"), command
    assert any(line == f"junk act {act_id}: undo it with junk undo {act_id}" for line in lines), lines
    rows = world.rows(
        "SELECT series_key, kind, verdict, decider, source, images, written_by, retired_by "
        "FROM junk_decision ORDER BY id"
    )
    rk = rules_key_of(world, textured_file)
    assert rows == [
        (rk, "page", "junk", "human", "rewrite remove-pages", None, act_id, None),
        (rk, "page", "junk", "human", "rewrite remove-pages", None, act_id, None),
    ], "2 series-scoped human page junk decisions with no kept images, both written by the act"
    assert file_row(world, textured_file["id"])["pending_removed"] == [0, 2], "removal queued in the same transaction"
    with closing(db.connect(world.cfg)) as conn:
        undo_act = redecide.undo(conn, act_id, db.now(conn))
    retired = world.rows("SELECT retired_by FROM junk_decision ORDER BY id")
    assert retired == [(undo_act,), (undo_act,)], "junk undo retires both written decisions"
    assert file_row(world, textured_file["id"])["pending_removed"] == [0, 2], "junk undo leaves the queued removal"


@budget(load="db", seconds=60)
def test_decide_on_page_already_decided_by_own_human_junk_writes_no_row_or_act(world, textured_file):
    """A page already decided by the series' own non-ml junk writes no row and no act; its line names the decision."""
    rk = rules_key_of(world, textured_file)
    sig, _ = page_sig_and_frame(page_bytes(path_of(world, textured_file))[1])
    dec_id = put_decision(world, rk, ("page", sig), "junk", decider="human")
    acts_before = world.rows("SELECT id FROM junk_act")
    lines = remove(world, textured_file["id"], 1, decide=True)
    assert file_row(world, textured_file["id"])["pending_removed"] == [1], "the removal is still queued"
    assert world.rows("SELECT id FROM junk_act") == acts_before, "no new act when no decision is written"
    assert world.rows("SELECT id FROM junk_decision") == [(dec_id,)], "no duplicate decision written"
    assert any(f"decision {dec_id}" in line for line in lines), lines
    assert not any("junk act" in line for line in lines), lines


@budget(load="db", seconds=60)
def test_decide_on_exact_key_ml_junk_retires_ml_row_and_writes_human_row_in_one_act(world, textured_file):
    """An active own-series ml row on the exact key is retired and a human row written in 1 act (undo reverses both)."""
    rk = rules_key_of(world, textured_file)
    sig, _ = page_sig_and_frame(page_bytes(path_of(world, textured_file))[1])
    ml_id = put_decision(world, rk, ("page", sig), "junk", decider="ml")
    lines = remove(world, textured_file["id"], 1, decide=True)
    ((act_id,),) = world.rows("SELECT id FROM junk_act WHERE command LIKE 'rewrite remove-pages%%'")
    assert any(f"junk act {act_id}: undo it with junk undo {act_id}" == line for line in lines), lines
    rows = world.rows(
        "SELECT id, decider, retired_by, written_by FROM junk_decision WHERE series_key = %s ORDER BY id", rk
    )
    assert len(rows) == 2, "the retired ml row and the new human row"
    assert rows[0] == (ml_id, "ml", act_id, rows[0][3]), "the ml row is retired by the act"
    assert rows[1][1:] == ("human", None, act_id), "a new human row is written in the same act"
    with closing(db.connect(world.cfg)) as conn:
        redecide.undo(conn, act_id, db.now(conn))
    after = world.rows("SELECT id, decider, retired_by FROM junk_decision WHERE series_key = %s ORDER BY id", rk)
    assert after[0] == (ml_id, "ml", None), "junk undo restores the retired ml row"
    assert after[1][2] is not None, "junk undo retires the written human row"


@budget(load="db", seconds=60)
def test_decide_refused_by_series_page_keep_before_kavita_or_copy(world, textured_file, tmp_path, monkeypatch, capsys):
    """A series page keep refuses in pre-check before Kavita or staging copy: exit 1, nothing queued, no act."""
    rk = rules_key_of(world, textured_file)
    sig, _ = page_sig_and_frame(page_bytes(path_of(world, textured_file))[1])
    keep_id = put_decision(world, rk, ("page", sig), "keep", decider="human")
    acts_before = world.rows("SELECT id FROM junk_act")
    monkeypatch.setattr(world.kavita, "series_files", lambda _kid: pytest.fail("pre-check must stop before Kavita"))
    monkeypatch.setattr(rewrite, "copy_replacing", lambda *_a, **_kw: pytest.fail("pre-check must stop before copy"))
    code, _, err = run_cli(world, tmp_path, monkeypatch, capsys, textured_file["id"], 1, "--decide")
    assert code == 1, "refused by series page keep exits 1"
    assert f"decision {keep_id}" in err, err
    assert f"junk redecide {keep_id}" in err, err
    assert file_row(world, textured_file["id"])["pending_path"] is None, "nothing queued"
    assert world.rows("SELECT id FROM junk_act") == acts_before, "no act written"
    assert staged_removals(world) == [], "no staged file written"


@budget(load="db", seconds=60)
def test_decide_refused_by_keep_written_before_transaction_rolls_back_and_unlinks_staged(
    world, textured_file, monkeypatch
):
    """A keep written after pre-check is caught inside the queuing transaction and removes the staged copy."""
    rk = rules_key_of(world, textured_file)
    sig, _ = page_sig_and_frame(page_bytes(path_of(world, textured_file))[1])
    real = rewrite.copy_replacing

    def copying(*args, **kwargs):
        size = real(*args, **kwargs)
        put_decision(world, rk, ("page", sig), "keep", decider="human")
        return size

    monkeypatch.setattr(rewrite, "copy_replacing", copying)
    with pytest.raises(errors.CommandError, match="kept:"):
        remove(world, textured_file["id"], 1, decide=True)
    assert file_row(world, textured_file["id"])["pending_path"] is None, "transaction rolled back: nothing queued"
    assert staged_removals(world) == [], "staged copy removed on refusal"


@budget(load="db", seconds=60)
def test_decide_refused_by_series_frame_keep_before_kavita_or_copy(world, textured_file, tmp_path, monkeypatch, capsys):
    """A series frame keep refuses in pre-check before Kavita or staging copy: exit 1, nothing queued, no act."""
    rk = rules_key_of(world, textured_file)
    _, frame_key = page_sig_and_frame(page_bytes(path_of(world, textured_file))[1])
    assert frame_key is not None, "the noise page carries frame content"
    keep_id = put_decision(world, rk, ("frame", frame_key), "keep", decider="human")
    acts_before = world.rows("SELECT id FROM junk_act")
    monkeypatch.setattr(world.kavita, "series_files", lambda _kid: pytest.fail("pre-check must stop before Kavita"))
    monkeypatch.setattr(rewrite, "copy_replacing", lambda *_a, **_kw: pytest.fail("pre-check must stop before copy"))
    code, _, err = run_cli(world, tmp_path, monkeypatch, capsys, textured_file["id"], 1, "--decide")
    assert code == 1, "refused by series frame keep exits 1"
    assert f"decision {keep_id}" in err, err
    assert f"junk redecide {keep_id}" in err, err
    assert file_row(world, textured_file["id"])["pending_path"] is None, "nothing queued"
    assert world.rows("SELECT id FROM junk_act") == acts_before, "no act written"
    assert staged_removals(world) == [], "no staged file written"


@budget(load="db", seconds=60)
def test_decide_refused_by_other_series_agreement_keep_with_series_hint(
    world, textured_file, tmp_path, monkeypatch, capsys
):
    """A page 2 other series agree to keep refuses with exit 1 and covered_text's --series hint."""
    rk = rules_key_of(world, textured_file)
    sig, _ = page_sig_and_frame(page_bytes(path_of(world, textured_file))[1])
    k1 = put_decision(world, "Other Series A", ("page", sig), "keep", decider="human")
    k2 = put_decision(world, "Other Series B", ("page", sig), "keep", decider="human")
    acts_before = world.rows("SELECT id FROM junk_act")
    code, _, err = run_cli(world, tmp_path, monkeypatch, capsys, textured_file["id"], 1, "--decide")
    assert code == 1, "refused by agreement keep exits 1"
    assert f"junk redecide {k1} junk --series {rk}" in err, err
    assert str(k2) in err, err
    assert file_row(world, textured_file["id"])["pending_path"] is None, "nothing queued"
    assert world.rows("SELECT id FROM junk_act") == acts_before, "no act written"
    assert staged_removals(world) == [], "no staged file written"


@budget(load="db", seconds=60)
@pytest.mark.parametrize("case", [("page", 0), ("frame", 1)], ids=["global-page-keep", "global-frame-keep"])
def test_decide_refused_by_global_keep_before_kavita_or_copy(world, textured_file, monkeypatch, case):
    """A global page or frame keep refuses --decide in pre-check with CommandError, nothing queued, no staged file."""
    kind, slot = case
    key = page_sig_and_frame(page_bytes(path_of(world, textured_file))[1])[slot]
    assert key is not None, f"fixture page carries a {kind} key"
    keep_id = put_decision(world, store.GLOBAL, (kind, key), "keep", decider="human")
    acts_before = world.rows("SELECT id FROM junk_act")
    monkeypatch.setattr(world.kavita, "series_files", lambda _kid: pytest.fail("pre-check must stop before Kavita"))
    monkeypatch.setattr(rewrite, "copy_replacing", lambda *_a, **_kw: pytest.fail("pre-check must stop before copy"))
    with pytest.raises(errors.CommandError, match=f"decision {keep_id}.*junk redecide {keep_id}"):
        remove(world, textured_file["id"], 1, decide=True)
    assert file_row(world, textured_file["id"])["pending_path"] is None, "nothing queued"
    assert world.rows("SELECT id FROM junk_act") == acts_before, "no act written"
    assert staged_removals(world) == [], "no staged file written"


@budget(load="db", seconds=60)
@pytest.mark.parametrize("scope", [store.GLOBAL, "Other Series A"], ids=["global-junk", "agreement-junk"])
def test_decide_still_writes_own_human_row_when_global_or_other_series_junk_matches(world, textured_file, scope):
    """Global junk or 1-other-series agreement page junk still writes a series-scoped human page junk decision."""
    rk = rules_key_of(world, textured_file)
    sig, _ = page_sig_and_frame(page_bytes(path_of(world, textured_file))[1])
    put_decision(world, scope, ("page", sig), "junk", decider="human")
    lines = remove(world, textured_file["id"], 1, decide=True)
    ((act_id,),) = world.rows("SELECT id FROM junk_act WHERE command LIKE 'rewrite remove-pages%%'")
    assert any(line == f"junk act {act_id}: undo it with junk undo {act_id}" for line in lines), lines
    own = world.rows(
        "SELECT series_key, kind, verdict, decider, source, written_by FROM junk_decision WHERE series_key = %s", rk
    )
    assert own == [(rk, "page", "junk", "human", "rewrite remove-pages", act_id)], (
        "writes an own-series human decision instead of treating global or agreed junk as already decided"
    )
    assert file_row(world, textured_file["id"])["pending_removed"] == [1], "removal queued"


@budget(load="db", seconds=60)
def test_decide_removes_uniform_and_unsignable_pages_without_writing_decisions(
    world, textured_file, tmp_path, monkeypatch, capsys
):
    """A uniform page and a non-uniform unsignable page are both removed with no decision and exit 0."""
    white = png_bytes(Image.new("RGB", (100, 150), (255, 255, 255)))
    unsig = unsignable_page()
    unsig_im = images.open_flat(unsig)[0].convert("RGB")
    unsig_key = images.junk_key(unsig_im)
    assert unsig_key is not None, "fixture is non-uniform"
    assert store.unsignable("page", unsig_key), "fixture is unsignable"
    replace_pages(world, textured_file, {0: white, 1: unsig})
    code, out, _ = run_cli(world, tmp_path, monkeypatch, capsys, textured_file["id"], 0, 1, "--decide")
    assert code == 0, "uniform and unsignable pages are removed without refusal"
    assert file_row(world, textured_file["id"])["pending_removed"] == [0, 1], "both pages queued for removal"
    assert world.rows("SELECT id FROM junk_decision") == [], "no decision written"
    assert world.rows("SELECT id FROM junk_act") == [], "no act written"
    assert "no decision" in out, out
    assert "junk act" not in out, out


@budget(load="db", seconds=60)
def test_decide_on_two_identical_pages_writes_one_decision(world, textured_file):
    """2 named pages carrying the same image produce 1 decision row and no unique-key clash."""
    same = page_bytes(path_of(world, textured_file))[0]
    replace_pages(world, textured_file, {2: same})
    lines = remove(world, textured_file["id"], 0, 2, decide=True)
    assert file_row(world, textured_file["id"])["pending_removed"] == [0, 2], "both pages queued for removal"
    assert len(world.rows("SELECT id FROM junk_decision")) == 1, "1 decision covers both matching pages"
    assert len(world.rows("SELECT id FROM junk_act")) == 1, "1 act written"
    assert any("no second decision" in line for line in lines), lines


@budget(load="db", seconds=60)
def test_decide_on_undecodable_page_exits_1_and_queues_nothing(world, textured_file, tmp_path, monkeypatch, capsys):
    """A named page whose bytes do not decode raises CommandError (exit 1) and queues nothing."""
    replace_pages(world, textured_file, {1: b"not an image"})
    code, _, err = run_cli(world, tmp_path, monkeypatch, capsys, textured_file["id"], 1, "--decide")
    assert code == 1, "undecodable page exits 1"
    assert "cannot be decoded" in err, err
    assert file_row(world, textured_file["id"])["pending_path"] is None, "nothing queued"
    assert world.rows("SELECT id FROM junk_act") == [], "no act written"
    assert staged_removals(world) == [], "no staged copy"


@budget(load="db", seconds=60)
def test_remove_pages_without_decide_writes_no_junk_act_or_decision(world, textured_file):
    """Without --decide, removing a page writes no junk_act or junk_decision row."""
    remove(world, textured_file["id"], 1)
    assert file_row(world, textured_file["id"])["pending_removed"] == [1], "removal queued"
    assert world.rows("SELECT id FROM junk_act") == [], "no junk_act written without --decide"
    assert world.rows("SELECT id FROM junk_decision") == [], "no junk_decision written without --decide"


@budget(load="db", seconds=60)
def test_dry_run_decide_prints_new_and_keep_refused_verdicts_exits_0_and_writes_nothing(
    world, textured_file, tmp_path, monkeypatch, capsys
):
    """--dry-run --decide prints per-page verdicts (new and keep-refused), exits 0, and writes nothing."""
    rk = rules_key_of(world, textured_file)
    sig2, _ = page_sig_and_frame(page_bytes(path_of(world, textured_file))[2])
    keep_id = put_decision(world, rk, ("page", sig2), "keep", decider="human")
    acts_before = world.rows("SELECT id FROM junk_act")
    code, out, _ = run_cli(world, tmp_path, monkeypatch, capsys, textured_file["id"], 0, 2, "--dry-run", "--decide")
    assert code == 0, "--dry-run --decide always exits 0 even with a keep refusal"
    verdict_lines = [line for line in out.splitlines() if line.startswith("page ")]
    assert len(verdict_lines) == 2, out
    assert "would record" in verdict_lines[0], verdict_lines
    assert f"decision {keep_id}" in verdict_lines[1], verdict_lines
    assert "kept:" in verdict_lines[1], verdict_lines
    assert file_row(world, textured_file["id"])["pending_path"] is None, "dry run queues nothing"
    assert world.rows("SELECT id FROM junk_act") == acts_before, "dry run writes no act"
    assert world.rows("SELECT id FROM junk_decision") == [(keep_id,)], "dry run writes no decision"


def _cbz_with_page0(base_cbz, first_page):
    """Return a copy of `base_cbz` with its first page replaced by `first_page`."""
    with zipfile.ZipFile(io.BytesIO(base_cbz)) as z:
        names = archive.archive_pages(z.namelist())
        members = [(n, first_page if i == 0 else z.read(n)) for i, n in enumerate(names)]
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:
        for n, d in members:
            z.writestr(n, d)
    return buf.getvalue()


@budget(load="db", seconds=60)
def test_decision_from_library_page_drops_matching_edge_page_of_later_download(world, textured_file):
    """End to end: a decision written from a library page drops the matching edge page of a later download at junk."""
    remove(world, textured_file["id"], 0, decide=True)
    with zipfile.ZipFile(io.BytesIO(textured_cbz(seed=1, count=4))) as z:
        orig_p0 = z.read(archive.archive_pages(z.namelist())[0])
    world.download(manga(world), "Chapter 4", data=_cbz_with_page0(textured_cbz(seed=2, count=4), orig_p0))
    world.run(intake)
    world.run(process)
    ((edit_text,),) = world.rows(
        "SELECT e.edit FROM chapter_edit e JOIN chapter c ON c.id = e.chapter_id WHERE c.number = '4'"
    )
    assert json.loads(edit_text)["drop_pages"] == [0], "the later download's matching edge page is dropped at junk"


@budget(load="fs")
def test_page_keys_match_junk_scan_edge_unit(tmp_path):
    """page_keys reads the exact sig and frame that page_units.scan writes on the edge unit for the same bytes."""
    rng = np.random.default_rng(7)
    framed = png_bytes(Image.fromarray(rng.integers(40, 200, (142, 100, 3), dtype=np.uint8)))
    white = png_bytes(Image.new("RGB", (100, 142), (255, 255, 255)))
    other = png_bytes(Image.fromarray(rng.integers(40, 200, (142, 100, 3), dtype=np.uint8)))
    raw_pages = [framed, white, other, other]
    names = ["000.png", "001.png", "002.png", "003.png"]
    paths = [tmp_path / n for n in names]
    paths[0].write_bytes(raw_pages[0])
    paths[1].write_bytes(raw_pages[1])
    paths[2].write_bytes(raw_pages[2])
    paths[3].write_bytes(raw_pages[3])
    uniform = [images.junk_key(images.open_flat(d)[0].convert("RGB")) is None for d in raw_pages]
    sc = page_units.scan(paths, names, [(100, 142)] * 4, uniform, [1.42])
    assert sc["split"] is False
    edges = {u["page"]: u for u in sc["edges"]}
    got0 = page_removal.page_keys(0, names[0], raw_pages[0])
    got1 = page_removal.page_keys(1, names[1], raw_pages[1])
    assert (got0.sig, got0.frame) == (edges[0]["sig"], edges[0]["frame"]), (
        "framed page: page_keys must match junk scan's edge unit exactly"
    )
    assert (got1.sig, got1.frame) == (edges[1]["sig"], edges[1]["frame"]), (
        "uniform page: page_keys must match junk scan's edge unit exactly"
    )
    assert edges[0]["sig"] is not None, "framed page exercises sig"
    assert edges[0]["frame"] is not None, "framed page exercises frame"
    assert (edges[1]["sig"], edges[1]["frame"]) == (None, None), "uniform page exercises None sig and frame"
