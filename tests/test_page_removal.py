"""Page removal (SPEC "Retroactive updates", page removal): named pages taken out of a published file."""

import errno
import io
import json
import shutil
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
    fleet,
    images,
    intake,
    page_removal,
    process,
    rewrite,
    workflow,
)
from manga_pipeline.errors import Unreachable
from manga_pipeline.junk import candidates, frames, ml_embeddings, ml_scorer, ocr, page_units, redecide, store
from scripts import train_junk_ml

from tests.builders import config_file
from tests.test_better_copies import library, through
from tests.test_rebuilds import file_row, manga, published
from tests.test_restore import restore
from tests.test_rewrites import crash_after, progress, read, scan
from tests.timing import budget
from tests.world import World


@pytest.fixture
def world(tmp_path, monkeypatch):
    monkeypatch.setattr(ocr, "texts", lambda ims, _dev, _workers: [""] * len(ims))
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
    rewrite.copy_replacing(path, path.with_suffix(".x"), xml.replace(b'Image="1"', b'Image="x"'))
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


@pytest.mark.skip(reason="ported in Phase 7 (redecide on legacy junk_decision)")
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
    assert [(r[0], r[1], r[2], r[3], r[4], r[6], r[7]) for r in rows] == [
        (rk, "page", "junk", "human", "rewrite remove-pages", act_id, None),
        (rk, "page", "junk", "human", "rewrite remove-pages", act_id, None),
    ], "2 series-scoped human page junk decisions, both written by the act"
    img_names = [r[5] for r in rows]
    assert all(isinstance(n, str) and n for n in img_names), f"expected decided image folders, got {img_names}"
    assert len(set(img_names)) == 2, "distinct decided folders per decision"
    decided_root = config.abs_path(world.cfg["paths"]["candidates"]) / candidates.DECIDED
    for page_idx, folder_name in zip((0, 2), img_names, strict=True):
        folder_path = decided_root / folder_name
        assert (folder_path / "unit.png").is_file(), f"missing unit.png for page {page_idx}"
        assert (folder_path / "context.png").is_file(), f"missing context.png for page {page_idx}"
        info = candidates.read_info(folder_path)
        assert info == {
            "series": rk,
            "kind": "page",
            "reason": page_removal.SOURCE,
            "text": "",
            "chapters": 1,
            "position": {"page": page_idx},
            "removed": [],
            "cited": [],
        }, f"info.json must match serving contract for page {page_idx}"
        kept = candidates.kept_images(world.cfg, folder_name)
        assert kept == f"{folder_path / 'unit.png'}\t{folder_path / 'context.png'}"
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


@pytest.mark.skip(reason="ported in Phase 7 (redecide on legacy junk_decision)")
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


def _cbz_replacing_page(base_cbz, index, page_data):
    """Return a copy of `base_cbz` with page `index` replaced by `page_data`."""
    with zipfile.ZipFile(io.BytesIO(base_cbz)) as z:
        names = archive.archive_pages(z.namelist())
        members = [(n, page_data if i == index else z.read(n)) for i, n in enumerate(names)]
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:
        for n, d in members:
            z.writestr(n, d)
    return buf.getvalue()


def _cbz_with_page0(base_cbz, first_page):
    """Return a copy of `base_cbz` with its first page replaced by `first_page`."""
    return _cbz_replacing_page(base_cbz, 0, first_page)


@pytest.mark.skip(reason="ported in Phase 7")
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


def _sized_textured_cbz(seed, count, width, height):
    """Return a CBZ of `count` distinct `width`x`height` RGB noise PNGs."""
    rng = np.random.default_rng(seed)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:
        for i in range(count):
            pixels = rng.integers(40, 200, (height, width, 3), dtype=np.uint8)
            z.writestr(f"{i + 1:03d}.png", png_bytes(Image.fromarray(pixels)))
    return buf.getvalue()


@pytest.mark.skip(reason="ported in Phase 7")
@budget(load="db", seconds=60)
def test_decide_settled_removal_lets_wider_later_download_replace_as_better(world):
    """After --decide removes a credit page and settles, a wider later download dropping that page is Better."""
    orig_data = textured_cbz(seed=1, count=8)
    row = published(world, name="Chapter 3", data=orig_data)
    assert row["junk"] == 0.0, "initially published with 0 junk"
    assert row["median_page_width"] == 100, "initial published file width is 100 px"
    remove(world, row["id"], 0, decide=True)
    settled(world)
    after_remove = file_row(world, row["id"])
    with zipfile.ZipFile(io.BytesIO(orig_data)) as z:
        orig_p0 = z.read(archive.archive_pages(z.namelist())[0])
    wider_data = _cbz_with_page0(_sized_textured_cbz(seed=2, count=8, width=120, height=180), orig_p0)
    world.download(manga(world), "Chapter 3", scanlator="BetterGrp", data=wider_data)
    through(world)
    replaced = file_row(world, row["id"])
    assert replaced["median_page_width"] == 120, (
        "wider later download dropping the same decided page must be judged Better and replace the file"
    )
    assert after_remove["junk"] == 1.0, "settled --decide removal adds the 1 decided page to published_file.junk"
    assert replaced["junk"] == 1.0, "replacement records the 1 dropped junk page"


@budget(load="db", seconds=60)
def test_decide_counts_only_decided_pages_in_junk_and_restore_puts_old_junk_back(world, textured_file):
    """--decide with 1 decided + 1 uniform no-key page adds 1 to junk (not 2), and restore puts old junk back."""
    before_junk = textured_file["junk"]
    white = png_bytes(Image.new("RGB", (100, 150), (255, 255, 255)))
    replace_pages(world, textured_file, {1: white})
    remove(world, textured_file["id"], 0, 1, decide=True)
    queued = file_row(world, textured_file["id"])
    assert queued["pending_junk"] == 1.0, "only the 1 decided page enters pending_junk, not the uniform no-key page"
    settled(world)
    after = file_row(world, textured_file["id"])
    assert after["junk"] == before_junk + 1.0, "settle adds only the 1 decided page to published_file.junk"
    assert after["pending_junk"] is None, "settle clears pending_junk"
    assert restore(world, textured_file["id"]) == (1, []), "removal is restorable"
    settled(world)
    restored = file_row(world, textured_file["id"])
    assert restored["junk"] == before_junk, "rewrite restore puts the pre-removal junk back"


@budget(load="db", seconds=60)
def test_decide_counts_same_key_and_already_decided_pages_in_pending_junk(world, textured_file):
    """--decide counts new, same_key, and already-decided own-series pages in pending_junk and settled junk."""
    before_junk = textured_file["junk"]
    rk = rules_key_of(world, textured_file)
    pages_raw = page_bytes(path_of(world, textured_file))
    sig1, _ = page_sig_and_frame(pages_raw[1])
    put_decision(world, rk, ("page", sig1), "junk", decider="human")
    replace_pages(world, textured_file, {2: pages_raw[0]})
    remove(world, textured_file["id"], 0, 1, 2, decide=True)
    assert file_row(world, textured_file["id"])["pending_junk"] == 3.0, (
        "new (page 0), decided (page 1), and same_key (page 2) all enter pending_junk"
    )
    settled(world)
    assert file_row(world, textured_file["id"])["junk"] == before_junk + 3.0, (
        "settle adds all 3 decided pages to published_file.junk"
    )


@budget(load="db", seconds=60)
def test_removal_without_decide_leaves_junk_unchanged_and_pending_junk_none(world, textured_file):
    """Without --decide, pending_junk is None and settling leaves published_file.junk unchanged."""
    before_junk = textured_file["junk"]
    remove(world, textured_file["id"], 1)
    assert file_row(world, textured_file["id"])["pending_junk"] is None, "no --decide queues pending_junk NULL"
    settled(world)
    after = file_row(world, textured_file["id"])
    assert after["junk"] == before_junk, "settling a removal without --decide leaves published_file.junk unchanged"
    assert after["pending_junk"] is None, "pending_junk remains NULL after settle"


@budget(load="db", seconds=60)
def test_pending_junk_constraint_and_rewrite_drop_clears_it(world, textured_file):
    """published_file_pending_whole rejects pending_junk with pending_path NULL, and rewrite drop clears it."""
    with pytest.raises(psycopg.errors.CheckViolation, match="published_file_pending_whole"):
        world.rows("UPDATE published_file SET pending_junk = 1.0 WHERE id = %s RETURNING id", textured_file["id"])
    remove(world, textured_file["id"], 0, decide=True)
    assert file_row(world, textured_file["id"])["pending_junk"] == 1.0, "queued --decide removal stores pending_junk"
    with pytest.raises(psycopg.errors.CheckViolation, match="pending_junk"):
        world.rows("UPDATE published_file SET pending_junk = -1.0 WHERE id = %s RETURNING id", textured_file["id"])
    limit = world.cfg["workflow"]["attempt_limit"]
    world.rows(
        "UPDATE published_file SET pending_attempts = %s WHERE id = %s RETURNING id",
        limit,
        textured_file["id"],
    )
    with closing(db.connect(world.cfg)) as conn:
        rewrite.drop(conn, textured_file["id"], limit)
    after = file_row(world, textured_file["id"])
    assert (after["pending_path"], after["pending_removed"], after["pending_junk"]) == (None, None, None), (
        "rewrite drop clears pending_junk alongside the other pending columns"
    )


@budget(load="db", seconds=60)
def test_cli_remove_pages_decide_requires_fleet_version_and_plain_does_not(
    world, textured_file, tmp_path, monkeypatch, capsys
):
    """--decide exits 4 on missing or mismatched fleet version; plain rewrite remove-pages does not require it."""
    world.rows("DELETE FROM meta WHERE key = %s RETURNING key", fleet.META_KEY)
    code, _, err = run_cli(world, tmp_path, monkeypatch, capsys, textured_file["id"], 1, "--decide")
    assert code == 4, "missing fleet version stops --decide at preflight with exit 4"
    assert "fleet version" in err, err
    code, _, err = run_cli(world, tmp_path, monkeypatch, capsys, textured_file["id"], 1, "--dry-run", "--decide")
    assert code == 4, "missing fleet version stops --dry-run --decide at preflight with exit 4"
    assert "fleet version" in err, err
    assert file_row(world, textured_file["id"])["pending_path"] is None, "nothing queued on missing fleet version"
    assert world.rows("SELECT id FROM junk_act") == [], "no act written on missing fleet version"
    with closing(db.connect(world.cfg)) as conn, db.transaction(conn):
        fleet.store(conn, world.cfg, built={"program": "stale"})
    code, _, err = run_cli(world, tmp_path, monkeypatch, capsys, textured_file["id"], 1, "--decide")
    assert code == 4, "mismatched fleet version stops --decide at preflight with exit 4"
    assert "fleet version" in err, err
    code, _, err = run_cli(world, tmp_path, monkeypatch, capsys, textured_file["id"], 1, "--dry-run", "--decide")
    assert code == 4, "mismatched fleet version stops --dry-run --decide at preflight with exit 4"
    assert "fleet version" in err, err
    assert file_row(world, textured_file["id"])["pending_path"] is None, "nothing queued on stale fleet version"
    code, out, _ = run_cli(world, tmp_path, monkeypatch, capsys, textured_file["id"], 1)
    assert code == 0, "plain rewrite remove-pages without --decide does not require fleet version"
    assert f"file {textured_file['id']}: removing 1 page(s)" in out, out
    assert file_row(world, textured_file["id"])["pending_removed"] == [1], "plain removal still queues"


@budget(load="db", seconds=60)
def test_decide_on_middle_page_writes_decision_leaves_junk_unchanged_and_same_width_copy_is_duplicate(world):
    """Middle-page --decide writes the decision, notes it, keeps junk at 0, and a same-width copy is Duplicate."""
    orig_data = textured_cbz(seed=1, count=8)
    row = published(world, name="Chapter 3", data=orig_data)
    preview_lines = preview(world, row["id"], 3, decide=True)
    assert any("not counted in this file's junk" in line for line in preview_lines), preview_lines
    lines = remove(world, row["id"], 3, decide=True)
    assert any("not counted in this file's junk" in line for line in lines), lines
    assert len(world.rows("SELECT id FROM junk_decision")) == 1, "middle page still writes its page junk decision"
    assert file_row(world, row["id"])["pending_junk"] is None, "middle page is not counted in pending_junk"
    settled(world)
    after_remove = file_row(world, row["id"])
    assert after_remove["junk"] == 0.0, "settling a middle-page removal leaves published_file.junk unchanged"
    assert len(page_bytes(path_of(world, after_remove))) == 7, "middle page 3 removed from library file"
    with zipfile.ZipFile(io.BytesIO(orig_data)) as z:
        orig_p3 = z.read(archive.archive_pages(z.namelist())[3])
    same_width = _cbz_replacing_page(_sized_textured_cbz(seed=2, count=8, width=100, height=150), 3, orig_p3)
    world.download(manga(world), "Chapter 3", scanlator="OtherGrp", data=same_width)
    through(world)
    after_copy = file_row(world, row["id"])
    assert after_copy["source_name"] == row["source_name"], "same-width later copy must not replace the file"
    assert len(page_bytes(path_of(world, after_copy))) == 7, "removed middle page must not be brought back"
    ((stage, status, error),) = world.rows(
        "SELECT stage, status, last_error FROM chapter WHERE identity LIKE '%%othergrp%%'"
    )
    assert (stage, status) == ("junk", "done"), "same-width later copy is dropped at junk"
    assert "a duplicate" in error, error


@budget(load="db", seconds=60)
def test_decide_on_file_with_null_junk_preserves_null_on_settle(world):
    """Settling a --decide edge-page removal on a file with junk IS NULL keeps published_file.junk NULL."""
    library(world)
    ((row,),) = world.rows("SELECT to_jsonb(p) FROM published_file p WHERE library_path LIKE '%%Vol.1 Ch.2.cbz'")
    assert row["origin"] == "bulk"
    with zipfile.ZipFile(io.BytesIO(textured_cbz(seed=9, count=1))) as z:
        textured_p0 = z.read(archive.archive_pages(z.namelist())[0])
    replace_pages(world, row, {0: textured_p0})
    world.rows("UPDATE published_file SET junk = NULL WHERE id = %s RETURNING id", row["id"])
    remove(world, row["id"], 0, decide=True)
    assert file_row(world, row["id"])["pending_junk"] == 1.0, "decided edge page sets pending_junk"
    settled(world)
    after = file_row(world, row["id"])
    assert after["junk"] is None, "NULL + pending_junk preserves NULL on settle (never coalesces to 0)"
    assert after["pending_junk"] is None, "settle clears pending_junk"


def _publish_10_page_with_tail_junk(world, orig_data):
    """Publish a 10-page download whose page 9 is pre-decided junk, yielding pages_in=10, junk=1.0, 9 library pages."""
    library(world)
    ((rk,),) = world.rows("SELECT rules_key FROM series")
    with zipfile.ZipFile(io.BytesIO(orig_data)) as z:
        orig_p9 = z.read(archive.archive_pages(z.namelist())[9])
    sig9, _ = page_sig_and_frame(orig_p9)
    put_decision(world, rk, ("page", sig9), "junk", decider="human")
    world.download(manga(world), "Chapter 3", data=orig_data)
    through(world)
    scan(world)
    world.run(export)
    ((row,),) = world.rows("SELECT to_jsonb(p) FROM published_file p WHERE origin = 'pipeline' AND state = 'confirmed'")
    assert (row["pages_in"], row["junk"]) == (10, 1.0), "published with 10 input pages and 1 dropped tail page"
    assert len(page_bytes(path_of(world, row))) == 9, "library file holds 9 pages (0..8)"
    return row, orig_p9


@pytest.mark.skip(reason="ported in Phase 7")
@budget(load="db", seconds=60)
def test_decide_on_shifted_file_skips_unshifted_tail_slot_and_same_width_copy_stays_duplicate(world):
    """On a 10-page file with junk=1.0 (9 pages), page 6 is not guaranteed download-edge so junk stays 1.0."""
    orig_data = textured_cbz(seed=1, count=10)
    row, orig_p9 = _publish_10_page_with_tail_junk(world, orig_data)
    with zipfile.ZipFile(io.BytesIO(orig_data)) as z:
        orig_p6 = z.read(archive.archive_pages(z.namelist())[6])
    lines = remove(world, row["id"], 6, decide=True)
    assert any("not counted in this file's junk" in line for line in lines), lines
    assert len(world.rows("SELECT id FROM junk_decision")) == 2, "page 6's decision is still written"
    assert file_row(world, row["id"])["pending_junk"] is None, "shifted page 6 is not a guaranteed download edge"
    settled(world)
    after = file_row(world, row["id"])
    assert after["junk"] == 1.0, "published_file.junk stays 1.0 after settling shifted non-edge removal"
    later = _cbz_replacing_page(
        _cbz_replacing_page(_sized_textured_cbz(seed=2, count=10, width=100, height=150), 9, orig_p9),
        6,
        orig_p6,
    )
    world.download(manga(world), "Chapter 3", scanlator="SameWidth", data=later)
    through(world)
    after_copy = file_row(world, row["id"])
    assert after_copy["source_name"] == row["source_name"], "same-width later copy must not replace the file"
    assert len(page_bytes(path_of(world, after_copy))) == 8, "removed page 6 must not be brought back"
    ((stage, status, error),) = world.rows(
        "SELECT stage, status, last_error FROM chapter WHERE identity LIKE '%%samewidth%%'"
    )
    assert (stage, status) == ("junk", "done"), "same-width later copy is dropped at junk"
    assert "a duplicate" in error, error


@pytest.mark.skip(reason="ported in Phase 7")
@budget(load="db", seconds=60)
def test_decide_on_shifted_file_counts_guaranteed_tail_edge_page(world):
    """On a 10-page file with junk=1.0 (9 pages), page 8 is within 3 - 1 = 2 tail slots so junk grows to 2.0."""
    orig_data = textured_cbz(seed=1, count=10)
    row, _ = _publish_10_page_with_tail_junk(world, orig_data)
    lines = remove(world, row["id"], 8, decide=True)
    assert not any("not counted in this file's junk" in line for line in lines), lines
    assert file_row(world, row["id"])["pending_junk"] == 1.0, "guaranteed tail page 8 enters pending_junk"
    settled(world)
    assert file_row(world, row["id"])["junk"] == 2.0, "settle grows published_file.junk from 1.0 to 2.0"


@budget(load="db", seconds=60)
def test_decide_on_reshaped_file_writes_decision_and_leaves_pending_junk_none(world, textured_file):
    """On a reshaped file (reshaped != 0), --decide writes the decision, notes it, and keeps pending_junk None."""
    world.rows("UPDATE published_file SET reshaped = 1 WHERE id = %s RETURNING id", textured_file["id"])
    lines = remove(world, textured_file["id"], 0, decide=True)
    assert any("not counted in this file's junk" in line for line in lines), lines
    assert len(world.rows("SELECT id FROM junk_decision")) == 1, "reshaped file still writes the page decision"
    assert file_row(world, textured_file["id"])["pending_junk"] is None, "reshaped file has no guaranteed edge pages"
    settled(world)
    assert file_row(world, textured_file["id"])["junk"] == 0.0, "junk stays unchanged on settle"


@budget(load="pure")
def test_edge_pages_excludes_cover_respects_shift_and_returns_empty_for_reshaped():
    """`edge_pages` excludes 000_cover, narrows by prior drops, and returns empty for reshaped or replaced bulk."""
    pages = ["000_cover.avif", "001.avif", "002.avif", "003.avif", "004.avif", "005.avif", "006.avif"]
    assert page_removal.edge_pages(pages, db.row(pages_in=6, reshaped=0, junk=0.0, previous=None)) == {1, 2, 4, 5, 6}, (
        "excludes 000_cover (0) and middle content page (3); includes 2nd content page (2) and last 3 (4, 5, 6)"
    )
    assert page_removal.edge_pages(pages, db.row(pages_in=7, reshaped=0, junk=1.0, previous=None)) == {1, 5, 6}, (
        "shift=1 narrows head to 1 (index 1) and tail to 2 (indexes 5, 6)"
    )
    assert page_removal.edge_pages(pages, db.row(pages_in=None, reshaped=None, junk=1.0, previous=None)) == {1, 5, 6}, (
        "without pages_in and no prior replace, falls back to ceil(junk) for shift"
    )
    assert (
        page_removal.edge_pages(
            pages, db.row(pages_in=None, reshaped=None, junk=0.0, previous="retention/library-files/old.cbz")
        )
        == set()
    ), "without pages_in, an earlier replace makes prior drops unknown so no page is guaranteed an edge"
    assert page_removal.edge_pages(pages, db.row(pages_in=6, reshaped=1, junk=0.0, previous=None)) == set(), (
        "positive reshaped returns empty set"
    )
    assert page_removal.edge_pages(pages, db.row(pages_in=6, reshaped=-1, junk=0.0, previous=None)) == set(), (
        "negative reshaped returns empty set"
    )


@budget(load="db", seconds=60)
@pytest.mark.parametrize("case", ["global-page-keep", "agreement-page-keep", "global-frame-keep"], ids=lambda x: x)
def test_decide_refuses_when_retiring_ml_exposes_global_or_agreement_keep(world, textured_file, case):
    """An own-series `ml` row must not shadow a global or agreement keep when `--decide` judges a page."""
    rk = rules_key_of(world, textured_file)
    sig, frame_key = page_sig_and_frame(page_bytes(path_of(world, textured_file))[1])
    assert sig is not None, "fixture page carries sig"
    assert frame_key is not None, "fixture page carries frame"
    put_decision(world, rk, ("page", sig), "junk", decider="ml")
    if case == "global-page-keep":
        keep_id = put_decision(world, store.GLOBAL, ("page", sig), "keep", decider="human")
        want = f"decision {keep_id}"
    elif case == "agreement-page-keep":
        k1 = put_decision(world, "Other Series A", ("page", sig), "keep", decider="human")
        put_decision(world, "Other Series B", ("page", sig), "keep", decider="human")
        want = f"junk redecide {k1} junk --series {rk}"
    else:
        keep_id = put_decision(world, store.GLOBAL, ("frame", frame_key), "keep", decider="human")
        want = f"decision {keep_id}"
    acts_before = world.rows("SELECT id FROM junk_act")
    with pytest.raises(errors.CommandError, match=want):
        remove(world, textured_file["id"], 1, decide=True)
    assert file_row(world, textured_file["id"])["pending_path"] is None, "nothing queued when ml shadows a keep"
    assert world.rows("SELECT id FROM junk_act") == acts_before, "no act written when ml shadows a keep"
    assert staged_removals(world) == [], "no staged file written when ml shadows a keep"


def decided_folders(world) -> list[str]:
    decided_root = config.abs_path(world.cfg["paths"]["candidates"]) / candidates.DECIDED
    return sorted(p.name for p in decided_root.iterdir()) if decided_root.is_dir() else []


@budget(load="fs")
def test_write_decided_images_cleans_up_partial_folder_on_error(world, monkeypatch):
    """If writing fails mid-folder after unit.png, `_write_folder` removes the partial folder before re-raising."""
    real_save = images.save_png
    calls = 0

    def fail_on_context(im, path):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError(errno.EIO, "share dropped mid-folder")
        real_save(im, path)

    monkeypatch.setattr(images, "save_png", fail_on_context)
    im = Image.new("RGB", (60, 80), (120, 130, 140))
    info: candidates.CandidateInfo = {
        "series": "S",
        "kind": "page",
        "reason": page_removal.SOURCE,
        "text": "",
        "chapters": 1,
        "position": {"page": 0},
        "removed": [],
        "cited": [],
    }
    with pytest.raises(OSError, match="share dropped mid-folder"):
        candidates.write_decided_images(world.cfg, "partial-test", im, im, info)
    assert decided_folders(world) == [], "partial folder must be cleaned up on mid-folder write failure"


@budget(load="db", seconds=60)
def test_decide_on_adjacent_pages_writes_both_folders_readable_by_trainer_and_embeddings(
    world, textured_file, monkeypatch
):
    """Naming adjacent pages (0 1) writes both decided folders and feeds train_junk_ml.prep_row and sync_missing."""
    remove(world, textured_file["id"], 0, 1, decide=True)
    rows = world.rows("SELECT id, images FROM junk_decision ORDER BY id")
    assert len(rows) == 2
    decided_root = config.abs_path(world.cfg["paths"]["candidates"]) / candidates.DECIDED
    assert decided_folders(world) == sorted(r[1] for r in rows)
    for row_id, folder_name in rows:
        prepped = train_junk_ml.prep_row(db.row(id=row_id, images=folder_name), decided_root)
        assert prepped is not None, f"train_junk_ml.prep_row must read decided folder {folder_name}"
        assert prepped.unit.has_info is True
        assert prepped.unit.where == ""
        assert prepped.unit.text == ""
        assert prepped.unit.pix.width <= candidates.UNIT_WIDTH
    world.cfg["junk"]["ml_model"] = "clip_test"
    clip_sha = "a" * 64
    monkeypatch.setattr(
        ml_scorer, "read_meta", lambda _cfg: ml_scorer.Meta("2026-12-11T00:00:00+00:00", clip_sha, None)
    )
    monkeypatch.setattr(
        ml_scorer,
        "embed_rgbs",
        lambda _cfg, rgbs, **_kw: [np.zeros(512, dtype=np.float16).tobytes() for _ in rgbs],
    )
    with closing(db.connect(world.cfg)) as conn:
        inserted = ml_embeddings.sync_missing(world.cfg, conn)
    assert inserted == 2, "both rewrite --decide page images must be embedded by sync_missing"


@budget(load="db", seconds=60)
def test_decide_dry_run_writes_no_decided_images(world, textured_file):
    """`--dry-run --decide` writes preview PNGs to scratch only and writes nothing under `decided/`."""
    with closing(db.connect(world.cfg)) as conn:
        page_removal.preview(world.cfg, conn, textured_file["id"], [0, 1], decide=True)
    assert decided_folders(world) == [], "dry-run must not write decided folders"


@budget(load="db", seconds=60)
def test_decide_rolls_back_decided_folders_on_share_error_mid_stage(world, textured_file, monkeypatch):
    """Share drop while writing the 2nd decided folder removes the 1st and raises Unreachable with no DB writes."""
    real_write = candidates.write_decided_images
    calls = 0

    def fail_second(cfg, name, unit_im, context_im, info):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError(errno.EIO, "share dropped")
        return real_write(cfg, name, unit_im, context_im, info)

    monkeypatch.setattr(candidates, "write_decided_images", fail_second)
    with pytest.raises(Unreachable):
        remove(world, textured_file["id"], 0, 2, decide=True)
    assert decided_folders(world) == [], "1st decided folder must be removed when 2nd fails"
    assert staged_removals(world) == [], "staged CBZ must not remain"
    assert world.rows("SELECT id FROM junk_decision") == [], "no decision written"


@budget(load="db", seconds=60)
def test_decide_rolls_back_decided_folders_on_transaction_failure(world, textured_file, monkeypatch):
    """An in-transaction failure (concurrent keep) rolls back the DB, staged CBZ, and pre-staged decided folders."""
    rk = rules_key_of(world, textured_file)
    sig, _ = page_sig_and_frame(page_bytes(path_of(world, textured_file))[0])
    real_copy = rewrite.copy_replacing

    def copy_then_keep(source, dest, xml, **kwargs):
        size = real_copy(source, dest, xml, **kwargs)
        assert decided_folders(world), "decided folder must exist before transaction failure tests cleanup"
        put_decision(world, rk, ("page", sig), "keep", decider="human")
        return size

    monkeypatch.setattr(rewrite, "copy_replacing", copy_then_keep)
    with pytest.raises(errors.CommandError, match="kept:"):
        remove(world, textured_file["id"], 0, decide=True)
    assert decided_folders(world) == [], "pre-staged decided folder must be cleaned up on rollback"
    assert staged_removals(world) == [], "staged CBZ must be unlinked on rollback"
    assert file_row(world, textured_file["id"])["pending_path"] is None, "nothing queued"


@budget(load="db", seconds=60)
def test_decide_cleans_up_unused_decided_folder_when_concurrent_junk_covers_key(world, textured_file, monkeypatch):
    """If another writer decides page 2 before the transaction, page 2's unused pre-staged folder is deleted."""
    rk = rules_key_of(world, textured_file)
    sig2, _ = page_sig_and_frame(page_bytes(path_of(world, textured_file))[2])
    real_copy = rewrite.copy_replacing

    def copy_then_decide_p2(source, dest, xml, **kwargs):
        size = real_copy(source, dest, xml, **kwargs)
        assert len(decided_folders(world)) == 2, "both pages pre-staged before concurrent decision"
        put_decision(world, rk, ("page", sig2), "junk", decider="human")
        return size

    monkeypatch.setattr(rewrite, "copy_replacing", copy_then_decide_p2)
    remove(world, textured_file["id"], 0, 2, decide=True)
    written = world.rows("SELECT images FROM junk_decision WHERE source = %s", page_removal.SOURCE)
    assert len(written) == 1, "only page 0 written by remove-pages"
    assert written[0][0] is not None, "page 0 decision must carry its decided folder"
    assert decided_folders(world) == [written[0][0]], "page 2 unused pre-staged folder must be cleaned up"


@pytest.mark.skip(reason="ported in Phase 7 (redecide on legacy junk_decision)")
@budget(load="db", seconds=60)
def test_decide_refuses_and_cleans_up_when_concurrent_undo_turns_decided_key_new(world, textured_file, monkeypatch):
    """Concurrent junk undo turning an already-decided page into 'new' fails cleanly and rolls back."""
    rk = rules_key_of(world, textured_file)
    sig0, _ = page_sig_and_frame(page_bytes(path_of(world, textured_file))[0])
    assert sig0 is not None
    with closing(db.connect(world.cfg)) as conn, db.transaction(conn):
        at = db.now(conn)
        prior_act = store.new_act(conn, "prior decide", at)
        store.write(
            conn,
            [
                {
                    "series_key": rk,
                    "kind": "page",
                    "key": sig0,
                    "verdict": "junk",
                    "decider": "human",
                    "decided_at": at,
                    "source": "test",
                    "images": None,
                }
            ],
            prior_act,
        )
    real_copy = rewrite.copy_replacing

    def copy_then_undo(source, dest, xml, **kwargs):
        size = real_copy(source, dest, xml, **kwargs)
        with closing(db.connect(world.cfg)) as conn:
            redecide.undo(conn, prior_act, db.now(conn))
        return size

    monkeypatch.setattr(rewrite, "copy_replacing", copy_then_undo)
    with pytest.raises(errors.CommandError, match="junk decisions changed since read"):
        remove(world, textured_file["id"], 0, 2, decide=True)
    assert decided_folders(world) == [], "pre-staged folder for page 2 must be cleaned up on concurrency refusal"
    assert staged_removals(world) == [], "staged CBZ must be unlinked on concurrency refusal"
    assert file_row(world, textured_file["id"])["pending_path"] is None, "nothing queued"


@budget(load="db", seconds=60)
def test_decide_refuses_with_command_error_on_corrupt_neighbour_page(world, textured_file):
    """A corrupt neighbour page needed for context.png fails with CommandError before touching staging or decided/."""
    cbz_path = path_of(world, textured_file)
    with zipfile.ZipFile(cbz_path) as zin:
        entries = [(info.filename, zin.read(info.filename)) for info in zin.infolist()]
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as zout:
        for name, data in entries:
            zout.writestr(name, b"not-a-valid-image" if name == entries[1][0] else data)
    cbz_path.write_bytes(buf.getvalue())
    world.rows(
        "UPDATE published_file SET size = %s WHERE id = %s RETURNING id", cbz_path.stat().st_size, textured_file["id"]
    )
    with pytest.raises(errors.CommandError, match="neighbour cannot be decoded"):
        remove(world, textured_file["id"], 0, decide=True)
    assert decided_folders(world) == [], "no decided folder written on corrupt neighbour"
    assert staged_removals(world) == [], "no staged CBZ written on corrupt neighbour"
    assert file_row(world, textured_file["id"])["pending_path"] is None, "nothing queued"


@budget(load="db", seconds=10)
def test_decide_writes_ocr_text_into_info_json_and_maps_ocr_error(world, textured_file, monkeypatch):
    """`rewrite remove-pages --decide` stores RapidOCR text in info.json and maps OcrError to CommandError."""

    def fail_ocr(*_a, **_kw):
        raise ocr.OcrError(0, RuntimeError("engine boom"))

    monkeypatch.setattr(ocr, "texts", fail_ocr)
    with pytest.raises(errors.CommandError, match="OCR of page 0 failed"):
        remove(world, textured_file["id"], 0, decide=True)
    assert decided_folders(world) == [], "OCR failure leaves no decided folders"

    monkeypatch.setattr(ocr, "texts", lambda ims, _dev, _workers: ["Join our Discord" for _ in ims])
    remove(world, textured_file["id"], 0, decide=True)
    ((folder_name,),) = world.rows("SELECT images FROM junk_decision")
    decided_root = config.abs_path(world.cfg["paths"]["candidates"]) / candidates.DECIDED
    info = candidates.read_info(decided_root / folder_name)
    assert info["text"] == "Join our Discord"


@budget(load="fs")
def test_cleanup_decision_images_suppresses_share_oserror(world, monkeypatch):
    """`cleanup_decision_images` suppresses `OSError` from `shutil.rmtree` so cleanup never masks errors or fails."""
    seen: list[str] = []

    def fail_rmtree(path, **_kw):
        seen.append(path.name)
        raise OSError(errno.EIO, "share dropped during cleanup")

    monkeypatch.setattr(shutil, "rmtree", fail_rmtree)
    page_removal.cleanup_decision_images(world.cfg, ["folder-a", "folder-b"])
    assert seen == ["folder-a", "folder-b"], "attempted cleanup of every folder without propagating OSError"
