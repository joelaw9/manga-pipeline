"""Page removal (SPEC "Retroactive updates", page removal): named pages taken out of a published file."""

import zipfile
from contextlib import closing

import psycopg
import pytest

from manga_pipeline import archive, cli, comicinfo, config, db, export, page_removal, rewrite, workflow
from manga_pipeline.errors import Unreachable

from tests.builders import config_file
from tests.test_better_copies import library
from tests.test_rebuilds import file_row, published
from tests.test_restore import restore
from tests.test_rewrites import crash_after, progress, read, scan
from tests.timing import budget
from tests.world import World


@pytest.fixture
def world(tmp_path):
    return World(tmp_path)


def remove(world, file_id, *pages):
    with closing(db.connect(world.cfg)) as conn:
        return page_removal.run(world.context(conn, "export"), file_id, list(pages))


def preview(world, file_id, *pages):
    with closing(db.connect(world.cfg)) as conn:
        return page_removal.preview(world.cfg, conn, file_id, list(pages))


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
    line = remove(world, file["id"], 2, 0)
    assert line.startswith(f"file {file['id']}: removing 2 page(s): "), line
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
    with pytest.raises(page_removal.NotQueuedError):
        remove(world, file["id"], *pages)
    assert file_row(world, file["id"])["pending_path"] is None, "nothing queued"
    assert staged_removals(world) == [], "nothing left in staging"


@budget(load="db", seconds=60)
def test_an_unknown_file_is_refused(world, file):
    with pytest.raises(page_removal.NotQueuedError, match="no such published file"):
        remove(world, file["id"] + 1000, 0)


@budget(load="db", seconds=60)
def test_a_cover_page_is_the_cover_rewrites(world):
    library(world, cover=("Vol.1 Ch.2.cbz",))
    ((fid,),) = world.rows("SELECT id FROM published_file WHERE library_path LIKE '%%Vol.1 Ch.2.cbz'")
    with pytest.raises(page_removal.NotQueuedError, match="volume covers"):
        remove(world, fid, 0)


@budget(load="db", seconds=60)
def test_kavitas_page_count_must_be_the_library_files(world, file, monkeypatch):
    real = world.kavita.series_files

    def files(kid):
        return [f | {"pages": f["pages"] + 1} for f in real(kid)]

    monkeypatch.setattr(world.kavita, "series_files", files)
    with pytest.raises(page_removal.NotQueuedError, match="let Kavita read it first"):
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
    with pytest.raises(page_removal.NotQueuedError, match="changed since it was read"):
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
    with pytest.raises(page_removal.NotQueuedError, match="Kavita does not list it"):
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
