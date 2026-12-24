"""`file remove` (SPEC "Publishing", removing a published file)."""

from contextlib import closing

import pytest

from manga_pipeline import cli, config, db, file_remove, preflight, retention, workflow
from manga_pipeline.db import sql

from tests.builders import add_chapter, add_series, adopted, config_file, one
from tests.timing import budget

IDENTITY = '["", null, "", "5", ""]'


class World:
    """An adopted site with 1 series and its published files, each with a library file."""

    def __init__(self, tmp_path):
        """Adopt a site and add the series and its library folder."""
        self.cfg = adopted(tmp_path)
        with closing(db.connect(self.cfg)) as conn:
            self.series = add_series(conn, "Solo", origin="kavita")
        self.folder = config.abs_path(self.cfg["paths"]["library"]) / "Src (EN)" / "Solo"
        self.folder.mkdir(parents=True)

    def file(self, name="Ch.5.cbz", state="confirmed", origin="library", *, on_disk=True):
        """Add a published file (and its library file); return its id."""
        path = self.folder / name
        if on_disk:
            path.write_bytes(b"cbz " + name.encode())
        with closing(db.connect(self.cfg)) as conn, db.transaction(conn):
            return one(
                conn,
                """INSERT INTO published_file (library_path, series_id, identity, state, origin)
                VALUES (%s, %s, %s, %s, %s) RETURNING id""",
                (config.to_stored(self.cfg, path), self.series, IDENTITY, state, origin),
            )

    def conversion(self, file_id, status="needs_human", **columns):
        """Add the file's conversion chapter (its download a link under staging/adopted), at validate."""
        chapter_id = self.add_chapter(
            IDENTITY,
            "validate",
            published_file_id=file_id,
            download_path=f"staging/{config.LINK_FOLDER}/{file_id}/Ch.5.cbz",
            **columns,
        )
        self.set_chapter(chapter_id, status=status)
        return chapter_id

    def add_chapter(self, identity, stage, **columns):
        """Add a chapter of the series."""
        with closing(db.connect(self.cfg)) as conn:
            return add_chapter(conn, self.series, identity, stage, **columns)

    def set_chapter(self, chapter_id, **columns):
        """Set chapter columns."""
        with closing(db.connect(self.cfg)) as conn, db.transaction(conn):
            for name, value in columns.items():
                query = sql.SQL("UPDATE chapter SET {} = %s WHERE id = %s").format(sql.Identifier(name))
                conn.execute(query, (value, chapter_id))

    def run(self, *file_ids):
        """Remove the files; return ([removed lines], [listed lines])."""
        with closing(db.connect(self.cfg)) as conn:
            lines = list(file_remove.run(self.cfg, conn, file_ids))
        return [line for ok, line in lines if ok], [line for ok, line in lines if not ok]

    def row(self, file_id):
        """Return the file's row, None when deleted."""
        return self.one_row("SELECT * FROM published_file WHERE id = %s", file_id)

    def chapter(self, chapter_id):
        """Return the chapter's row."""
        return self.one_row("SELECT * FROM chapter WHERE id = %s", chapter_id)

    def one_row(self, query, *params):
        """Return the query's first row, None when it has none."""
        with closing(db.connect(self.cfg)) as conn:
            return conn.execute(query, params).fetchone()

    def kept(self, name="Ch.5.cbz"):
        """Return where retention keeps a library file of this name."""
        return config.abs_path(self.cfg["paths"]["retention"]) / "library-files" / "Src (EN)" / "Solo" / name


@pytest.fixture
def world(tmp_path):
    return World(tmp_path)


@budget(load="db")
def test_a_removed_file_is_kept_in_retention_and_forgotten(world):
    file_id = world.file()
    done = world.conversion(file_id, status="done")
    removed, listed = world.run(file_id)
    assert (len(removed), listed) == (1, []), "a confirmed file no open chapter holds is removed"
    assert not (world.folder / "Ch.5.cbz").exists(), "its library file is gone from the library"
    assert world.kept().read_bytes() == b"cbz Ch.5.cbz", "it is kept the retention way"
    assert world.row(file_id) is None, "its row is deleted"
    assert world.chapter(done)["published_file_id"] is None, "a done chapter no longer names it"
    scan_due = world.one_row("SELECT scan_due FROM series WHERE id = %s", world.series)
    assert scan_due is not None, "set up: the series exists"
    assert scan_due["scan_due"] == 1, "its series is due a Kavita scan, which export requests"


@budget(load="db")
def test_its_own_held_conversion_is_ended_with_nothing_handled(world):
    file_id = world.file()
    staged = config.abs_path(world.cfg["paths"]["staging"]) / "held.cbz"
    staged.write_bytes(b"staged")
    conversion = world.conversion(
        file_id,
        last_error="mislabelled: 30 of 31 non-blank pages repeat pages",
        staged_path=config.to_stored(world.cfg, staged),
    )
    removed, listed = world.run(file_id)
    assert (len(removed), listed) == (1, []), "its own conversion held for a person does not keep it"
    assert not staged.exists(), "its staged file (held past convert) goes too"
    row = world.chapter(conversion)
    assert (row["status"], row["last_error"]) == ("done", workflow.DROPPED_BY_PERSON), "the conversion is dropped"
    handled = world.one_row("SELECT count(*) AS n FROM handled_chapter")
    assert handled is not None, "set up: a count"
    assert handled["n"] == 0, "nothing handled: a later download of those pages is no copy of a removed file"


@budget(load="db")
@pytest.mark.parametrize(
    ("hold", "why"),
    [
        ("unconfirmed", "not confirmed yet"),
        ("at confirm", "open chapter"),
        ("better copy", "busy"),
        ("taken", "open chapter"),
        ("ready conversion", "busy"),
        ("rebuild", "busy"),
        ("conversion that took it", "busy"),
        ("conversion re-downloading", "busy"),
        ("join part", "busy"),
    ],
)
def test_a_held_file_is_listed_and_the_others_still_go(world, hold, why):
    other = world.file("Ch.6.cbz")
    file_id = world.file(state="unconfirmed" if hold == "unconfirmed" else "confirmed")
    library_path = world.row(file_id)["library_path"]
    if hold == "at confirm":
        chapter_id = world.add_chapter(IDENTITY, "confirm", library_path=library_path)
    elif hold == "better copy":
        chapter_id = world.add_chapter(IDENTITY, "convert", published_file_id=file_id)
        world.set_chapter(chapter_id, took_file=True, status="needs_human")
    elif hold == "taken":
        chapter_id = world.add_chapter(IDENTITY, "junk", take_file=file_id)
    elif hold == "ready conversion":
        world.conversion(file_id, status="ready")
    elif hold == "rebuild":  # a pipeline file's rebuild: its download a link of it, not an adopted file's conversion
        with closing(db.connect(world.cfg)) as conn, db.transaction(conn):
            conn.execute("UPDATE published_file SET origin = 'pipeline' WHERE id = %s", (file_id,))
        world.conversion(file_id)
    elif hold == "conversion that took it":
        world.conversion(file_id, took_file=True)
    elif hold == "conversion re-downloading":
        world.conversion(file_id, redownload='{"remove": []}')
    elif hold == "join part":
        world.add_chapter('["", null, "", "4", ""]', "comicinfo", join_parts=[file_id])
    removed, listed = world.run(file_id, other)
    assert len(removed) == 1, "the other file is still removed"
    assert len(listed) == 1, f"{hold}: the file is listed"
    assert listed[0].startswith(f"file {file_id}: "), "listed by its id"
    assert why in listed[0], f"{hold}: listed with why"
    assert world.row(file_id) is not None, f"{hold}: its row stays"
    assert (world.folder / "Ch.5.cbz").exists(), f"{hold}: its library file stays"


@budget(load="db")
def test_a_file_named_twice_or_unknown_is_listed(world):
    file_id = world.file()
    removed, listed = world.run(file_id, file_id, 99999)
    assert len(removed) == 1, "removed once"
    assert listed == [f"file {file_id}: named twice", "file 99999: no such published file"], "the rest listed"


@budget(load="db")
def test_refused_when_no_retention_copy_would_be_kept(world):
    file_id = world.file()
    world.cfg = {**world.cfg, "export": {**world.cfg["export"], "retention_days": 0}}
    with pytest.raises(workflow.Refused, match="retention_days is 0"):
        world.run(file_id)
    assert world.row(file_id) is not None, "nothing removed"


@budget(load="db")
def test_a_file_already_gone_is_forgotten_while_the_share_is_mounted(world):
    file_id = world.file(on_disk=False)
    removed, listed = world.run(file_id)
    assert (len(removed), listed) == (1, []), "a person deleted it by hand: its row goes"
    assert "already gone" in removed[0], "said so"
    assert world.row(file_id) is None, "its row is deleted"


@budget(load="db")
def test_a_missing_file_on_an_unmounted_share_is_listed(world):
    file_id = world.file(on_disk=False)
    preflight.owner_file(world.cfg).unlink()
    removed, listed = world.run(file_id)
    assert (removed, len(listed)) == ([], 1), "an unmounted share is no proof the file is gone"
    assert world.row(file_id) is not None, "its row stays"


@budget(load="db")
def test_a_path_this_machine_cannot_use_is_listed(world, monkeypatch):
    file_id = world.file()
    monkeypatch.setattr(workflow, "unusable_here", lambda _stored: True)
    removed, listed = world.run(file_id)
    assert (removed, len(listed)) == ([], 1), "a path Windows cannot open is no proof the file is gone"
    assert "cannot be used on this machine" in listed[0], "said why"


@budget(load="db")
def test_a_failure_after_the_unlink_rolls_back_and_a_rerun_finishes(world, monkeypatch):
    file_id = world.file()
    real = retention.put_library

    def kept_unlinked_then_fail(cfg, local):
        real(cfg, local)
        local.unlink()
        msg = "the connection went away"
        raise RuntimeError(msg)

    monkeypatch.setattr(retention, "put_library", kept_unlinked_then_fail)
    with pytest.raises(RuntimeError):
        world.run(file_id)
    assert world.row(file_id) is not None, "the row writes rolled back"
    assert world.kept().exists(), "the file is kept in retention already"
    monkeypatch.undo()
    removed, listed = world.run(file_id)
    assert (len(removed), listed) == (1, []), "a rerun finds the file gone and forgets its row"
    assert world.row(file_id) is None, "the row is deleted"


@budget(load="db", seconds=3)
def test_the_command_prints_the_series_holds_and_exits_1_when_a_file_is_listed(world, tmp_path, capsys):
    file_id = world.file()
    held = world.add_chapter('["", null, "", "6", ""]', "validate")
    world.set_chapter(held, status="needs_human", last_error="mislabelled: 31 of 31 non-blank pages repeat pages")
    path = str(config_file(tmp_path, world.cfg))
    assert cli.main(["--config", path, "file", "remove", str(file_id), "--yes"]) == 0, "removed: exit 0"
    out = capsys.readouterr().out
    assert f"chapter {held} " in out, "the series' needs_human chapter is printed for retry"
    assert cli.main(["--config", path, "file", "remove", str(file_id), "--yes"]) == 1, "listed: exit 1"


@budget(load="db")
def test_drop_own_conversion_deletes_the_chapters_scan(world):
    """Removing a file whose own held conversion has a scan row deletes that scan row."""
    file_id = world.file()
    conversion = world.conversion(file_id, last_error="drops every page")
    with closing(db.connect(world.cfg)) as conn, db.transaction(conn):
        conn.execute(
            "INSERT INTO scan (chapter_id, series_id, series_key, layout, content_digest,"
            " segment_version, scanned_at, questions, document)"
            " VALUES (%s, %s, 'series-key', 'strip', 'd1', 1, %s, '[]', '{}')",
            (conversion, world.series, db.now(conn)),
        )
    removed, listed = world.run(file_id)
    assert (len(removed), listed) == (1, []), "the file and its held conversion are removed"
    assert world.one_row("SELECT 1 FROM scan WHERE chapter_id = %s", conversion) is None, (
        "drop_own_conversion leaves no scan row"
    )
