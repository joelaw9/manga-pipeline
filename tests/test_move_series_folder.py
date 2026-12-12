"""scripts/move_series_folder.py (plan phase-10-25-flat-folders, step 1): a series folder moved with its rows."""

import io
from contextlib import closing
from pathlib import PurePosixPath

import pytest

from manga_pipeline import db, export, intake, preflight, rename
from scripts import move_series_folder

from tests.builders import config_file, running
from tests.test_new_series_publish import ready
from tests.timing import budget
from tests.world import SOURCE_FOLDER, World, cbz

AT_SOURCE = f"library/{SOURCE_FOLDER}/Brand New Thing"
AT_ROOT = "library/Brand New Thing"


@pytest.fixture
def world(tmp_path):
    return World(tmp_path / "world")


def nest(world, sid):
    """Put the series' folder and its rows in the old layout, <root>/<SOURCE_FOLDER>/<folder name>, as before 10.25."""
    (folder,) = world.rows("SELECT folder FROM series WHERE id = %s", sid)[0]
    leaf = PurePosixPath(folder).name
    (world.library / SOURCE_FOLDER).mkdir(exist_ok=True)
    if (world.library / leaf).exists():
        (world.library / leaf).rename(world.library / SOURCE_FOLDER / leaf)
    with closing(db.connect(world.cfg)) as conn, db.transaction(conn):
        rename.folder_rows(conn, sid, folder, f"library/{SOURCE_FOLDER}/{leaf}")


def published(world, *, nested=True):
    """Return the id of a new series published (its 3 files) and confirmed, then nested into its source folder."""
    sid, _ = ready(world)
    world.run(export)
    world.kavita.run_scans()
    world.run(export)
    if nested:
        nest(world, sid)
    return sid


def fileless(world):
    """Return the id of an admitted new series with nothing published, its folder stored in the old layout."""
    sid, _ = ready(world)
    world.rows("UPDATE series SET folder = %s WHERE id = %s RETURNING id", AT_SOURCE, sid)
    return sid


def established(world, *, nested=True):
    """Return the id of a library (kavita) series, nested into the source folder."""
    world.kavita_series("Solo Leveling")
    world.run(intake)
    ((sid,),) = world.rows("SELECT id FROM series WHERE origin = 'kavita'")
    if nested:
        nest(world, sid)
    return sid


def move(world, tmp_path, *args):
    """Run the script as from the command line; return its exit code."""
    return move_series_folder.main([*args, "--config", str(config_file(tmp_path, world.cfg))])


def rows(world, sid):
    """Return the series' folder and the library paths of its published files and chapters, as stored."""
    (folder,) = world.rows("SELECT folder FROM series WHERE id = %s", sid)[0]
    files = sorted(r[0] for r in world.rows("SELECT library_path FROM published_file WHERE series_id = %s", sid))
    chapters = sorted(r[0] for r in world.rows("SELECT library_path FROM chapter WHERE series_id = %s", sid))
    return folder, files, chapters


def under(folder):
    return (folder, [f"{folder}/Ch.{n}.cbz" for n in (1, 2, 3)], [f"{folder}/Ch.{n}.cbz" for n in (1, 2, 3)])


def on_disk(world, folder):
    path = world.library.joinpath(*folder.split("/")[1:])
    return sorted(p.name for p in path.iterdir()) if path.exists() else None


@budget(load="db", seconds=30)
def test_a_move_renames_the_folder_into_the_library_root_and_rewrites_its_3_columns(world, tmp_path, capsys):
    sid = published(world)
    assert move(world, tmp_path, str(sid)) == 0
    assert rows(world, sid) == under(AT_ROOT), "series.folder, published_file and chapter library paths rewritten"
    assert on_disk(world, AT_ROOT) == ["Ch.1.cbz", "Ch.2.cbz", "Ch.3.cbz"], "without --to-parent: the library root"
    assert on_disk(world, AT_SOURCE) is None, "1 rename: nothing left behind"
    assert f"series {sid}: {AT_SOURCE} -> {AT_ROOT}: moved" in capsys.readouterr().out


@budget(load="db", seconds=30)
def test_an_established_series_moves_flat_and_back_with_to_parent_while_its_old_folder_is_there(
    world, tmp_path, capsys
):
    sid = established(world)
    nested = f"library/{SOURCE_FOLDER}/Solo Leveling"
    assert move(world, tmp_path, str(sid)) == 0, "a library series is no longer refused"
    assert world.rows("SELECT folder FROM series WHERE id = %s", sid) == [("library/Solo Leveling",)]
    assert on_disk(world, "library/Solo Leveling") == [".optimizer.json", "Ch.1.cbz"], "moved flat"
    assert on_disk(world, f"library/{SOURCE_FOLDER}") == [], "its emptied source folder is left in place"
    assert move(world, tmp_path, str(sid), "--to-parent", SOURCE_FOLDER) == 0, "the rollback"
    assert world.rows("SELECT folder FROM series WHERE id = %s", sid) == [(nested,)]
    assert on_disk(world, nested) == [".optimizer.json", "Ch.1.cbz"], "back in its source folder"
    assert f"series {sid}: library/Solo Leveling -> {nested}: moved" in capsys.readouterr().out


@budget(load="db", seconds=40)
def test_all_moves_every_in_scope_series_leaves_an_out_of_scope_one_and_a_rerun_finds_them_there(
    world, tmp_path, capsys
):
    library = established(world, nested=False)  # its folder is stored by the baseline pass of its first intake
    new = published(world, nested=False)
    nest(world, library)
    nest(world, new)
    ((outside,),) = world.rows(
        "INSERT INTO series (name, origin, kavita_library_id, folder) VALUES ('Elsewhere', 'kavita', 6, %s)"
        " RETURNING id",
        f"library/{SOURCE_FOLDER}/Elsewhere",
    )
    assert move(world, tmp_path, "--all") == 0
    out = capsys.readouterr().out
    assert rows(world, new) == under(AT_ROOT), "the new series moved"
    assert world.rows("SELECT folder FROM series WHERE id = %s", library) == [("library/Solo Leveling",)], (
        "the library series moved"
    )
    assert world.rows("SELECT folder FROM series WHERE id = %s", outside) == [(f"library/{SOURCE_FOLDER}/Elsewhere",)]
    assert f"series {outside}:" not in out, "an out-of-scope series is never tried"
    assert out.index(f"series {min(new, library)}:") < out.index(f"series {max(new, library)}:"), "in id order"
    assert move(world, tmp_path, "--all") == 0
    out = capsys.readouterr().out
    assert f"series {new}: {AT_ROOT} -> {AT_ROOT}: already there" in out, "run twice: already there"
    assert f"series {library}: library/Solo Leveling -> library/Solo Leveling: already there" in out


@budget(load="db", seconds=10)
@pytest.mark.parametrize(
    ("args", "why"),
    [
        (["--all", "1"], "give either SERIES_ID... or --all"),
        ([], "give either SERIES_ID... or --all"),
        (["--all", "--to-parent", SOURCE_FOLDER], "--all moves into the library root only"),
    ],
    ids=["both", "neither", "all-to-parent"],
)
def test_all_with_series_ids_or_neither_or_to_parent_is_refused_by_argparse(world, tmp_path, capsys, args, why):
    with pytest.raises(SystemExit) as stopped:
        move(world, tmp_path, *args)
    assert stopped.value.code == 2, "argparse refuses: exit 2"
    assert why in capsys.readouterr().err


@budget(load="db", seconds=30)
def test_a_dry_run_prints_the_move_and_writes_nothing(world, tmp_path, capsys):
    sid = published(world)
    assert move(world, tmp_path, str(sid), "--dry-run") == 0
    assert rows(world, sid) == under(AT_SOURCE), "no row written"
    assert on_disk(world, AT_SOURCE) == ["Ch.1.cbz", "Ch.2.cbz", "Ch.3.cbz"], "no folder moved"
    assert f"series {sid}: {AT_SOURCE} -> {AT_ROOT}: moved" in capsys.readouterr().out


@budget(load="db", seconds=30)
@pytest.mark.parametrize(
    ("change", "why"),
    [
        ("UPDATE published_file SET pending_error = 'failed' RETURNING id", "a published file is busy"),
        ("UPDATE chapter SET stage = 'publish', status = 'ready' WHERE id = (SELECT min(id) FROM chapter) RETURNING id",
         "on its way through publish or confirm"),
    ],
    ids=["busy-file", "chapter-at-publish"],
)  # fmt: skip
def test_a_series_in_flight_is_refused_and_left_as_it_is(world, tmp_path, capsys, change, why):
    sid = published(world)
    world.rows(change)
    assert move(world, tmp_path, str(sid)) == 2, "a refused series: exit 2"
    assert why in capsys.readouterr().out, "the refusal names why"
    assert rows(world, sid) == under(AT_SOURCE), "nothing written"
    assert on_disk(world, AT_SOURCE) == ["Ch.1.cbz", "Ch.2.cbz", "Ch.3.cbz"], "nothing moved"


@budget(load="db", seconds=30)
def test_a_rename_whose_rows_were_not_committed_is_resumed_with_rows_only(world, tmp_path, capsys):
    sid = published(world)
    world.library.joinpath(SOURCE_FOLDER, "Brand New Thing").rename(world.library / "Brand New Thing")  # then killed
    assert move(world, tmp_path, str(sid)) == 0
    assert rows(world, sid) == under(AT_ROOT), "the rows follow the folder already renamed"
    assert "rows only (resumed)" in capsys.readouterr().out


@budget(load="db", seconds=30)
def test_a_failed_transaction_renames_the_folder_back_and_stops(world, tmp_path, monkeypatch):
    sid = published(world)

    def fails(_conn, _series_id, _old, _new):
        msg = "the database went away"
        raise RuntimeError(msg)

    monkeypatch.setattr(rename, "folder_rows", fails)
    with pytest.raises(RuntimeError, match="went away"):
        move(world, tmp_path, str(sid))
    assert on_disk(world, AT_SOURCE) == ["Ch.1.cbz", "Ch.2.cbz", "Ch.3.cbz"], "renamed back"
    assert on_disk(world, AT_ROOT) is None, "renamed back"
    assert rows(world, sid) == under(AT_SOURCE), "nothing committed"


@budget(load="db", seconds=20)
@pytest.mark.parametrize("stray", [None, "Stray.cbz"], ids=["empty", "with-a-file"])
def test_a_fileless_series_whose_target_exists_is_refused(world, tmp_path, capsys, stray):
    sid = fileless(world)  # nothing published: no folder on disk
    target = world.library / "Brand New Thing"
    target.mkdir()
    if stray:
        (target / stray).write_bytes(cbz(seed="stray"))
    assert move(world, tmp_path, str(sid)) == 2
    assert "the target exists" in capsys.readouterr().out, "a folder it did not make is never taken for its own"
    assert world.rows("SELECT folder FROM series WHERE id = %s", sid) == [(AT_SOURCE,)], "nothing written"


@budget(load="db", seconds=20)
def test_a_fileless_series_moves_its_rows_only_and_its_empty_folder_is_removed(world, tmp_path, capsys):
    sid = fileless(world)
    world.library.joinpath(SOURCE_FOLDER, "Brand New Thing").mkdir(parents=True)  # made, nothing published yet
    assert move(world, tmp_path, str(sid)) == 0
    assert world.rows("SELECT folder FROM series WHERE id = %s", sid) == [(AT_ROOT,)]
    assert on_disk(world, AT_SOURCE) is None, "the empty old folder removed"
    assert on_disk(world, AT_ROOT) is None, "no folder made: export makes it at the first publish"
    assert "rows only (no files)" in capsys.readouterr().out


@budget(load="db", seconds=20)
def test_moves_and_refusals_print_whole_as_utf_8_on_a_cp1252_stdout(world, tmp_path, monkeypatch):
    """Names outside the code page print (Windows, redirected: cp1252), each line at once: a kill loses none."""
    sid = fileless(world)
    world.rows("UPDATE series SET folder = %s WHERE id = %s RETURNING id", f"library/{SOURCE_FOLDER}/≪Thing≫", sid)
    ((nameless,),) = world.rows("INSERT INTO series (name, origin) VALUES ('≪Nameless≫', 'kavita') RETURNING id")
    out = io.BytesIO()
    monkeypatch.setattr("sys.stdout", io.TextIOWrapper(out, encoding="cp1252"))
    assert move(world, tmp_path, str(nameless), str(sid)) == 2
    text = out.getvalue().decode("utf-8")
    assert f"series {nameless}: refused: ≪Nameless≫ has no folder" in text, "a refusal line prints whole"
    assert f"series {sid}: library/{SOURCE_FOLDER}/≪Thing≫ -> library/≪Thing≫: rows only (no files)" in text, (
        "a move line prints whole, after its move"
    )


@budget(load="db", seconds=10)
def test_the_run_error_prints_whole_as_utf_8_on_a_cp1252_stderr(world, tmp_path, monkeypatch):
    sid = fileless(world)
    err = io.BytesIO()
    monkeypatch.setattr("sys.stderr", io.TextIOWrapper(err, encoding="cp1252"))
    assert move(world, tmp_path, str(sid), "--to-parent", "≪Nope≫") == 2
    assert "error: --to-parent '≪Nope≫' is not a folder" in err.getvalue().decode("utf-8"), "stderr is UTF-8 too"


@budget(load="db", seconds=30)
def test_the_script_is_refused_while_a_part_runs(world, tmp_path):
    sid = published(world)
    with running(world.cfg, "export"):
        assert move(world, tmp_path, str(sid)) == 3, "lock.IDLE exclusive: refused at once"
    assert rows(world, sid) == under(AT_SOURCE), "nothing written"


@budget(load="db", seconds=30)
def test_a_folder_missing_some_of_its_published_files_is_not_moved(world, tmp_path, capsys):
    sid = published(world)
    world.library.joinpath(SOURCE_FOLDER, "Brand New Thing", "Ch.2.cbz").unlink()
    assert move(world, tmp_path, str(sid)) == 2
    assert "the folder does not hold its published files" in capsys.readouterr().out
    assert rows(world, sid) == under(AT_SOURCE), "nothing written"
    assert on_disk(world, AT_SOURCE) == ["Ch.1.cbz", "Ch.3.cbz"], "nothing moved"


@budget(load="db", seconds=30)
def test_every_series_is_refused_while_the_library_root_is_not_there(world, tmp_path, capsys):
    sid = published(world)
    unmounted = tmp_path / "unmounted"
    world.library.rename(unmounted)
    assert move(world, tmp_path, str(sid)) == 2, "refused before any series"
    assert "is not there" in capsys.readouterr().err
    unmounted.rename(world.library)
    assert rows(world, sid) == under(AT_SOURCE), "nothing written"


@budget(load="db", seconds=20)
def test_every_series_is_refused_while_the_share_is_not_mounted_though_the_library_root_is_there(
    world, tmp_path, capsys
):
    sid = fileless(world)  # no published file: its rows alone would move
    preflight.owner_file(world.cfg).unlink()  # paths.library as the mount point: there, the share not mounted
    assert move(world, tmp_path, str(sid)) == 2, "refused before any series"
    assert "the share is not mounted" in capsys.readouterr().err
    assert world.rows("SELECT folder FROM series WHERE id = %s", sid) == [(AT_SOURCE,)], "nothing written"


@budget(load="db", seconds=30)
@pytest.mark.parametrize("parent", ["Nope", f"{SOURCE_FOLDER}/Brand New Thing"], ids=["absent", "not-directly-under"])
def test_a_to_parent_that_is_no_folder_directly_under_the_root_is_refused(world, tmp_path, capsys, parent):
    sid = published(world)
    assert move(world, tmp_path, str(sid), "--to-parent", parent) == 2
    assert "is not a folder directly under the library root" in capsys.readouterr().err
    assert rows(world, sid) == under(AT_SOURCE), "nothing written"


@budget(load="db", seconds=30)
def test_a_series_whose_files_folder_and_target_are_both_missing_is_refused(world, tmp_path, capsys):
    sid = published(world)
    world.library.joinpath(SOURCE_FOLDER, "Brand New Thing").rename(tmp_path / "elsewhere")
    assert move(world, tmp_path, str(sid)) == 2
    assert "is missing, yet the series has published files" in capsys.readouterr().out
    assert rows(world, sid) == under(AT_SOURCE), "rows never point at a folder its files are not in"


@budget(load="db", seconds=30)
def test_already_there_is_refused_when_its_files_lie_elsewhere(world, tmp_path, capsys):
    sid = published(world)
    world.library.joinpath(SOURCE_FOLDER, "Brand New Thing").rename(world.library / "Brand New Thing")
    assert move(world, tmp_path, str(sid), "--to-parent", SOURCE_FOLDER) == 2, (
        "target = its stored folder, which no longer holds its files"
    )
    assert "the folder does not hold its published files" in capsys.readouterr().out


@budget(load="db", seconds=30)
def test_a_series_with_no_row_is_refused_and_the_others_still_move(world, tmp_path, capsys):
    sid = published(world)
    assert move(world, tmp_path, "9999", str(sid)) == 2
    assert "series 9999: refused: no such series" in capsys.readouterr().out
    assert rows(world, sid) == under(AT_ROOT), "the series after a refused one is still moved"


@budget(load="db", seconds=20)
def test_a_fileless_series_rows_only_move_rewrites_its_chapters_library_paths(world, tmp_path):
    sid = fileless(world)
    world.rows(  # named at comicinfo, as export does before publish
        "UPDATE chapter SET library_path = %s || '/Ch.' || id || '.cbz' WHERE series_id = %s RETURNING id",
        AT_SOURCE,
        sid,
    )
    assert move(world, tmp_path, str(sid)) == 0
    paths = [r[0] for r in world.rows("SELECT library_path FROM chapter WHERE series_id = %s", sid)]
    assert paths, "set up: chapters with library paths"
    assert all(p.startswith(f"{AT_ROOT}/Ch.") for p in paths), "chapter.library_path under the new folder"
