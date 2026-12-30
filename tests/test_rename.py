"""`series names` and `series rename` (SPEC "Retroactive updates", Series names).

Kavita first, then the files, the folder, the rows.
"""

import copy
import dataclasses
import errno
import sys
import zipfile
from contextlib import closing
from pathlib import Path

import pytest

from manga_pipeline import archive, cli, comicinfo, config, db, export, intake, process, rename, status, workflow
from manga_pipeline.clients import http
from manga_pipeline.clients import kavita as kavita_client
from manga_pipeline.metadata import check, series_name, step

from tests.builders import anilist_media, config_file
from tests.fakes.http import CannedService, Each
from tests.timing import budget
from tests.world import BULK, World
from tests.world import comicinfo as comicinfo_xml

AL = "105398"


@pytest.fixture
def world(tmp_path):
    return World(tmp_path / "world")


def checked(world, english, romaji=None, **where):
    """Add a bulk series Kavita holds as name (in folder), with AniList's record; run intake; return its id.

    where: name (default "Ore Dake"), folder (default the name), al_id (its AniList id, default AL),
    bulk (its chapters).

    Its files carry name as ComicInfo Series.
    """
    name, folder, al_id = where.get("name", "Ore Dake"), where.get("folder"), where.get("al_id", AL)
    world.kavita_series(name, folder, bulk=where.get("bulk", BULK))
    for n, f in enumerate(sorted((world.library / (folder or name)).glob("*.cbz")), 1):
        archive.replace_member(f, archive.COMICINFO, comicinfo_xml(Series=name, Number=n).encode())
    world.sources.anilist.records[("media", al_id)] = anilist_media(
        id=int(al_id), title={"romaji": romaji, "english": english, "native": None}
    )
    world.run(intake)
    (sid,) = world.rows("SELECT id FROM series WHERE name = %s", name)[0]
    with closing(db.connect(world.cfg)) as conn, db.transaction(conn):
        conn.execute("INSERT INTO series_source_id VALUES (%s, 'anilist', 'human', %s)", (sid, al_id))
        check.make_urgent(conn, sid)
        conn.execute("DELETE FROM meta WHERE key = %s", (step.BASELINE_PASS_AT,))  # the daily baseline pass: now
    world.run(intake)
    return sid


def renamed(world, *ids):
    """Rename the series (all due ones without ids) as the command does; return (done, left).

    Kavita runs each scan the wait requests, so it follows each moved folder before the localized names are given
    (the wait gives up after about 1 s: a series Kavita does not follow keeps its old name as its localized name).
    """
    outcome = rename.Outcome()
    with closing(db.connect(world.cfg)) as conn:
        ctx = world.context(conn, "export")
        rename.apply(ctx, rename.check(ctx, rename.read_db(world.cfg, conn, list(ids) or None)), outcome)
        behind = rename.wait_for_kavita(ctx, outcome.moved, 0.02, sleep=lambda _s: world.kavita.run_scans())
        rename.finish_names(ctx, outcome, behind)
    return outcome.renamed, outcome.left


def files(world, folder):
    """Return {file name: (Series, LocalizedSeries)} of the CBZs in the library folder ({} when it is not there)."""
    path = world.library / folder
    out = {}
    for f in sorted(path.glob("*.cbz")):
        fields = comicinfo.read_all(archive.read_comicinfo(f) or b"<ComicInfo/>")
        out[f.name] = (fields.get("Series"), fields.get("LocalizedSeries"))
    return out


def kavita(world, sid):
    (kid,) = world.rows("SELECT kavita_series_id FROM series WHERE id = %s", sid)[0]
    s = world.kavita.series_rows[kid]
    return kid, (s["name"], s.get("localizedName"), s.get("nameLocked"), s.get("localizedNameLocked"))


@budget(load="db", seconds=10)
def test_a_series_is_renamed_in_kavita_then_its_files_and_folder_and_keeps_its_kavita_id(world):
    sid = checked(world, "Solo Leveling", romaji="Ore Dake Level Up")
    before = files(world, "Ore Dake")
    kid, _ = kavita(world, sid)
    done, left = renamed(world)
    assert left == [], "nothing left"
    assert [p.series["id"] for p in done] == [sid]
    assert kavita(world, sid) == (kid, ("Solo Leveling", "Ore Dake Level Up", True, True)), (
        "Kavita's name the new one, its localized name the romaji, both locked"
    )
    assert files(world, "Ore Dake") == {}, "the old folder is gone"
    assert files(world, "Solo Leveling") == dict.fromkeys(before, ("Solo Leveling", "Ore Dake Level Up")), (
        "every file carries the name as Series and the romaji as LocalizedSeries"
    )
    assert world.rows("SELECT name, comicinfo_series, localized_name, folder FROM series") == [
        ("Solo Leveling", "Solo Leveling", "Ore Dake Level Up", "library/Solo Leveling")
    ], "1 transaction stores the names and the folder"
    paths = world.rows("SELECT library_path, comicinfo_series FROM published_file ORDER BY 1")
    assert paths == [(f"library/Solo Leveling/{n}", "Solo Leveling") for n in sorted(before)], "file rows follow"
    kept = list((config.abs_path(world.cfg["paths"]["retention"]) / "library-files" / "Ore Dake").glob("*.cbz"))
    assert sorted(p.name for p in kept) == sorted(before), "each old file is kept the retention way"
    world.kavita.scan_library(world.cfg["kavita"]["library_id"])
    world.kavita.run_scans()
    assert kavita(world, sid)[0] == kid, "the scan matches the files to the same series"
    folder = world.kavita.series_folder(kid)
    assert folder == world.library / "Solo Leveling", "Kavita follows the folder"
    assert renamed(world) == ([], []), "nothing is due afterwards"


@budget(load="db", seconds=10)
def test_a_name_held_only_by_its_folder_is_renamed_as_kavita_allows(world):
    sid = checked(world, "Solo Leveling", romaji="Ore Dake Level Up")
    kid, _ = kavita(world, sid)
    world.kavita.series_rows[kid].update(localizedName="Ore Dake Level Up", originalName="Na Honjaman")
    done, left = renamed(world, sid)
    assert (left, [p.series["id"] for p in done]) == ([], [sid]), (
        "Kavita refuses to drop a name its folder carries unless the localized name holds it: written first"
    )
    assert kavita(world, sid) == (kid, ("Solo Leveling", "Ore Dake Level Up", True, True))


@budget(load="db", seconds=10)
def test_a_series_whose_name_is_right_gets_only_its_folder_renamed(world):
    sid = checked(world, "Solo Leveling", name="Solo Leveling", folder="Solo Leveling (old)")
    before = files(world, "Solo Leveling (old)")
    for n, path in ((1, "library/Solo Leveling (old)/Ch.1.cbz"), (2, "library/Solo Leveling (old) 2/Ch.2.cbz")):
        world.rows(
            """INSERT INTO chapter (series_id, kind, identity, number, stage, status, library_path, discovered_at,
                updated_at)
            VALUES (%s, 'download', %s, %s, 'junk', 'ready', %s, '2026-01-01', '2026-01-01') RETURNING id""",
            sid,
            str(n),
            n,
            path,
        )
    writes = len(world.kavita.writes)
    done, _ = renamed(world)
    assert [p.series["id"] for p in done] == [sid]
    assert files(world, "Solo Leveling") == before, "files untouched"
    assert [w for w in world.kavita.writes[writes:] if w[0] != "scan_library"] == [], (
        "no Kavita write for a folder rename"
    )
    assert world.rows("SELECT folder FROM series") == [("library/Solo Leveling",)]
    assert world.rows("SELECT library_path FROM chapter WHERE series_id = %s ORDER BY number", sid) == [
        ("library/Solo Leveling/Ch.1.cbz",),
        ("library/Solo Leveling (old) 2/Ch.2.cbz",),
    ], "an open chapter's path under the old folder follows it; a folder that only starts with its name does not"


@budget(load="db", seconds=10)
def test_a_wrong_kavita_localized_name_is_the_only_change_when_all_else_is_right(world):
    sid = checked(world, "Solo Leveling", romaji="Ore Dake", name="Solo Leveling")
    kid, _ = kavita(world, sid)
    world.kavita.series_rows[kid]["localizedName"] = "Something Else"
    before = files(world, "Solo Leveling")
    done, _ = renamed(world)
    assert [p.series["id"] for p in done] == [sid]
    assert kavita(world, sid)[1] == ("Solo Leveling", "Ore Dake", True, True), "the romaji written, the name kept"
    assert files(world, "Solo Leveling") == before, "no file rewritten"


@pytest.mark.parametrize(
    ("english", "name", "romaji_after"),
    [
        (None, "Ore Dake", None),  # series 1167: the name is the romaji less the mark, so no romanized name is left
        ("Solo Leveling", "Solo Leveling", "Ore Dake"),  # series 913: the romanized name less the mark
        ("Solo Leveling", "Ore Dake", "Ore Dake"),  # the mark with a new name: the files path and a folder move
    ],
)
@budget(load="db", seconds=10)
def test_a_localized_name_given_with_anilists_mark_is_replaced_in_kavita_the_row_and_the_files(
    world, english, name, romaji_after
):
    after = english or name
    sid = checked(world, english, romaji="Ore Dake@COMIC", name=name)
    kid, _ = kavita(world, sid)
    world.kavita.series_rows[kid].update(localizedName="Ore Dake@COMIC", localizedNameLocked=True)
    world.rows("UPDATE series SET localized_name = 'Ore Dake@COMIC' WHERE id = %s RETURNING id", sid)
    for n, f in enumerate(sorted((world.library / name).glob("*.cbz")), 1):  # as the earlier rename wrote them
        xml = comicinfo_xml(Series=name, LocalizedSeries="Ore Dake@COMIC", Number=n).encode()
        archive.replace_member(f, archive.COMICINFO, xml)
    before = files(world, name)
    section = status.run(world.cfg)
    assert any(line.startswith(f"  series {sid} ") and "AniList's mark" in line for line in section), section
    done, left = renamed(world, sid)
    assert (left, [p.series["id"] for p in done]) == ([], [sid]), "the marked localized name is due"
    assert kavita(world, sid)[1][:2] == (after, romaji_after or ""), "Kavita's localized name without the mark"
    assert world.rows("SELECT localized_name FROM series WHERE id = %s", sid) == [(romaji_after,)]
    assert files(world, after) == dict.fromkeys(before, (after, romaji_after)), "every file's LocalizedSeries follows"
    assert renamed(world, sid) == ([], []), "nothing is due afterwards"


@pytest.mark.parametrize("english", [None, "Solo Leveling"])
@budget(load="db", seconds=10)
def test_a_mark_repair_stopped_among_the_files_is_finished_by_the_next_run(world, monkeypatch, english):
    name = english or "Ore Dake"
    bulk = (*BULK, ("Ch.2.cbz", "Grp_Chapter 2", "2"))
    sid = checked(world, english, romaji="Ore Dake@COMIC", name=name, bulk=bulk)
    kid, _ = kavita(world, sid)
    world.kavita.series_rows[kid].update(localizedName="Ore Dake@COMIC", localizedNameLocked=True)
    for n, f in enumerate(sorted((world.library / name).glob("*.cbz")), 1):
        xml = comicinfo_xml(Series=name, LocalizedSeries="Ore Dake@COMIC", Number=n).encode()
        archive.replace_member(f, archive.COMICINFO, xml)
    assert len(files(world, name)) == 2, "a stop among the files needs 2"
    real, calls = rename.rewrite.copy_replacing, []

    def stops_at_the_second(*args):
        calls.append(args)
        if len(calls) == 2:
            raise OSError(errno.EIO, "the share went away")
        real(*args)

    monkeypatch.setattr(rename.rewrite, "copy_replacing", stops_at_the_second)
    with pytest.raises(OSError, match="share went away"):
        renamed(world, sid)
    monkeypatch.setattr(rename.rewrite, "copy_replacing", real)
    assert kavita(world, sid)[1][1] == "Ore Dake@COMIC", "Kavita keeps the mark until every file is rewritten"
    done, left = renamed(world, sid)
    assert (left, [p.series["id"] for p in done]) == ([], [sid]), "the next run finds the mark and finishes"
    romaji = "Ore Dake" if english else None
    assert set(files(world, name).values()) == {(name, romaji)}, "every file without the mark"
    assert kavita(world, sid)[1][1] == (romaji or ""), "Kavita's localized name without the mark"


@budget(load="db", seconds=10)
def test_a_name_another_series_holds_holds_the_series_and_changes_nothing(world):
    world.kavita_series("Solo-Leveling")
    sid = checked(world, "Solo Leveling")
    before = files(world, "Ore Dake")
    done, left = renamed(world, sid)
    assert done == []
    assert "not free" in left[0], "listed"
    assert world.rows("SELECT status FROM series WHERE id = %s", sid) == [("needs_human",)], "D2: a clash holds it"
    assert files(world, "Ore Dake") == before, "nothing changed"
    assert kavita(world, sid)[1][0] == "Ore Dake", "Kavita's name unchanged"


@budget(load="db", seconds=10)
def test_a_romaji_another_series_holds_is_left_out(world):
    world.kavita_series("Ore-Dake Level Up")
    sid = checked(world, "Solo Leveling", romaji="Ore Dake Level Up")
    renamed(world, sid)
    assert kavita(world, sid)[1][:2] == ("Solo Leveling", ""), "no romaji: Kavita's localized name emptied"
    assert set(files(world, "Solo Leveling").values()) == {("Solo Leveling", None)}, "no LocalizedSeries"


@budget(load="db", seconds=10)
def test_a_kavita_write_that_does_not_read_back_touches_no_file(world, monkeypatch):
    sid = checked(world, "Solo Leveling")
    before = files(world, "Ore Dake")
    monkeypatch.setattr(world.kavita, "rename_series", lambda kid, _n, _l: world.kavita.series(kid))
    done, left = renamed(world, sid)
    assert done == []
    assert "not what was sent" in left[0], "listed"
    assert files(world, "Ore Dake") == before, "no file touched"
    assert world.rows("SELECT comicinfo_series FROM series") == [("Ore Dake",)], "no row written"


@budget(load="db", seconds=10)
def test_a_rename_stopped_before_its_transaction_is_finished_by_the_next_run(world, monkeypatch):
    sid = checked(world, "Solo Leveling", romaji="Ore Dake Level Up")
    names = sorted(files(world, "Ore Dake"))

    def stops(*_args):
        msg = "stopped"
        raise RuntimeError(msg)

    with monkeypatch.context() as m:
        m.setattr(rename, "_store", stops)
        with pytest.raises(RuntimeError, match="stopped"):
            renamed(world, sid)
    assert files(world, "Ore Dake") == {}, "the folder was renamed before the stop"
    assert world.rows("SELECT folder FROM series") == [("library/Ore Dake",)], "the rows were not"
    done, left = renamed(world, sid)
    assert (left, [p.series["id"] for p in done]) == ([], [sid]), "the next run finishes it"
    assert sorted(files(world, "Solo Leveling")) == names
    assert world.rows("SELECT folder, comicinfo_series FROM series") == [("library/Solo Leveling", "Solo Leveling")]


@budget(load="db", seconds=10)
def test_a_busy_series_is_left_as_it_is(world):
    sid = checked(world, "Solo Leveling")
    world.rows("UPDATE published_file SET pending_error = 'failed' RETURNING id")
    done, left = renamed(world, sid)
    assert done == []
    assert "busy" in left[0], "listed with why"
    assert files(world, "Ore Dake") != {}, "nothing moved"


@budget(load="db", seconds=10)
def test_the_wait_requests_scans_until_kavita_follows_the_folder(world):
    checked(world, "Solo Leveling")
    done, _ = renamed(world)
    with closing(db.connect(world.cfg)) as conn:
        ctx = world.context(conn, "export")
        assert rename.wait_for_kavita(ctx, done, 0, sleep=lambda _s: None) == done, "not followed: listed"
        assert rename.wait_for_kavita(ctx, done, 5, sleep=lambda _s: world.kavita.run_scans()) == [], "followed"
    assert [w for w in world.kavita.writes if w[0] == "scan_library"], "a library scan requested"


@budget(load="db", seconds=10)
def test_series_names_lists_the_plan_and_writes_nothing(world, tmp_path, monkeypatch, capsys):
    sid = checked(world, "Solo Leveling", romaji="Ore Dake Level Up")
    monkeypatch.setattr(workflow, "context", lambda _cfg, conn, part: world.context(conn, part))
    before = files(world, "Ore Dake")
    assert cli.main(["--config", str(config_file(tmp_path, world.cfg)), "series", "names"]) == 0
    out = capsys.readouterr().out
    assert f"series {sid} (Ore Dake): name -> 'Solo Leveling' (anilist)" in out, out
    assert "folder -> library/Solo Leveling" in out, out
    assert files(world, "Ore Dake") == before, "nothing written"
    assert world.rows("SELECT comicinfo_series FROM series") == [("Ore Dake",)]


@budget(load="pure")
def test_a_file_with_an_element_the_schema_does_not_take_rebuilds_without_it():
    xml = comicinfo_xml(Series="Old", LocalizedSeries="Stale", Number="3", Extension="x").encode()
    got = comicinfo.read_all(rename.new_xml("f.cbz", xml, series_name.Chosen("New", "", "anilist")))
    assert got == {"Series": "New", "Number": "3"}, "Series the name, no stale LocalizedSeries, unknown element dropped"


@budget(load="pure")
def test_a_rebuilt_file_keeps_the_last_valid_copy_of_a_repeated_element():
    """`series rename` reads a file's fields as every other reader does (comicinfo.valid_fields)."""
    xml = b"<ComicInfo><Series>Old</Series><Number>3</Number><Volume>2</Volume><Volume>x</Volume></ComicInfo>"
    got = comicinfo.read_all(rename.new_xml("f.cbz", xml, series_name.Chosen("New", "", "anilist")))
    assert got.get("Volume") == "2", "Volume x is invalid: the valid Volume 2 is kept"


def raising(error, real, on_kid):
    """Return a rename_series that raises error for on_kid and calls real for the others."""

    def rename_series(kid, name, localized):
        if kid == on_kid:
            raise error
        return real(kid, name, localized)

    return rename_series


@budget(load="db", seconds=10)
def test_a_kavita_refusal_lists_the_series_and_the_run_goes_on(world, monkeypatch):
    first = checked(world, "Solo Leveling")
    second = checked(world, "Second Life", name="Niban", al_id="7")
    kid, _ = kavita(world, first)
    refusal = http.HttpError(400, "http://kavita.invalid/api/Series/update", b"bad name")
    monkeypatch.setattr(world.kavita, "rename_series", raising(refusal, world.kavita.rename_series, kid))
    done, left = renamed(world)
    assert [p.series["id"] for p in done] == [second], "the next series is renamed"
    assert left == [f"series {first}: not renamed: HTTP 400 from http://kavita.invalid/api/Series/update: bad name"]
    assert files(world, "Ore Dake") != {}, "the refused series is left as it is"


@budget(load="db", seconds=10)
def test_a_kavita_refusal_of_the_localized_name_after_the_folder_moved_is_finished_by_the_next_run(world, monkeypatch):
    sid = checked(world, "Solo Leveling", romaji="Ore Dake Level Up")
    real, calls = world.kavita.rename_series, []

    def second_call_fails(k, name, localized):
        calls.append(k)
        if len(calls) == 2:
            raise http.HttpError(400, "http://kavita.invalid/api/Series/update", b"")
        return real(k, name, localized)

    with monkeypatch.context() as m:
        m.setattr(world.kavita, "rename_series", second_call_fails)
        done, left = renamed(world, sid)
    assert ([p.series["id"] for p in done], len(left)) == ([sid], 1), "renamed, its localized name listed"
    assert "localized name not set" in left[0]
    assert world.rows("SELECT folder, comicinfo_series, localized_name FROM series") == [
        ("library/Solo Leveling", "Ore Dake", "Ore Dake")
    ], "the folder is stored; the old name stays the localized and the stored ComicInfo name, so it is still due"
    assert kavita(world, sid)[1][:2] == ("Solo Leveling", "Ore Dake"), "as Kavita holds it"
    done, left = renamed(world, sid)
    assert ([p.series["id"] for p in done], left) == ([sid], []), "the next run finishes"
    assert kavita(world, sid)[1][:2] == ("Solo Leveling", "Ore Dake Level Up")
    assert world.rows("SELECT localized_name FROM series") == [("Ore Dake Level Up",)]


@budget(load="db", seconds=10)
def test_recorded_sizes_follow_the_rewritten_files(world):
    sid = checked(world, "Solo Leveling")
    world.rows("UPDATE published_file SET size = 1 WHERE series_id = %s RETURNING id", sid)
    renamed(world, sid)
    rows = world.rows("SELECT library_path, size FROM published_file")
    assert rows, "expected published_file rows after rename"
    for path, size in rows:
        assert size == config.to_local(world.cfg, path).stat().st_size, "the size of the file on disk"


@budget(load="db", seconds=10)
@pytest.mark.parametrize("stray", ["Stray.cbz", "Stray.CBR", "Stray.tar.gz"])
def test_an_archive_in_the_folder_without_a_row_leaves_the_series(world, stray):
    sid = checked(world, "Solo Leveling")
    (world.library / "Ore Dake" / stray).write_bytes(b"")
    done, left = renamed(world, sid)
    assert done == []
    assert f"has no row for: {stray}" in left[0], "any archive Kavita reads, in any case, would keep the old name"


@budget(load="db", seconds=10)
def test_the_wait_ends_when_kavita_does_not_answer(world, monkeypatch):
    checked(world, "Solo Leveling")
    done, _ = renamed(world)

    def unreachable(_kid):
        service, msg = "kavita", "timed out"
        raise workflow.Unreachable(service, msg)

    monkeypatch.setattr(world.kavita, "series_folder", unreachable)
    with closing(db.connect(world.cfg)) as conn:
        ctx = world.context(conn, "export")
        assert rename.wait_for_kavita(ctx, done, 5, sleep=lambda _s: None) == done, "listed, not raised"


@budget(load="db", seconds=10)
def test_status_lists_the_names_due_and_an_override_file_it_cannot_read(world):
    sid = checked(world, "Solo Leveling")
    other = checked(world, "Second Life", name="Niban", al_id="7")
    (rules_key,) = world.rows("SELECT rules_key FROM series WHERE id = %s", other)[0]
    overrides = config.abs_path(world.cfg["paths"]["naming_overrides"])
    overrides.mkdir(parents=True, exist_ok=True)
    (overrides / f"{rules_key}.yaml").write_bytes(b"name: [A]\n")
    lines = status.run(world.cfg)
    at = lines.index("Series names waiting for series rename:")
    section = lines[at + 1 :]
    assert f"  series {sid} (Ore Dake): 'Solo Leveling': files, Kavita name, folder" in section, section
    assert any(line.startswith(f"  series {other}: ") and "name" in line for line in section), section


@budget(load="db", seconds=20)
def test_series_rename_lists_what_it_left_and_exits_1(world, tmp_path, monkeypatch, capsys):
    world.kavita_series("Solo-Leveling")
    sid = checked(world, "Solo Leveling")
    monkeypatch.setattr(workflow, "context", lambda _cfg, conn, part: world.context(conn, part))
    argv = ["--config", str(config_file(tmp_path, world.cfg)), "series", "rename", "--all", "--wait", "0", "--yes"]
    assert cli.main(argv) == 1, "a series not renamed: exit 1"
    assert f"series {sid} (Ore Dake): name taken" in capsys.readouterr().err


@budget(load="db", seconds=20)
def test_series_rename_refuses_to_run_without_retention(world, tmp_path, monkeypatch, capsys):
    checked(world, "Solo Leveling")
    monkeypatch.setattr(workflow, "context", lambda _cfg, conn, part: world.context(conn, part))
    cfg_file = str(config_file(tmp_path, world.cfg))
    argv = ["--config", cfg_file, "--set", "export.retention_days=0", "series", "rename", "--all", "--yes"]
    assert cli.main(argv) == 2, "refused: nothing would keep the original files"
    assert "retention_days is 0" in capsys.readouterr().err


def never_sleeps(_seconds):
    msg = "slept"
    raise AssertionError(msg)


@budget(load="db", seconds=10)
def test_a_zero_wait_requests_the_scan_and_never_sleeps(world):
    checked(world, "Solo Leveling")
    done, _ = renamed(world)
    with closing(db.connect(world.cfg)) as conn:
        assert rename.wait_for_kavita(world.context(conn, "export"), done, 0, sleep=never_sleeps) == done
    assert [w for w in world.kavita.writes if w[0] == "scan_library"], "the scan is still requested"


@budget(load="db", seconds=10)
def test_a_scan_request_kavita_does_not_answer_ends_the_wait(world, monkeypatch):
    checked(world, "Solo Leveling")
    done, _ = renamed(world)

    def unreachable(_library_id):
        service, msg = "kavita", "timed out"
        raise workflow.Unreachable(service, msg)

    monkeypatch.setattr(world.kavita, "scan_library", unreachable)
    with closing(db.connect(world.cfg)) as conn:
        assert rename.wait_for_kavita(world.context(conn, "export"), done, 5, sleep=never_sleeps) == done


@budget(load="db", seconds=10)
def test_kavita_is_renamed_before_the_folder_moves_when_no_file_changes(world, monkeypatch):
    sid = checked(world, "Solo Leveling", name="Solo Leveling", folder="Old Folder")
    kid, _ = kavita(world, sid)
    world.kavita.series_rows[kid]["name"] = "Wrong Name"
    refusal = http.HttpError(400, "http://kavita.invalid/api/Series/update", b"")
    monkeypatch.setattr(world.kavita, "rename_series", raising(refusal, world.kavita.rename_series, kid))
    done, left = renamed(world, sid)
    assert (done, len(left)) == ([], 1), "listed"
    assert files(world, "Old Folder") != {}, "the folder did not move under a name Kavita lacks"
    assert world.rows("SELECT folder FROM series") == [("library/Old Folder",)]


@budget(load="db", seconds=10)
def test_a_names_only_rename_does_not_wait_on_a_folder_kavita_cannot_name(world, monkeypatch):
    sid = checked(world, "Solo Leveling", name="Solo Leveling")
    kid, _ = kavita(world, sid)
    world.kavita.series_rows[kid]["name"] = "Wrong Name"

    def two_folders(_kid):
        msg = "series spans 2 folders"
        raise kavita_client.FolderError(msg)

    monkeypatch.setattr(world.kavita, "series_folder", two_folders)
    outcome = rename.Outcome()
    with closing(db.connect(world.cfg)) as conn:
        ctx = world.context(conn, "export")
        rename.apply(ctx, rename.check(ctx, rename.read_db(world.cfg, conn, [sid])), outcome)
    assert ([o.series["id"] for o in outcome.renamed], outcome.moved) == ([sid], []), (
        "no folder moved and no file changed: nothing for Kavita to follow"
    )
    assert kavita(world, sid)[1][0] == "Solo Leveling", "renamed in Kavita"


@budget(load="db", seconds=10)
def test_an_override_file_that_cannot_be_read_is_a_line_of_the_status_list(world, monkeypatch):
    sid = checked(world, "Solo Leveling")

    def denied(_overrides, _key):
        msg = "permission denied"
        raise PermissionError(13, msg)

    monkeypatch.setattr(rename.volumes, "override_name", denied)
    lines = status.run(world.cfg)
    section = lines[lines.index("Series names waiting for series rename:") + 1 :]
    assert section == [f"  series {sid}: its override file cannot be read: [Errno 13] permission denied"], section


@budget(load="db", seconds=10)
def test_a_renamed_series_series_only_named_by_its_old_name_is_listed(world):
    sid = checked(world, "Solo Leveling")
    world.rows("UPDATE series SET original_name = NULL RETURNING id")  # an original name keeps it in scope
    done, _ = renamed(world)
    cfg = copy.deepcopy(world.cfg)
    cfg["series"]["only"] = ["Ore Dake"]
    assert rename.only_lines(cfg, done) == [
        f"series {sid}: out of scope now: series.only must name it 'Solo Leveling'"
    ], "workflow.in_scope over its names after the rename"
    cfg["series"]["only"] = ["Ore Dake", "Solo Leveling"]
    assert rename.only_lines(cfg, done) == [], "still named there"


@budget(load="db", seconds=20)
def test_series_rename_exits_1_when_kavita_has_not_followed_within_the_wait(world, tmp_path, monkeypatch, capsys):
    sid = checked(world, "Solo Leveling")
    monkeypatch.setattr(workflow, "context", lambda _cfg, conn, part: world.context(conn, part))
    argv = ["--config", str(config_file(tmp_path, world.cfg)), "series", "rename", str(sid), "--wait", "0", "--yes"]
    assert cli.main(argv) == 1, "Kavita has not followed within --wait 0: exit 1"
    captured = capsys.readouterr()
    assert f"series {sid} (Ore Dake): name -> 'Solo Leveling'" in captured.out, captured.out
    assert "Kavita has not followed its folder to library/Solo Leveling" in captured.err
    assert [w for w in world.kavita.writes if w[0] == "scan_library"], "the scan is requested"


@budget(load="db", seconds=20)
def test_series_rename_exits_0_once_kavita_follows(world, tmp_path, monkeypatch, capsys):
    sid = checked(world, "Solo Leveling")
    monkeypatch.setattr(workflow, "context", lambda _cfg, conn, part: world.context(conn, part))
    monkeypatch.setattr(rename, "POLL_SECONDS", 0)
    request = world.kavita.scan_library

    def scan_runs_at_once(library_id):
        request(library_id)
        world.kavita.run_scans()

    monkeypatch.setattr(world.kavita, "scan_library", scan_runs_at_once)
    argv = ["--config", str(config_file(tmp_path, world.cfg)), "series", "rename", "--all", "--yes"]
    assert cli.main(argv) == 0, "renamed and followed: exit 0"
    assert f"series {sid} (Ore Dake): name -> 'Solo Leveling'" in capsys.readouterr().out


@budget(load="db", seconds=10)
def test_a_dropped_share_in_an_override_read_is_1_status_line_and_ends_a_rename(world, monkeypatch):
    sid = checked(world, "Solo Leveling")

    def dropped(_overrides, _key):
        msg = "I/O error"
        raise OSError(errno.EIO, msg)

    monkeypatch.setattr(rename.volumes, "override_name", dropped)
    lines = status.run(world.cfg)
    section = lines[lines.index("Series names waiting for series rename:") + 1 :]
    assert section == ["  override files cannot be read: [Errno 5] I/O error"], "1 line, not 1 per series"
    with pytest.raises(OSError, match="I/O error"):
        renamed(world, sid)


@budget(load="db", seconds=10)
def test_a_case_only_rename_renames_the_folder(world):
    sid = checked(world, "Solo Leveling", name="solo leveling")
    (rules_key,) = world.rows("SELECT rules_key FROM series WHERE id = %s", sid)[0]
    overrides = config.abs_path(world.cfg["paths"]["naming_overrides"])
    overrides.mkdir(parents=True, exist_ok=True)
    (overrides / f"{rules_key}.yaml").write_bytes(b"name: Solo Leveling\n")  # a person's spelling: case-only
    done, left = renamed(world, sid)
    assert ([p.series["id"] for p in done], left) == ([sid], [])
    assert sorted(p.name for p in world.library.iterdir() if p.is_dir()) == ["Solo Leveling"], "renamed in place"
    assert world.rows("SELECT folder, comicinfo_series FROM series") == [("library/Solo Leveling", "Solo Leveling")]


@pytest.mark.skipif(
    sys.platform == "win32", reason="2 folders differing only in case need a case-sensitive file system"
)
@budget(load="db", seconds=10)
def test_a_folder_differing_only_in_case_is_taken(world):
    sid = checked(world, "Solo Leveling", name="solo leveling")
    (rules_key,) = world.rows("SELECT rules_key FROM series WHERE id = %s", sid)[0]
    overrides = config.abs_path(world.cfg["paths"]["naming_overrides"])
    overrides.mkdir(parents=True, exist_ok=True)
    (overrides / f"{rules_key}.yaml").write_bytes(b"name: Solo Leveling\n")
    (world.library / "Solo Leveling").mkdir()
    done, left = renamed(world, sid)
    assert done == []
    assert "the folder name is taken by library/Solo Leveling" in left[0]


@budget(load="db", seconds=10)
def test_status_tests_a_romaji_against_series_out_of_series_only(world):
    world.kavita_series("Ore-Dake Level Up")
    sid = checked(world, "Solo Leveling", romaji="Ore Dake Level Up")
    renamed(world, sid)
    cfg = copy.deepcopy(world.cfg)
    cfg["series"]["only"] = ["Solo Leveling"]
    lines = status.run(cfg)
    section = lines[lines.index("Series names waiting for series rename:") + 1 :]
    assert section == ["  none"], "the romaji another series of the library holds is left out, as series rename does"


def _patch_rename_denials(monkeypatch, denials):
    real, tries, waits = Path.rename, [], []

    def denied(self, target):
        tries.append(self.name)
        if len(tries) <= denials:
            raise PermissionError(13, "Access is denied")
        return real(self, target)

    monkeypatch.setattr(rename.time, "sleep", waits.append)
    monkeypatch.setattr(Path, "rename", denied)
    return tries, waits


@budget(load="db", seconds=10)
def test_a_folder_rename_the_share_denies_once_succeeds_on_retry(world, monkeypatch):
    sid = checked(world, "Solo Leveling")
    _tries, waits = _patch_rename_denials(monkeypatch, denials=1)
    done, left = renamed(world, sid)
    assert ([p.series["id"] for p in done], left) == ([sid], [])
    assert waits[0] == rename.FOLDER_RETRY_SECONDS, "1 pause before the 2nd try"
    assert (world.library / "Solo Leveling").is_dir(), "renamed on the 2nd try"


@budget(load="db", seconds=10)
def test_a_folder_rename_the_share_denies_twice_raises(world, monkeypatch):
    sid = checked(world, "Solo Leveling")
    tries, _waits = _patch_rename_denials(monkeypatch, denials=2)
    with pytest.raises(PermissionError, match="Access is denied"):
        renamed(world, sid)
    assert tries == ["Ore Dake", "Ore Dake"], "tried twice, then the share error ends the run"


@budget(load="db", seconds=10)
def test_a_series_with_no_romanized_name_kavita_has_not_followed_is_finished_by_the_next_run(world):
    sid = checked(world, "Solo Leveling")
    outcome = rename.Outcome()
    with closing(db.connect(world.cfg)) as conn:
        ctx = world.context(conn, "export")
        rename.apply(ctx, rename.check(ctx, rename.read_db(world.cfg, conn, [sid])), outcome)
        rename.finish_names(ctx, outcome, outcome.moved)  # Kavita has not followed: nothing given
    assert world.rows("SELECT comicinfo_series, localized_name FROM series") == [("Ore Dake", "Ore Dake")]
    done, left = renamed(world)
    assert ([p.series["id"] for p in done], left) == ([sid], []), "the next run finishes it"
    assert world.rows("SELECT comicinfo_series, localized_name FROM series") == [("Solo Leveling", None)], (
        "the old name no longer the localized name: a series with no romanized name is not left with it"
    )
    assert kavita(world, sid)[1][:2] == ("Solo Leveling", "")


@budget(load="db", seconds=10)
def test_wait_for_kavita_invalidates_cached_volumes_between_polls(world):
    sid = checked(world, "Solo Leveling")
    (kid,) = world.rows("SELECT kavita_series_id FROM series WHERE id = %s", sid)[0]
    root = "/manga"
    old_vols = [
        {
            "id": 1,
            "chapters": [
                {
                    "id": 10,
                    "pagesRead": 0,
                    "lastModifiedUtc": "",
                    "files": [{"id": 100, "filePath": f"{root}/Ore Dake/Ch.1.cbz", "bytes": 1, "pages": 1}],
                }
            ],
        }
    ]
    new_vols = [
        {
            "id": 1,
            "chapters": [
                {
                    "id": 10,
                    "pagesRead": 0,
                    "lastModifiedUtc": "",
                    "files": [{"id": 100, "filePath": f"{root}/Solo Leveling/Ch.1.cbz", "bytes": 1, "pages": 1}],
                }
            ],
        }
    ]
    service = CannedService(
        "kavita",
        {
            "/api/Plugin/authenticate": {"token": "t"},
            "/api/Library/libraries": [{"id": 1, "name": "Manga", "folders": [root]}],
            "/api/Library/scan": {},
            "/api/Series/volumes": Each([old_vols, new_vols]),
        },
    )
    real_kavita = kavita_client.Kavita("http://kavita.invalid", "k", {root: str(world.library)}, service)
    with closing(db.connect(world.cfg)) as conn:
        ctx = world.context(conn, "export")
        plans = rename.check(ctx, rename.read_db(world.cfg, conn, [sid]))
        moved = [p for p in plans if p.series["id"] == sid]
        real_ctx = dataclasses.replace(ctx, kavita=real_kavita)
        behind = rename.wait_for_kavita(real_ctx, moved, minutes=1, sleep=lambda _: None)
    assert behind == [], "poll 2 sees the moved folder because wait_for_kavita invalidates the volumes cache"
    vol_calls = [p for _, p, _ in service.sent if p.startswith(f"/api/Series/volumes?seriesId={kid}")]
    assert len(vol_calls) == 2


@budget(load="db", seconds=10)
def test_series_rename_frees_dead_claims_while_series_names_stays_read_only(world, tmp_path, monkeypatch):
    sid = checked(world, "Solo Leveling")
    ((cid,),) = world.rows(
        """INSERT INTO chapter (series_id, kind, identity, number, stage, status, claimed_by, discovered_at,
            updated_at)
        VALUES (%s, 'download', '1', 1, 'junk', 'claimed', 'process@dead-host', '2026-01-01', '2026-01-01')
        RETURNING id""",
        sid,
    )
    monkeypatch.setattr(workflow, "context", lambda _cfg, conn, part: world.context(conn, part))
    monkeypatch.setattr(rename, "wait_for_kavita", lambda *_args, **_kwargs: [])
    path = str(config_file(tmp_path, world.cfg))
    assert cli.main(["--config", path, "series", "names", str(sid)]) == 0
    assert world.rows("SELECT status, claimed_by FROM chapter WHERE id = %s", cid) == [
        ("claimed", "process@dead-host")
    ], "series names is read-only and leaves dead claims untouched"
    assert cli.main(["--config", path, "series", "rename", str(sid), "--yes"]) == 0
    assert world.rows("SELECT status, claimed_by FROM chapter WHERE id = %s", cid) == [("ready", None)], (
        "series rename frees dead claims before checking"
    )


@budget(load="db", seconds=10)
def test_series_rename_rewrites_subfolder_comicinfo_without_recreating_kavita_series(world):
    """Series rename removes subfolder ComicInfo.xml so Kavita's entry-order scan keeps the series id."""
    sid = checked(world, "Solo Leveling", romaji="Ore Dake Level Up")
    kid, _ = kavita(world, sid)
    before_cbzs = sorted((world.library / "Ore Dake").glob("*.cbz"))
    assert before_cbzs, "expected CBZs in Ore Dake before rename"
    for n, f in enumerate(before_cbzs, 1):
        pages = archive.pages(f)
        archive.write(f, [("Chapter 1/ComicInfo.xml", comicinfo_xml(Series="Ore Dake", Number=n).encode()), *pages])
    done, left = renamed(world)
    assert left == [], f"unexpected left: {left}"
    assert [p.series["id"] for p in done] == [sid]
    after_cbzs = sorted((world.library / "Solo Leveling").glob("*.cbz"))
    assert len(after_cbzs) == len(before_cbzs), "every CBZ moved into Solo Leveling"
    for f in after_cbzs:
        with zipfile.ZipFile(f) as z:
            ci = [n for n in z.namelist() if n.lower().endswith("comicinfo.xml") and not archive.is_junk(n)]
            assert ci == [archive.COMICINFO], f"{f.name} still holds subfolder ComicInfo.xml: {ci}"
    world.kavita.scan_library(4)
    world.kavita.run_scans()
    assert kid in world.kavita.series_rows, "Kavita kept the same series id after scanning renamed files"


@budget(load="db", seconds=15)
def test_rename_rerun_after_wait_0_waits_for_kavita_before_dropping_localized_name(world, tmp_path, monkeypatch):
    """Rerun after --wait 0 moved the folder waits for Kavita to follow before dropping localizedName."""
    sid = checked(world, "Solo Leveling", romaji="Ore Dake Level Up")
    kid, _ = kavita(world, sid)
    # Give originalName != old_name ("Ore Dake") so Kavita would fail if localizedName dropped prematurely.
    world.kavita.series_rows[kid]["originalName"] = "Na Honjaman"
    monkeypatch.setattr(workflow, "context", lambda _cfg, conn, part: world.context(conn, part))
    cfg_path = str(config_file(tmp_path, world.cfg))

    # Run 1: --wait 0 moves the folder and leaves localizedName = "Ore Dake" while Kavita hasn't scanned.
    assert cli.main(["--config", cfg_path, "series", "rename", "--wait", "0", str(sid), "--yes"]) == 1
    assert (world.library / "Solo Leveling").is_dir()
    assert world.kavita.series_rows[kid]["localizedName"] == "Ore Dake"
    assert world.rows("SELECT folder, comicinfo_series FROM series WHERE id = %s", sid) == [
        ("library/Solo Leveling", "Ore Dake")
    ]

    # Run 2 (still --wait 0, Kavita still sees old folder): must NOT prematurely drop localizedName.
    scans_before = len([w for w in world.kavita.writes if w[0] == "scan_library"])
    assert cli.main(["--config", cfg_path, "series", "rename", "--wait", "0", str(sid), "--yes"]) == 1
    assert world.kavita.series_rows[kid]["localizedName"] == "Ore Dake", (
        "localizedName must stay old name until Kavita follows the moved folder"
    )
    assert len([w for w in world.kavita.writes if w[0] == "scan_library"]) > scans_before

    # Now Kavita scans and follows the moved folder; Run 3 completes localizedName + comicinfo_series.
    world.kavita.run_scans()
    assert cli.main(["--config", cfg_path, "series", "rename", "--wait", "1", str(sid), "--yes"]) == 0
    assert world.kavita.series_rows[kid]["localizedName"] == "Ore Dake Level Up"
    assert world.rows("SELECT comicinfo_series FROM series WHERE id = %s", sid) == [("Solo Leveling",)]


@budget(load="db", seconds=10)
def test_rename_leaves_series_when_chosen_name_leaves_no_safe_folder_name(world):
    """rename.check leaves a series whose chosen name strips to an empty folder name."""
    sid = checked(world, "Solo Leveling")
    kid, _ = kavita(world, sid)
    # Series already holds name "..." so name_changes is False and only the folder rename is due.
    world.kavita.series_rows[kid]["name"] = "..."
    world.rows("UPDATE series SET name = '...', comicinfo_series = '...' WHERE id = %s RETURNING id", sid)
    overrides = config.abs_path(world.cfg["paths"]["naming_overrides"])
    overrides.mkdir(parents=True, exist_ok=True)
    ((rk,),) = world.rows("SELECT rules_key FROM series WHERE id = %s", sid)
    (overrides / f"{rk}.yaml").write_text('name: "..."\n', encoding="utf-8")
    with closing(db.connect(world.cfg)) as conn:
        planned = rename.check(world.context(conn, "export"), rename.read_db(world.cfg, conn, [sid]))
    assert len(planned) == 1
    assert planned[0].problem == "its name leaves no folder name once made safe"


@budget(load="db", seconds=15)
def test_check_detects_in_run_name_clash_between_two_series(world):
    """Ensures rename.check flags the second series as a clash when two series in one run choose the same name."""
    sid1 = checked(world, "Shared Title", name="Series Alpha", al_id="200001")
    sid2 = checked(world, "Shared Title", name="Series Beta", al_id="200002")
    with closing(db.connect(world.cfg)) as conn:
        planned = rename.check(world.context(conn, "export"), rename.read_db(world.cfg, conn, [sid1, sid2]))
    assert planned[0].problem is None
    assert planned[1].clash is True
    assert planned[1].problem is not None
    assert f"series {sid1} of this run gets that name" in planned[1].problem


@budget(load="db", seconds=15)
def test_finish_names_continues_past_behind_and_failing_series(world, monkeypatch):
    """Checks finish_names skips series Kavita has not followed and continues past a Kavita write failure."""
    sid1 = checked(world, "First New", "First Romaji", name="First Moved", al_id="200011")
    sid2 = checked(world, "Second New", "Second Romaji", name="Second Moved", al_id="200012")
    sid3 = checked(world, "Third New", "Third Romaji", name="Third Moved", al_id="200013")
    kid2, _ = kavita(world, sid2)
    with closing(db.connect(world.cfg)) as conn:
        ctx = world.context(conn, "export")
        planned = rename.check(ctx, rename.read_db(world.cfg, conn, [sid1, sid2, sid3]))
        outcome = rename.Outcome()
        rename.apply(ctx, planned, outcome)
        assert len(outcome.localized) == 3

        real_rename = world.kavita.rename_series

        def flaky_rename(series_id, name, localized):
            if series_id == kid2:
                raise rename.http.HttpError(500, "http://kavita/rename", b"boom")
            return real_rename(series_id, name, localized)

        monkeypatch.setattr(world.kavita, "rename_series", flaky_rename)
        rename.finish_names(ctx, outcome, behind=[outcome.localized[0]])
    assert world.rows("SELECT comicinfo_series, localized_name FROM series WHERE id = %s", sid1) == [
        ("First Moved", "First Moved")
    ]
    assert world.rows("SELECT comicinfo_series, localized_name FROM series WHERE id = %s", sid2) == [
        ("Second Moved", "Second Moved")
    ]
    assert world.rows("SELECT comicinfo_series, localized_name FROM series WHERE id = %s", sid3) == [
        ("Third New", "Third Romaji")
    ]
    assert any(f"series {sid2}: localized name not set:" in line for line in outcome.left)


@budget(load="db", seconds=10)
def test_waiting_reports_localized_name_when_localized_is_due(world):
    """Verifies rename.waiting includes 'localized name' in status output when only localized name is due."""
    sid = checked(world, "Solo Leveling", "Ore Dake", name="Solo Leveling", al_id="200021")
    world.rows("UPDATE series SET localized_name = 'Wrong' WHERE id = %s RETURNING id", sid)
    with closing(db.connect(world.cfg)) as conn:
        lines = rename.waiting(world.cfg, rename.read_db(world.cfg, conn, None, for_status=True))
    assert any(line.endswith(": localized name") for line in lines)


@budget(load="db", seconds=10)
def test_a_folder_only_rename_refuses_a_missing_published_file_without_moving_the_folder(world):
    """Folder-only rename checks every published name in the old folder before moving it."""
    bulk = (*BULK, ("Ch.2.cbz", "Grp_Chapter 2", "2"))
    sid = checked(world, "Solo Leveling", name="Solo Leveling", folder="Solo Leveling (old)", bulk=bulk)
    old_folder = world.library / "Solo Leveling (old)"
    missing = min(old_folder.glob("*.cbz"))
    missing.unlink()
    done, left = renamed(world, sid)
    assert done == [], "missing published file refuses the rename"
    assert len(left) == 1, f"expected 1 left line: {left}"
    assert missing.name in left[0], f"listed naming the missing file: {left}"
    assert old_folder.is_dir(), "the old folder was not moved"
    assert not (world.library / "Solo Leveling").exists(), "the target folder was not created"
    assert world.rows("SELECT folder FROM series WHERE id = %s", sid) == [("library/Solo Leveling (old)",)], (
        "the series row stays on the old folder"
    )


@budget(load="db", seconds=10)
def test_a_names_only_rename_refuses_a_missing_published_file_before_writing_kavita(world):
    """Names-only rename (target == stored) also refuses a missing published file before writing Kavita."""
    sid = checked(world, "Solo Leveling", romaji="Ore Dake", name="Solo Leveling")
    kid, _ = kavita(world, sid)
    world.kavita.series_rows[kid]["localizedName"] = "Something Else"
    missing = min((world.library / "Solo Leveling").glob("*.cbz"))
    missing.unlink()
    writes = len(world.kavita.writes)
    done, left = renamed(world, sid)
    assert done == [], "missing published file refuses a names-only rename too"
    assert len(left) == 1, f"expected 1 left line: {left}"
    assert missing.name in left[0], f"listed naming the missing file: {left}"
    assert [w for w in world.kavita.writes[writes:] if w[0] != "scan_library"] == [], (
        "Kavita is not written before the missing file is caught"
    )
    assert kavita(world, sid)[1][1] == "Something Else", "Kavita localizedName untouched"


@budget(load="db", seconds=15)
def test_folder_moved_names_series_rename_when_kavita_folder_is_the_rename_target(world, monkeypatch):
    """Rewinds publish chapters and names retry --series then series rename when Kavita follows a rename target."""
    sid = checked(world, "Solo Leveling", romaji="Ore Dake Level Up")
    world.download(world.manga("Ore Dake"), "Chapter 2")
    world.run(intake)
    world.run(process)
    assert world.rows("SELECT stage, status FROM chapter WHERE series_id = %s", sid) == [("comicinfo", "ready")], (
        "setup: converted download waiting at comicinfo does not block series rename"
    )

    def stops(*_args):
        msg = "stopped"
        raise RuntimeError(msg)

    with monkeypatch.context() as m:
        m.setattr(rename, "_store", stops)
        with pytest.raises(RuntimeError, match="stopped"):
            renamed(world, sid)
    world.kavita.scan_library(world.cfg["kavita"]["library_id"])
    world.kavita.run_scans()

    world.run(export)
    status_, reason = world.rows("SELECT status, status_reason FROM series WHERE id = %s", sid)[0]
    assert status_ == "needs_human"
    assert "library/Ore Dake" in reason, reason
    assert "library/Solo Leveling" in reason, reason
    assert "(retry --series, then series rename)" in reason, (
        "when Kavita's folder is the rename target, the hold names retry --series then series rename"
    )
    assert "series link" not in reason, reason
    assert world.rows("SELECT stage, status FROM chapter WHERE series_id = %s", sid) == [("comicinfo", "ready")], (
        "ready publish chapters are rewound to comicinfo so series rename is not blocked by RENAME_BUSY"
    )
    assert not list((world.library / "Solo Leveling").glob("Ch.2*")), "nothing published while held"

    with closing(db.connect(world.cfg)) as conn:
        workflow.retry_series(world.cfg, conn, sid)
    done, left = renamed(world, sid)
    assert ([p.series["id"] for p in done], left) == ([sid], []), "retry --series then series rename finishes it"
    assert world.rows("SELECT folder, comicinfo_series, localized_name FROM series WHERE id = %s", sid) == [
        ("library/Solo Leveling", "Solo Leveling", "Ore Dake Level Up")
    ]

    world.run(export)
    published = list((world.library / "Solo Leveling").glob("Ch.2*.cbz"))
    assert len(published) == 1, f"export publishes Chapter 2 into the renamed folder: {published}"
    ci = comicinfo.read_all(archive.read_comicinfo(published[0]) or b"<ComicInfo/>")
    assert (ci.get("Series"), ci.get("LocalizedSeries")) == ("Solo Leveling", "Ore Dake Level Up"), (
        "rewound chapter re-runs comicinfo under the renamed series before publishing"
    )


@budget(load="db", seconds=10)
def test_folder_moved_keeps_series_link_hint_when_kavita_folder_is_not_the_rename_target(world):
    """export.folder_moved keeps the series link hint when Kavita's folder is not the series' rename target."""
    sid = checked(world, "Solo Leveling", romaji="Ore Dake Level Up")
    (world.library / "Ore Dake").rename(world.library / "Moved By Hand")
    world.kavita.scan_library(world.cfg["kavita"]["library_id"])
    world.kavita.run_scans()
    with closing(db.connect(world.cfg)) as conn:
        assert export.folder_moved(world.context(conn, "export"), sid) is True
    status_, reason = world.rows("SELECT status, status_reason FROM series WHERE id = %s", sid)[0]
    assert status_ == "needs_human"
    assert "library/Ore Dake" in reason, reason
    assert "library/Moved By Hand" in reason, reason
    assert "(series link, then retry --series)" in reason, (
        "when Kavita's folder is not the rename target, the hold keeps the series link hint"
    )
    assert "series rename" not in reason, reason


@budget(load="db", seconds=10)
def test_folder_moved_keeps_series_link_hint_when_series_is_not_rename_eligible(world):
    """export.folder_moved keeps the series link hint when the series is not eligible for series rename."""
    sid = checked(world, "Solo Leveling", name="Solo Leveling", folder="Solo Leveling (old)")
    (world.library / "Solo Leveling (old)").rename(world.library / "Solo Leveling")
    world.kavita.scan_library(world.cfg["kavita"]["library_id"])
    world.kavita.run_scans()
    world.rows("UPDATE series_check SET data_version = 0 WHERE series_id = %s RETURNING series_id", sid)
    with closing(db.connect(world.cfg)) as conn:
        assert export.folder_moved(world.context(conn, "export"), sid) is True
    status_, reason = world.rows("SELECT status, status_reason FROM series WHERE id = %s", sid)[0]
    assert status_ == "needs_human"
    assert "(series link, then retry --series)" in reason, (
        "an ineligible series cannot be finished by series rename, so the hold keeps the series link hint"
    )
    assert "series rename" not in reason, reason


@budget(load="db", seconds=10)
def test_folder_moved_names_series_rename_for_override_target(world):
    """export.folder_moved checks the naming override file when matching the rename target."""
    sid = checked(world, "Solo Leveling", name="Ore Dake")
    ((rules_key,),) = world.rows("SELECT rules_key FROM series WHERE id = %s", sid)
    overrides = config.abs_path(world.cfg["paths"]["naming_overrides"])
    overrides.mkdir(parents=True, exist_ok=True)
    (overrides / f"{rules_key}.yaml").write_text("name: Custom Title\n", encoding="utf-8")
    (world.library / "Ore Dake").rename(world.library / "Custom Title")
    world.kavita.scan_library(world.cfg["kavita"]["library_id"])
    world.kavita.run_scans()
    with closing(db.connect(world.cfg)) as conn:
        assert export.folder_moved(world.context(conn, "export"), sid) is True
    _, reason = world.rows("SELECT status, status_reason FROM series WHERE id = %s", sid)[0]
    assert "(retry --series, then series rename)" in reason, (
        "an override file's name sets the rename target recognized by folder_moved"
    )


@budget(load="db", seconds=10)
def test_folder_moved_unlinks_stale_staging_file_for_rewound_metadata_rewrite(world):
    """Unlinks a metadata-rewrite chapter's stale staged file when folder_moved rewinds it from publish."""
    sid = checked(world, "Solo Leveling", romaji="Ore Dake Level Up")
    ((file_id, identity, library_path),) = world.rows(
        "SELECT id, identity, library_path FROM published_file WHERE series_id = %s ORDER BY id LIMIT 1", sid
    )
    stale = config.abs_path(world.cfg["paths"]["staging"]) / "meta-rewrite.cbz"
    stale.parent.mkdir(parents=True, exist_ok=True)
    stale.write_bytes(b"zip")
    ((cid,),) = world.rows(
        """INSERT INTO chapter (series_id, kind, identity, stage, status, published_file_id, library_path,
            staged_path, staged_size, comicinfo_series, naming_kind, discovered_at, updated_at)
        VALUES (%s, 'rewrite', %s, 'publish', 'ready', %s, %s, %s, %s, 'Ore Dake', 'main',
            '2026-01-01', '2026-01-01') RETURNING id""",
        sid,
        identity,
        file_id,
        library_path,
        config.to_stored(world.cfg, stale),
        3,
    )
    (world.library / "Ore Dake").rename(world.library / "Solo Leveling")
    world.kavita.scan_library(world.cfg["kavita"]["library_id"])
    world.kavita.run_scans()
    with closing(db.connect(world.cfg)) as conn:
        assert export.folder_moved(world.context(conn, "export"), sid) is True
    assert world.rows("SELECT stage, status, staged_path, staged_size FROM chapter WHERE id = %s", cid) == [
        ("comicinfo", "ready", None, None)
    ], "metadata-rewrite chapter is rewound to comicinfo with staging columns cleared"
    assert not stale.exists(), "stale staged file of the rewound metadata rewrite is unlinked on disk"
