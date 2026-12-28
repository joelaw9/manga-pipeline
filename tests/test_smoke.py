"""The smoke command: reads only, both services tried, a failed check exits 1 (SPEC "Services", "CLI")."""

import os
import sys

import pytest

from manga_pipeline import cli, config, errors, smoke
from manga_pipeline.clients import kavita, suwayomi
from manga_pipeline.errors import Unreachable
from manga_pipeline.metadata import sources as metadata_sources

from tests import base_cfg, pg
from tests.fakes.kavita import FakeKavita
from tests.fakes.sources import fake_sources
from tests.fakes.suwayomi import FakeSuwayomi, cbz
from tests.timing import budget

ROOT = "/kavita/library"


@pytest.fixture
def services(tmp_path, monkeypatch):
    """Provide a fake Suwayomi and a fake Kavita, given to smoke in place of the clients built from config.

    Suwayomi: 1 library manga, 2 chapters, 1 downloaded; Kavita: library 4, 1 series, 1 file.
    """
    suw = FakeSuwayomi(tmp_path / "mangas")
    manga = suw.add_manga("Re:Zero", suw.add_source("MangaDex"))
    first = suw.add_chapter(manga, "Ch.1: Start", "Group")
    suw.add_chapter(manga, "Ch.2")
    suw.enqueue([first])
    suw.finish_downloads()
    suw.writes.clear()
    folder = tmp_path / "library" / "Alpha"
    folder.mkdir(parents=True)
    (folder / "Ch.1.cbz").write_bytes(cbz())
    kav = FakeKavita({4: ROOT, 5: "/kavita/books"}, {"/kavita": str(tmp_path)})
    kav.add_series("Alpha", "Alpha")
    monkeypatch.setattr(suwayomi, "from_config", lambda _cfg: suw)
    monkeypatch.setattr(kavita, "from_config", lambda _cfg: kav)
    return suw, kav


@budget(load="fs")
def test_smoke_reports_what_both_services_answer_and_writes_nothing(services, tmp_path):
    suw, kav = services
    out = "\n".join(smoke.run(base_cfg()))
    assert "suwayomi: 1 manga in the library, 1 sources" in out
    assert '"Re:Zero" (MangaDex (EN)): 2 chapters, 1 downloaded' in out
    assert "  Group_Ch.1_ Start.cbz" in out
    assert 'kavita: 2 libraries: 4 "Library 4", 5 "Library 5"' in out
    assert "kavita: library 4 holds 1 series" in out
    assert f'"Alpha": 1 files, folder {tmp_path / "library" / "Alpha"}' in out
    assert f"{tmp_path / 'library' / 'Alpha' / 'Ch.1.cbz'}" in out
    assert "exists" in out
    assert suw.writes == [], "SPEC 'Services': smoke only reads"
    assert kav.writes == [], "SPEC 'Services': smoke only reads"


@budget(load="fs")
def test_empty_libraries_are_reported_not_a_failure(services):
    suw, kav = services
    suw.manga_rows.clear()
    kav.series_rows.clear()
    out = "\n".join(smoke.run(base_cfg()))
    assert "suwayomi: the library is empty" in out
    assert "kavita: library 4 holds 0 series" in out


@budget(load="fs")
def test_kavita_is_checked_though_suwayomi_failed(services, monkeypatch):
    suw, _ = services

    def down():
        msg = "suwayomi"
        raise Unreachable(msg, "timed out after 60 s")

    monkeypatch.setattr(suw, "library_size", down)
    lines = []
    with pytest.raises(errors.CommandError, match="suwayomi: Unreachable: suwayomi: timed out"):
        lines.extend(smoke.run(base_cfg()))  # the error ends the report: the lines before it are kept
    out = "\n".join(lines)
    assert "suwayomi: FAILED" in out, "SPEC 'Services': both are tried"
    assert "kavita: library 4 holds 1 series" in out, "SPEC 'Services': both are tried"


@budget(load="fs")
@pytest.mark.usefixtures("services")
def test_a_mapped_path_that_does_not_exist_fails_the_check(tmp_path):
    (tmp_path / "library" / "Alpha" / "Ch.1.cbz").unlink()
    lines = []
    with pytest.raises(errors.CommandError, match="1 of 1 mapped paths do not exist"):
        lines.extend(smoke.run(base_cfg()))  # the error ends the report: the lines before it are kept
    assert "MISSING" in "\n".join(lines)


@budget(load="fs")
@pytest.mark.usefixtures("services")
def test_a_library_id_kavita_does_not_have_fails_the_check():
    cfg: config.Config = {**base_cfg(), "kavita": {**base_cfg()["kavita"], "library_id": 9}}
    with pytest.raises(errors.CommandError, match=r"kavita\.library_id 9 is none of Kavita's libraries"):
        list(smoke.run(cfg))


@budget(load="fs")
def test_a_series_without_a_usable_folder_is_reported_not_a_failure(services, tmp_path):
    _, kav = services
    other = tmp_path / "library" / "Other"
    other.mkdir()
    (other / "Ch.2.cbz").write_bytes(cbz(comicinfo="<ComicInfo><Series>Alpha</Series></ComicInfo>"))
    kav.scan_library(4)
    kav.run_scans()
    assert len(kav.series_in_library(4)) == 1, "both folders' files are 1 series"
    assert "no usable folder" in "\n".join(smoke.run(base_cfg()))


@pytest.fixture
def database(tmp_path):
    """Return the arguments naming a database that holds the test settings, which the command reads."""
    return ["--set", f"database.name={pg.current().database(tmp_path.resolve(), built=True)}"]


@budget(load="db")
def test_cli_exit_codes(services, database, capsys, monkeypatch):
    assert cli.main([*database, "smoke"]) == 0
    out = capsys.readouterr().out
    assert "suwayomi: 1 manga in the library, 1 sources" in out, "the command prints what Suwayomi answers"
    assert "kavita: library 4 holds 1 series" in out, "the command prints what Kavita answers"
    monkeypatch.setattr(services[0], "sources", lambda: 1 / 0)
    assert cli.main([*database, "smoke"]) == 1, "SPEC 'CLI': a failed smoke check exits 1"
    failed = capsys.readouterr()
    assert "error: suwayomi: ZeroDivisionError" in failed.err
    assert "kavita: library 4 holds 1 series" in failed.out, "the report is printed before the error ends the command"


@budget(load="db")
def test_cli_refuses_smoke_without_an_api_key(database, capsys):
    assert cli.main([*database, "--set", "kavita.api_key=", "smoke"]) == 4, (
        "SPEC 'Preflight': service settings are hard"
    )
    assert "kavita.api_key is not set" in capsys.readouterr().err


@budget(load="db")
@pytest.mark.usefixtures("services")
def test_smoke_all_checks_metadata_sources_and_skips_missing_claude(tmp_path, database, monkeypatch, capsys):
    monkeypatch.setattr(metadata_sources, "new_sources", fake_sources)
    cfg: config.Config = {
        **base_cfg(),
        "junk": {**base_cfg()["junk"], "claude_path": str(tmp_path / "no-claude")},
    }
    out = "\n".join(smoke.run(cfg, all_checks=True))
    assert "mangabaka: ok" in out
    assert "mangaupdates: ok" in out
    assert "mangadex: ok" in out
    assert "anilist: ok" in out
    assert "claude: skipped" in out
    assert cli.main([*database, "--set", f"junk.claude_path={tmp_path / 'no-claude'}", "smoke", "--all"]) == 0
    assert "mangabaka: ok" in capsys.readouterr().out

    def broken_sources():
        s = fake_sources()
        monkeypatch.setattr(s.mangabaka, "search", lambda _q: (_ for _ in ()).throw(Unreachable("mangabaka")))
        return s

    monkeypatch.setattr(metadata_sources, "new_sources", broken_sources)
    assert cli.main([*database, "--set", f"junk.claude_path={tmp_path / 'no-claude'}", "smoke", "--all"]) == 1
    assert "mangabaka: FAILED" in capsys.readouterr().out


@budget(load="subprocess", seconds=10)
@pytest.mark.usefixtures("services")
def test_smoke_claude_scrubs_pipeline_secrets_from_subprocess_env(tmp_path, monkeypatch):
    """smoke._claude runs claude --version with MANGA_PIPELINE_* secrets scrubbed from env."""
    monkeypatch.setattr(metadata_sources, "new_sources", fake_sources)
    monkeypatch.setenv("MANGA_PIPELINE_KAVITA_API_KEY", "secret-key-123")
    monkeypatch.setenv("MANGA_PIPELINE_JUNK_CLAUDE_TOKEN", "secret-tok-456")
    monkeypatch.setenv("PGPASSWORD", "dummy")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "dummy")
    dump = tmp_path / "env.txt"
    script = tmp_path / "fake_claude.py"
    script.write_text(
        f"import os, pathlib\n"
        f"pathlib.Path({str(dump)!r}).write_text('\\n'.join(sorted(os.environ)))\n"
        f"print('claude 1.0')\n",
        encoding="utf-8",
    )
    if os.name == "nt":
        exe = tmp_path / "fake_claude.cmd"
        exe.write_text(f'@"{sys.executable}" "{script}" %*\n', encoding="utf-8")
    else:
        exe = tmp_path / "fake_claude.sh"
        exe.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{script}" "$@"\n', encoding="utf-8")
        exe.chmod(0o755)
    cfg: config.Config = {**base_cfg(), "junk": {**base_cfg()["junk"], "claude_path": str(exe)}}
    out = "\n".join(smoke.run(cfg, all_checks=True))
    assert "claude: claude 1.0" in out
    seen_vars = set(dump.read_text(encoding="utf-8").splitlines())
    assert "PATH" in seen_vars, "allowlist preserves PATH"
    assert not any(v.startswith("MANGA_PIPELINE_") for v in seen_vars), f"leaked env vars: {seen_vars}"
    assert "PGPASSWORD" not in seen_vars, "non-MANGA_PIPELINE secret PGPASSWORD scrubbed"
    assert "ANTHROPIC_API_KEY" not in seen_vars, "non-MANGA_PIPELINE secret ANTHROPIC_API_KEY scrubbed"
