"""The `smoke` command (SPEC "Services"): check Suwayomi and Kavita with reads only, report what they answer."""

import os
import shutil
import subprocess
from collections.abc import Callable, Iterator
from pathlib import Path

from manga_pipeline import config
from manga_pipeline.clients import kavita, suwayomi
from manga_pipeline.metadata import sources

SHOWN = 3  # chapter names and files reported
CLAUDE_VERSION_TIMEOUT_S = 10
_OS_VARIABLES = ("PATH", "HOME", "LANG", "LC_ALL", "LC_CTYPE")
_WINDOWS_VARIABLES = ("USERPROFILE", "SYSTEMROOT", "TEMP", "TMP", "APPDATA", "LOCALAPPDATA", "COMSPEC", "PATHEXT")


class SmokeError(Exception):
    """A smoke check failed; the entry point exits 1."""


def run(cfg: config.Config, *, all_checks: bool = False) -> Iterator[str]:
    """Check Suwayomi and Kavita (and metadata sources + claude with all_checks=True), yielding each line as known.

    Raises SmokeError naming every problem once every check has run.
    """
    checks: list[tuple[str, Callable[[config.Config], Iterator[str]]]] = [
        ("suwayomi", _suwayomi),
        ("kavita", _kavita),
    ]
    if all_checks:
        clients = sources.new_sources()
        checks.extend(
            [
                ("mangabaka", lambda _cfg, c=clients.mangabaka: _meta_source("mangabaka", c)),
                ("mangaupdates", lambda _cfg, c=clients.mangaupdates: _meta_source("mangaupdates", c)),
                ("mangadex", lambda _cfg, c=clients.mangadex: _meta_source("mangadex", c)),
                ("anilist", lambda _cfg, c=clients.anilist: _meta_source("anilist", c)),
                ("claude", _claude),
            ]
        )
    problems: list[str] = []
    for name, check in checks:
        try:
            yield from check(cfg)
        except Exception as e:  # noqa: BLE001  # the command's edge: whatever stops a check is that check's problem
            problems.append(f"{name}: {type(e).__name__}: {e}")
            yield f"{name}: FAILED: {type(e).__name__}: {e}"
    if problems:
        raise SmokeError("; ".join(problems))


def _meta_source(
    name: str, client: sources.MangaBaka | sources.MangaUpdates | sources.MangaDex | sources.AniList
) -> Iterator[str]:
    hits = client.search("Solo Leveling")
    yield f"{name}: ok ({len(hits)} hit(s))"


def _scrubbed_env() -> dict[str, str]:
    wanted = _OS_VARIABLES + (_WINDOWS_VARIABLES if os.name == "nt" else ())
    return {k: v for k, v in os.environ.items() if k in wanted}


def _claude(cfg: config.Config) -> Iterator[str]:
    configured = cfg["junk"]["claude_path"]
    exe = shutil.which(configured) or (configured if Path(configured).is_file() else None)
    if exe is None:
        yield f"claude: skipped ({configured!r} not installed on this host)"
        return
    done = subprocess.run(
        [str(exe), "--version"],
        capture_output=True,
        text=True,
        timeout=CLAUDE_VERSION_TIMEOUT_S,
        check=False,
        env=_scrubbed_env(),
    )
    if done.returncode != 0:
        msg = f"claude --version exited {done.returncode}: {(done.stderr or done.stdout).strip()}"
        raise RuntimeError(msg)
    yield f"claude: {(done.stdout or done.stderr).strip() or 'ok'}"


def _suwayomi(cfg: config.Config) -> Iterator[str]:
    client = suwayomi.from_config(cfg)
    yield f"suwayomi: {client.library_size()} manga in the library, {len(client.sources())} sources"
    manga = next(client.library_manga(), None)
    if manga is None:
        yield "suwayomi: the library is empty"
        return
    chapters = client.chapters(manga["id"])
    source = (manga["source"] or {}).get("displayName", "source not installed")
    counts = f"{len(chapters)} chapters, {sum(c['isDownloaded'] for c in chapters)} downloaded"
    yield f'suwayomi: manga {manga["id"]} "{manga["title"]}" ({source}): {counts}'
    for chapter in chapters[:SHOWN]:
        yield f"  {suwayomi.chapter_file(chapter['scanlator'], chapter['name'])}"


def _kavita(cfg: config.Config) -> Iterator[str]:
    client = kavita.from_config(cfg)
    libraries = client.libraries()
    listed = ", ".join(f'{library["id"]} "{library["name"]}"' for library in libraries)
    yield f"kavita: {len(libraries)} libraries: {listed}"
    library_id = cfg["kavita"]["library_id"]
    if library_id not in [library["id"] for library in libraries]:
        msg = f"kavita.library_id {library_id} is none of Kavita's libraries"
        raise LookupError(msg)
    series = client.series_in_library(library_id)
    yield f"kavita: library {library_id} holds {len(series)} series"
    if not series:
        return
    first = series[0]
    files = client.series_files(first["id"])
    try:
        folder = client.series_folder(first["id"])
    except kavita.FolderError as e:
        folder = f"no usable folder ({e})"
    yield f'kavita: series {first["id"]} "{first["name"]}": {len(files)} files, folder {folder}'
    for file in files[:SHOWN]:
        yield f"  {file['path']} ({file['bytes']} bytes, {'exists' if file['path'].exists() else 'MISSING'})"
    missing = sum(not file["path"].exists() for file in files)
    if missing:
        msg = f"{missing} of {len(files)} mapped paths do not exist: check paths.kavita_path_map and the share's mount"
        raise FileNotFoundError(msg)
