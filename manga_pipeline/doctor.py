"""Read-only drift & health check (`state doctor`, SPEC "CLI").

Reads 1 consistent read-only DB snapshot, closes it before any share or service call, then checks:
1. published_file.library_path files of in-scope series (workflow.SCOPE) exist on disk (when paths.library is
   mounted),
2. retention.protected_paths (open rebuilds, queued restores, pending rewrites) exist on disk,
3. paths.naming_overrides/*.yaml parse cleanly and match at least 1 series.rules_key,
4. linked suwayomi_manga rows and series.kavita_series_id rows still exist in Suwayomi/Kavita (bulk-checked;
   unreachable services yield a warning and are skipped cleanly).
In checks 1-2 a stored path under no share root is a problem; a share that drops ends checks 1-3 with 1 problem.
"""

from collections.abc import Iterator
from dataclasses import dataclass

from manga_pipeline import config, db, errors, retention, volumes, workflow
from manga_pipeline.clients import http
from manga_pipeline.clients import kavita as kavita_client
from manga_pipeline.clients import suwayomi as suwayomi_client
from manga_pipeline.db import sql


class DoctorError(Exception):
    """`state doctor` found 1 or more drift/health problems (exit 1)."""


@dataclass(frozen=True)
class _Snapshot:
    published: list[tuple[int, str]]
    protected: set[str]
    rules_keys: set[str]
    suwayomi_links: list[tuple[int, int, str]]
    kavita_links: list[tuple[int, str, int]]


def _read_snapshot(cfg: config.Config) -> _Snapshot:
    library_id = cfg["kavita"]["library_id"]
    with db.read_only_snapshot(cfg) as conn:
        published = [
            (int(r[0]), str(r[1]))
            for r in conn.execute(
                sql.SQL("""SELECT pf.id, pf.library_path FROM published_file pf JOIN series s ON s.id = pf.series_id
                    WHERE {scope} ORDER BY pf.id""").format(scope=workflow.SCOPE),
                workflow.scope_params(cfg),
            ).fetchall()
        ]
        protected = retention.protected_stored(conn)
        rules_keys = {
            str(r[0]) for r in conn.execute("SELECT DISTINCT rules_key FROM series WHERE rules_key IS NOT NULL")
        }
        suwayomi_links = [
            (int(r[0]), int(r[1]), str(r[2]))
            for r in conn.execute(
                """SELECT sm.manga_id, sm.series_id, s.name FROM suwayomi_manga sm
                JOIN series s ON s.id = sm.series_id ORDER BY sm.manga_id"""
            ).fetchall()
        ]
        kavita_links = [
            (int(r[0]), str(r[1]), int(r[2]))
            for r in conn.execute(
                """SELECT id, name, kavita_series_id FROM series
                WHERE kavita_series_id IS NOT NULL AND (kavita_library_id IS NULL OR kavita_library_id = %s)
                ORDER BY id""",
                (library_id,),
            ).fetchall()
        ]
    return _Snapshot(published, protected, rules_keys, suwayomi_links, kavita_links)


def _check_library(cfg: config.Config, published: list[tuple[int, str]]) -> tuple[list[str], list[str]]:
    library_root = config.abs_path(cfg["paths"]["library"])
    if not errors.exists(library_root):
        return [f"library root {library_root} is missing"], []
    problems: list[str] = []
    warnings: list[str] = []
    for fid, stored in published:
        if workflow.unusable_here(stored):
            warnings.append(f"warning: skipped Windows-unusable library path (published_file {fid}): {stored}")
            continue
        if found := _file_problem(cfg, stored):
            problems.append(f"{found} library file (published_file {fid}): {stored}")
    return problems, warnings


def _check_protected_retention(cfg: config.Config, protected: set[str]) -> tuple[list[str], list[str]]:
    problems: list[str] = []
    warnings: list[str] = []
    for stored in sorted(protected):
        if workflow.unusable_here(stored):
            warnings.append(f"warning: skipped Windows-unusable protected retention path: {stored}")
            continue
        if found := _file_problem(cfg, stored):
            problems.append(f"{found} protected retention file: {stored}")
    return problems, warnings


def _file_problem(cfg: config.Config, stored: str) -> str | None:
    """Return "unmappable" for a stored path under no share root, "missing" for a file not there, else None."""
    try:
        local = config.to_local(cfg, stored)
    except config.PathError:
        return "unmappable"
    return None if errors.exists(local) else "missing"


def _check_share(cfg: config.Config, snap: _Snapshot) -> tuple[list[str], list[str]]:
    """Run the share's checks (library, protected retention, overrides); a share that drops is 1 problem."""
    try:
        with workflow.share_errors():
            lib_problems, lib_warnings = _check_library(cfg, snap.published)
            ret_problems, ret_warnings = _check_protected_retention(cfg, snap.protected)
            override_problems = _check_overrides(cfg, snap.rules_keys)
    except workflow.Unreachable as e:
        return [f"share unreachable: {e.reason}"], []
    return lib_problems + ret_problems + override_problems, lib_warnings + ret_warnings


def _check_overrides(cfg: config.Config, rules_keys: set[str]) -> list[str]:
    overrides_dir = config.abs_path(cfg["paths"]["naming_overrides"])
    problems: list[str] = []
    for path in sorted(overrides_dir.glob("*.yaml")):
        if not path.is_file():
            continue
        try:
            volumes.override_file(overrides_dir, path.stem)
        except volumes.OverrideError as e:
            problems.append(f"bad override file {path.name}: {e}")
            continue
        if path.stem not in rules_keys:
            problems.append(f"orphan override file {path.name}: no series has rules_key {path.stem!r}")
    return problems


def _check_suwayomi(cfg: config.Config, links: list[tuple[int, int, str]]) -> tuple[list[str], list[str]]:
    if not links:
        return [], []
    client = suwayomi_client.from_config(cfg)
    problems: list[str] = []
    try:
        library_ids = {m["id"] for m in client.library_manga()}
        for manga_id, series_id, name in links:
            if manga_id not in library_ids and client.manga(manga_id) is None:
                problems.append(f"dead suwayomi_manga {manga_id} on series {series_id} ({name})")
    except (http.HttpError, suwayomi_client.GraphQLError) as e:
        problems.append(f"suwayomi error: {e}")
        return problems, []
    except (workflow.Unreachable, http.HttpTimeoutError) as e:
        return problems, [f"warning: suwayomi unreachable, skipped link check: {e}"]
    return problems, []


def _check_kavita(cfg: config.Config, links: list[tuple[int, str, int]]) -> tuple[list[str], list[str]]:
    if not links:
        return [], []
    client = kavita_client.from_config(cfg)
    try:
        kavita_ids = {s["id"] for s in client.series_in_library(cfg["kavita"]["library_id"])}
    except http.HttpError as e:
        return [f"kavita error: {e}"], []
    except (workflow.Unreachable, http.HttpTimeoutError) as e:
        if client.refused is not None:
            return [f"kavita refused API key: {client.refused}"], []
        return [], [f"warning: kavita unreachable, skipped series check: {e}"]
    problems = [
        f"missing Kavita series {kid} on series {sid} ({name})" for sid, name, kid in links if kid not in kavita_ids
    ]
    return problems, []


def run(cfg: config.Config) -> Iterator[str]:
    """Run all read-only drift checks, yielding warnings and problem lines; raises DoctorError if any problem found."""
    snap = _read_snapshot(cfg)
    problems, share_warnings = _check_share(cfg, snap)
    suw_problems, suw_warnings = _check_suwayomi(cfg, snap.suwayomi_links)
    kav_problems, kav_warnings = _check_kavita(cfg, snap.kavita_links)
    problems.extend(suw_problems)
    problems.extend(kav_problems)
    yield from (*share_warnings, *suw_warnings, *kav_warnings)
    for problem in problems:
        yield f"problem: {problem}"
    if problems:
        msg = f"{len(problems)} problem(s) found"
        raise DoctorError(msg)
    yield "doctor: ok"
