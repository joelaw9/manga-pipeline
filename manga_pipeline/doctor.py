"""Read-only drift & health check (`state doctor`, SPEC "CLI").

Reads 1 consistent read-only DB snapshot, closes it before any share or service call, then checks:
1. published_file.library_path files of in-scope series (workflow.SCOPE) exist on disk (when paths.library is
   mounted),
2. open chapters at comicinfo or publish with a staged_path have their staged file on disk,
3. retention.protected_paths (open rebuilds, queued restores, pending rewrites) exist on disk,
4. paths.naming_overrides/*.yaml parse cleanly and match at least 1 series.rules_key,
5. linked suwayomi_manga rows and series.kavita_series_id rows still exist in Suwayomi/Kavita (bulk-checked;
   unreachable services yield a warning and are skipped cleanly).
Before printing, any row-backed problem is re-checked in a fresh read-only snapshot so rows deleted or moved during the
scan are not reported.
In checks 1-3 a stored path under no share root is a problem; a share that drops ends checks 1-4 with 1 problem.
"""

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Literal

from manga_pipeline import config, db, errors, retention, volumes, workflow
from manga_pipeline.clients import http
from manga_pipeline.clients import kavita as kavita_client
from manga_pipeline.clients import suwayomi as suwayomi_client
from manga_pipeline.db import sql

type _ProblemKind = Literal["fixed", "library", "staged", "retention", "orphan_override", "suwayomi", "kavita"]


@dataclass(frozen=True)
class _Problem:
    text: str
    kind: _ProblemKind = "fixed"
    id1: int = 0
    id2: int = 0
    key1: str = ""
    key2: str = ""


@dataclass(frozen=True)
class _Snapshot:
    published: list[tuple[int, str]]
    staged: list[tuple[int, str, str]]
    protected: set[str]
    rules_keys: set[str]
    suwayomi_links: list[tuple[int, int, str]]
    kavita_links: list[tuple[int, str, int]]


# Shared SQL predicates for _read_snapshot and _read_fresh (1 source of truth per drift check).
_LIBRARY_FROM = sql.SQL("FROM published_file pf JOIN series s ON s.id = pf.series_id WHERE {scope}").format(
    scope=workflow.SCOPE
)
_STAGED_FROM = sql.SQL(
    "FROM chapter c JOIN series s ON s.id = c.series_id"
    " WHERE c.status <> 'done' AND c.stage IN ('comicinfo', 'publish') AND c.staged_path IS NOT NULL AND {scope}"
).format(scope=workflow.SCOPE)
_KAVITA_WHERE = sql.SQL("kavita_series_id IS NOT NULL AND (kavita_library_id IS NULL OR kavita_library_id = %(lib)s)")


def _read_snapshot(cfg: config.Config) -> _Snapshot:
    library_id = cfg["kavita"]["library_id"]
    scope_params = workflow.scope_params(cfg)
    with db.read_only_snapshot(cfg) as conn:
        published = [
            (int(r[0]), str(r[1]))
            for r in conn.execute(
                sql.SQL("SELECT pf.id, pf.library_path {body} ORDER BY pf.id").format(body=_LIBRARY_FROM),
                scope_params,
            ).fetchall()
        ]
        staged = [
            (int(r[0]), str(r[1]), str(r[2]))
            for r in conn.execute(
                sql.SQL("SELECT c.id, c.stage, c.staged_path {body} ORDER BY c.id").format(body=_STAGED_FROM),
                scope_params,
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
                sql.SQL("SELECT id, name, kavita_series_id FROM series WHERE {where} ORDER BY id").format(
                    where=_KAVITA_WHERE
                ),
                {"lib": library_id},
            ).fetchall()
        ]
    return _Snapshot(published, staged, protected, rules_keys, suwayomi_links, kavita_links)


def _check_stored_paths(
    cfg: config.Config,
    entries: Sequence[tuple[str, str, Callable[[str], _Problem]]],
) -> tuple[list[_Problem], list[str]]:
    problems: list[_Problem] = []
    warnings: list[str] = []
    for stored, warn_label, make_problem in entries:
        if workflow.unusable_here(stored):
            warnings.append(f"warning: skipped Windows-unusable {warn_label}: {stored}")
            continue
        if found := _file_problem(cfg, stored):
            problems.append(make_problem(found))
    return problems, warnings


def _check_library(cfg: config.Config, published: list[tuple[int, str]]) -> tuple[list[_Problem], list[str]]:
    library_root = config.abs_path(cfg["paths"]["library"])
    if not errors.exists(library_root):
        return [_Problem(f"library root {library_root} is missing")], []

    def _entry(fid: int, stored: str) -> tuple[str, str, Callable[[str], _Problem]]:
        def _problem(found: str) -> _Problem:
            return _Problem(f"{found} library file (published_file {fid}): {stored}", "library", fid, 0, stored)

        return stored, f"library path (published_file {fid})", _problem

    return _check_stored_paths(cfg, [_entry(fid, stored) for fid, stored in published])


def _check_staged(cfg: config.Config, staged: list[tuple[int, str, str]]) -> tuple[list[_Problem], list[str]]:
    def _entry(cid: int, stage: str, stored: str) -> tuple[str, str, Callable[[str], _Problem]]:
        def _problem(found: str) -> _Problem:
            return _Problem(
                f"{found} staged file (chapter {cid}, at {stage}): {stored}", "staged", cid, 0, stage, stored
            )

        return stored, f"staged path (chapter {cid})", _problem

    return _check_stored_paths(cfg, [_entry(cid, stage, stored) for cid, stage, stored in staged])


def _check_protected_retention(cfg: config.Config, protected: set[str]) -> tuple[list[_Problem], list[str]]:
    def _entry(stored: str) -> tuple[str, str, Callable[[str], _Problem]]:
        def _problem(found: str) -> _Problem:
            return _Problem(f"{found} protected retention file: {stored}", "retention", 0, 0, stored)

        return stored, "protected retention path", _problem

    return _check_stored_paths(cfg, [_entry(stored) for stored in sorted(protected)])


def _file_problem(cfg: config.Config, stored: str) -> str | None:
    """Return "unmappable" for a stored path under no share root, "missing" for a file not there, else None."""
    try:
        local = config.to_local(cfg, stored)
    except config.PathError:
        return "unmappable"
    return None if errors.exists(local) else "missing"


def _check_share(cfg: config.Config, snap: _Snapshot) -> tuple[list[_Problem], list[str]]:
    """Run the share's checks (library, staged, protected retention, overrides); a share that drops is 1 problem."""
    try:
        with workflow.share_errors():
            lib_problems, lib_warnings = _check_library(cfg, snap.published)
            staged_problems, staged_warnings = _check_staged(cfg, snap.staged)
            ret_problems, ret_warnings = _check_protected_retention(cfg, snap.protected)
            override_problems = _check_overrides(cfg, snap.rules_keys)
    except workflow.Unreachable as e:
        return [_Problem(f"share unreachable: {e.reason}")], []
    return (
        lib_problems + staged_problems + ret_problems + override_problems,
        lib_warnings + staged_warnings + ret_warnings,
    )


def _check_overrides(cfg: config.Config, rules_keys: set[str]) -> list[_Problem]:
    overrides_dir = config.abs_path(cfg["paths"]["naming_overrides"])
    problems: list[_Problem] = []
    for path in sorted(overrides_dir.glob("*.yaml")):
        if not path.is_file():
            continue
        try:
            volumes.override_file(overrides_dir, path.stem)
        except volumes.OverrideError as e:
            problems.append(_Problem(f"bad override file {path.name}: {e}"))
            continue
        if path.stem not in rules_keys:
            problems.append(
                _Problem(
                    f"orphan override file {path.name}: no series has rules_key {path.stem!r}",
                    "orphan_override",
                    0,
                    0,
                    path.stem,
                )
            )
    return problems


def _check_suwayomi(cfg: config.Config, links: list[tuple[int, int, str]]) -> tuple[list[_Problem], list[str]]:
    if not links:
        return [], []
    client = suwayomi_client.from_config(cfg)
    problems: list[_Problem] = []
    try:
        library_ids = {m["id"] for m in client.library_manga()}
        for manga_id, series_id, name in links:
            if manga_id not in library_ids and client.manga(manga_id) is None:
                problems.append(
                    _Problem(
                        f"dead suwayomi_manga {manga_id} on series {series_id} ({name})",
                        "suwayomi",
                        manga_id,
                        series_id,
                    )
                )
    except (http.HttpError, suwayomi_client.GraphQLError) as e:
        problems.append(_Problem(f"suwayomi error: {e}"))
        return problems, []
    except (workflow.Unreachable, http.HttpTimeoutError) as e:
        return problems, [f"warning: suwayomi unreachable, skipped link check: {e}"]
    return problems, []


def _check_kavita(cfg: config.Config, links: list[tuple[int, str, int]]) -> tuple[list[_Problem], list[str]]:
    if not links:
        return [], []
    client = kavita_client.from_config(cfg)
    try:
        kavita_ids = {s["id"] for s in client.series_in_library(cfg["kavita"]["library_id"])}
    except http.HttpError as e:
        return [_Problem(f"kavita error: {e}")], []
    except (workflow.Unreachable, http.HttpTimeoutError) as e:
        if client.refused is not None:
            return [_Problem(f"kavita refused API key: {client.refused}")], []
        return [], [f"warning: kavita unreachable, skipped series check: {e}"]
    problems = [
        _Problem(f"missing Kavita series {kid} on series {sid} ({name})", "kavita", sid, kid)
        for sid, name, kid in links
        if kid not in kavita_ids
    ]
    return problems, []


@dataclass(frozen=True)
class _FreshState:
    library: set[tuple[int, str]]
    staged: set[tuple[int, str, str]]
    protected: set[str]
    rules_keys: set[str]
    suwayomi: set[tuple[int, int]]
    kavita: set[tuple[int, int]]


def _read_fresh(cfg: config.Config, problems: list[_Problem]) -> _FreshState:
    """Re-read only the DB rows referenced by candidate problems in 1 fresh read-only snapshot."""
    lib_ids = [p.id1 for p in problems if p.kind == "library"]
    staged_ids = [p.id1 for p in problems if p.kind == "staged"]
    need_ret = any(p.kind == "retention" for p in problems)
    override_keys = [p.key1 for p in problems if p.kind == "orphan_override"]
    suw_ids = [p.id1 for p in problems if p.kind == "suwayomi"]
    kav_ids = [p.id1 for p in problems if p.kind == "kavita"]
    scope_params = workflow.scope_params(cfg)
    with db.read_only_snapshot(cfg) as conn:
        library: set[tuple[int, str]] = (
            {
                (int(r[0]), str(r[1]))
                for r in conn.execute(
                    sql.SQL("SELECT pf.id, pf.library_path {body} AND pf.id = ANY(%(ids)s)").format(body=_LIBRARY_FROM),
                    {**scope_params, "ids": lib_ids},
                ).fetchall()
            }
            if lib_ids
            else set()
        )
        staged: set[tuple[int, str, str]] = (
            {
                (int(r[0]), str(r[1]), str(r[2]))
                for r in conn.execute(
                    sql.SQL("SELECT c.id, c.stage, c.staged_path {body} AND c.id = ANY(%(ids)s)").format(
                        body=_STAGED_FROM
                    ),
                    {**scope_params, "ids": staged_ids},
                ).fetchall()
            }
            if staged_ids
            else set()
        )
        protected: set[str] = retention.protected_stored(conn) if need_ret else set()
        rules_keys: set[str] = (
            {
                str(r[0])
                for r in conn.execute(
                    "SELECT DISTINCT rules_key FROM series WHERE rules_key = ANY(%s)", (override_keys,)
                ).fetchall()
            }
            if override_keys
            else set()
        )
        suwayomi: set[tuple[int, int]] = (
            {
                (int(r[0]), int(r[1]))
                for r in conn.execute(
                    "SELECT manga_id, series_id FROM suwayomi_manga WHERE manga_id = ANY(%s)", (suw_ids,)
                ).fetchall()
            }
            if suw_ids
            else set()
        )
        kavita: set[tuple[int, int]] = (
            {
                (int(r[0]), int(r[1]))
                for r in conn.execute(
                    sql.SQL("SELECT id, kavita_series_id FROM series WHERE id = ANY(%(ids)s) AND {where}").format(
                        where=_KAVITA_WHERE
                    ),
                    {"ids": kav_ids, "lib": cfg["kavita"]["library_id"]},
                ).fetchall()
            }
            if kav_ids
            else set()
        )
    return _FreshState(library, staged, protected, rules_keys, suwayomi, kavita)


def _still_present(problem: _Problem, fresh: _FreshState) -> bool:
    """Return whether a candidate problem's underlying row still matches in the fresh snapshot."""
    return {
        "fixed": True,
        "library": (problem.id1, problem.key1) in fresh.library,
        "staged": (problem.id1, problem.key1, problem.key2) in fresh.staged,
        "retention": problem.key1 in fresh.protected,
        "orphan_override": problem.key1 not in fresh.rules_keys,
        "suwayomi": (problem.id1, problem.id2) in fresh.suwayomi,
        "kavita": (problem.id1, problem.id2) in fresh.kavita,
    }[problem.kind]


def _verify_problems(cfg: config.Config, problems: list[_Problem]) -> list[str]:
    if not any(p.kind != "fixed" for p in problems):
        return [p.text for p in problems]
    fresh = _read_fresh(cfg, problems)
    return [p.text for p in problems if _still_present(p, fresh)]


def run(cfg: config.Config) -> Iterator[str]:
    """Run every read-only drift check, yielding warnings and problem lines; errors.CommandError on any problem."""
    snap = _read_snapshot(cfg)
    problems, share_warnings = _check_share(cfg, snap)
    suw_problems, suw_warnings = _check_suwayomi(cfg, snap.suwayomi_links)
    kav_problems, kav_warnings = _check_kavita(cfg, snap.kavita_links)
    problems.extend(suw_problems)
    problems.extend(kav_problems)
    confirmed = _verify_problems(cfg, problems)
    yield from (*share_warnings, *suw_warnings, *kav_warnings)
    for problem in confirmed:
        yield f"problem: {problem}"
    if confirmed:
        msg = f"{len(confirmed)} problem(s) found"
        raise errors.CommandError(msg)
    yield "doctor: ok"
