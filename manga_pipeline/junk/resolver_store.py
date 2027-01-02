"""Resolver attempt storage, scope file, and worklist query (SPEC "Junk decisions", The resolver).

Owns:
- `resolver_attempt` reads/writes/clears keyed by `METHOD_VERSION` (near-key matching in Python via
  `images.matches` / `keys.wording_matches` / `marks.same_variant`, never exact `md5(key_value)` SQL joins).
- The `worklist` query over current dossiers (`published_file.junk_dossier`) of confirmed published files
  (`judged_unit.resolution = 'kept'`). Joined files (`junk_dossier IS NULL`) and `kept` rows whose `decision_id`
  was retired or superseded are excluded, except `signature` rows matched by an active own-series `contains junk`
  decision (exact or near signature, such as after `junk no-train`), which rebind to the active decision's
  `decision_id`, `images`, `nature`, and `determiner`.
- Active resolver session environment (`MANGA_JUNK_RESOLVE_ID` + `MANGA_JUNK_RESOLVE_DIR`) and `scope.json`
  atomic read/write (`read_scope` is the single JSON reader for `scope.json`).
"""

import json
import os
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

from manga_pipeline import db, images, workflow
from manga_pipeline.db import sql
from manga_pipeline.junk import decision_store, dossier_store
from manga_pipeline.replies import Json

METHOD_VERSION = 1
OWNER = "junk-resolve"
RESOLVE_ID_VARIABLE = "MANGA_JUNK_RESOLVE_ID"
RESOLVE_DIR_VARIABLE = "MANGA_JUNK_RESOLVE_DIR"
SCOPE_FILE = "scope.json"
ATTEMPT_RESULTS = ("resolved", "no_safe_geometry", "failed")


class ScopeItem(NamedTuple):
    """1 worklist item assigned to a `junk resolve` session (`scope.json`)."""

    id: int
    series_key: str
    key_kind: str
    key_value: str
    decision_id: int | None
    only_file: int | None  # the file holding its mark; None: 2 or more do


class Scope(NamedTuple):
    """Active resolver session scope loaded from `MANGA_JUNK_RESOLVE_DIR/scope.json`."""

    resolve_id: str
    series_keys: tuple[str, ...]
    items: tuple[ScopeItem, ...]


class AttemptRow(NamedTuple):
    """1 row read from `resolver_attempt`."""

    series_key: str
    key_kind: str
    key_value: str
    method_version: int
    result: str
    tried_at: str


class WorklistItem(NamedTuple):
    """1 near-key-grouped worklist entry from current dossiers' `kept` judged units."""

    series_id: int
    series_key: str
    series_name: str
    key_kind: str
    key_value: str
    member_keys: tuple[str, ...]
    nature: str
    determiner: str
    decision_id: int | None
    rule: str | None
    note: str | None
    decision_images: str | None
    file_ids: tuple[int, ...]
    sample_file_id: int
    sample_chapter_id: int | None
    sample_dossier_id: int
    sample_unit_no: int
    unit_count: int
    last_attempt: AttemptRow | None
    attempted_current: bool


def active_resolve(environ: Mapping[str, str] | None = None) -> tuple[str, Path] | None:
    """Return `(resolve_id, resolve_dir)` when inside `junk resolve`, or None when outside.

    Raises `workflow.Refused` if only 1 of the 2 environment variables is set.
    """
    env = os.environ if environ is None else environ
    resolve_id = env.get(RESOLVE_ID_VARIABLE) or ""
    resolve_dir = env.get(RESOLVE_DIR_VARIABLE) or ""
    if not resolve_id and not resolve_dir:
        return None
    if not resolve_id or not resolve_dir:
        msg = f"{RESOLVE_ID_VARIABLE} and {RESOLVE_DIR_VARIABLE} must both be set or both unset"
        raise workflow.Refused(msg)
    return resolve_id, Path(resolve_dir)


def write_scope(
    resolve_dir: Path,
    resolve_id: str,
    series_keys: Sequence[str],
    items: Sequence[ScopeItem],
) -> Path:
    """Atomically write `scope.json` inside `resolve_dir` and return its path."""
    resolve_dir.mkdir(parents=True, exist_ok=True)
    payload: Json = {
        "resolve_id": resolve_id,
        "series_keys": sorted(set(series_keys)),
        "items": [
            {
                "id": it.id,
                "series_key": it.series_key,
                "key_kind": it.key_kind,
                "key_value": it.key_value,
                "decision_id": it.decision_id,
                "only_file": it.only_file,
            }
            for it in items
        ],
    }
    target = resolve_dir / SCOPE_FILE
    part = resolve_dir / f"{SCOPE_FILE}.{uuid.uuid4().hex[:8]}.part"
    part.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    part.replace(target)
    return target


def _parse_scope_item(raw: Json, path: Path) -> ScopeItem:
    if not isinstance(raw, dict):
        msg = f"{path}: scope item must be an object"
        raise workflow.Refused(msg)
    item_id = raw.get("id")
    series_key = raw.get("series_key")
    key_kind = raw.get("key_kind")
    key_value = raw.get("key_value")
    decision_id = raw.get("decision_id")
    only_file = raw.get("only_file")
    if type(item_id) is not int or item_id <= 0:
        msg = f"{path}: scope item id must be a positive int"
        raise workflow.Refused(msg)
    if not isinstance(series_key, str) or not series_key:
        msg = f"{path}: scope item series_key must be a non-empty string"
        raise workflow.Refused(msg)
    if not isinstance(key_kind, str) or key_kind not in dossier_store.KEY_KINDS:
        msg = f"{path}: scope item key_kind invalid: {key_kind!r}"
        raise workflow.Refused(msg)
    if not isinstance(key_value, str):
        msg = f"{path}: scope item key_value must be a string"
        raise workflow.Refused(msg)
    if decision_id is not None and (type(decision_id) is not int or decision_id <= 0):
        msg = f"{path}: scope item decision_id must be a positive int or null"
        raise workflow.Refused(msg)
    if only_file is not None and (type(only_file) is not int or only_file <= 0):
        msg = f"{path}: scope item only_file must be a positive int or null"
        raise workflow.Refused(msg)
    return ScopeItem(item_id, series_key, key_kind, key_value, decision_id, only_file)


def read_scope(resolve_dir: Path) -> Scope:
    """Read and validate `resolve_dir / scope.json`; raises `workflow.Refused` if missing or invalid."""
    path = resolve_dir / SCOPE_FILE
    try:
        raw: Json = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        msg = f"cannot read resolver scope {path}: {e}"
        raise workflow.Refused(msg) from None
    if not isinstance(raw, dict):
        msg = f"{path}: scope must be a JSON object"
        raise workflow.Refused(msg)
    resolve_id = raw.get("resolve_id")
    series_keys = raw.get("series_keys")
    items_raw = raw.get("items")
    if not isinstance(resolve_id, str) or not resolve_id:
        msg = f"{path}: resolve_id must be a non-empty string"
        raise workflow.Refused(msg)
    if not isinstance(series_keys, list) or not all(isinstance(k, str) and bool(k) for k in series_keys):
        msg = f"{path}: series_keys must be a list of non-empty strings"
        raise workflow.Refused(msg)
    if not isinstance(items_raw, list):
        msg = f"{path}: items must be a list"
        raise workflow.Refused(msg)
    parsed_keys = tuple(k for k in series_keys if isinstance(k, str))
    parsed_items = tuple(_parse_scope_item(it, path) for it in items_raw)
    return Scope(resolve_id, parsed_keys, parsed_items)


def check_series_in_scope(series_key: str | None, environ: Mapping[str, str] | None = None) -> tuple[str, Path] | None:
    """When inside `junk resolve`, verify `series_key` belongs to the active session's scope.json."""
    active = active_resolve(environ)
    if active is None:
        return None
    resolve_id, resolve_dir = active
    scope = read_scope(resolve_dir)
    if scope.resolve_id != resolve_id:
        msg = f"resolver scope id mismatch ({scope.resolve_id!r} != {resolve_id!r})"
        raise workflow.Refused(msg)
    if not series_key or series_key not in scope.series_keys:
        msg = f"series {series_key!r} is outside resolver session {resolve_id} scope"
        raise workflow.Refused(msg)
    return resolve_id, resolve_dir


class _RawUnit(NamedTuple):
    series_id: int
    series_key: str
    series_name: str
    file_id: int
    chapter_id: int | None
    dossier_id: int
    unit_no: int
    key_kind: str
    key_value: str
    nature: str
    determiner: str
    decision_id: int | None
    rule: str | None
    note: str | None
    decision_images: str | None


def _cluster_units(units: Sequence[_RawUnit]) -> list[list[_RawUnit]]:
    """Single-link near-key clustering deduplicating exact keys first and preserving first-appearance order."""
    clusters: list[list[_RawUnit]] = []
    cluster_keys: list[set[str]] = []
    exact_to_idx: dict[str, int] = {}
    for u in units:
        if u.key_value in exact_to_idx:
            clusters[exact_to_idx[u.key_value]].append(u)
            continue
        hit_indices = [
            idx
            for idx, keys_set in enumerate(cluster_keys)
            if any(decision_store.keys_match(u.key_kind, k, u.key_value) for k in keys_set)
        ]
        if not hit_indices:
            idx = len(clusters)
            clusters.append([u])
            cluster_keys.append({u.key_value})
            exact_to_idx[u.key_value] = idx
            continue
        first = hit_indices[0]
        clusters[first].append(u)
        cluster_keys[first].add(u.key_value)
        exact_to_idx[u.key_value] = first
        for idx in reversed(hit_indices[1:]):
            merged_units = clusters.pop(idx)
            merged_keys = cluster_keys.pop(idx)
            clusters[first].extend(merged_units)
            cluster_keys[first].update(merged_keys)
            for mk in merged_keys:
                exact_to_idx[mk] = first
        for rem_idx in range(first + 1, len(cluster_keys)):
            for mk in cluster_keys[rem_idx]:
                exact_to_idx[mk] = rem_idx
    return clusters


def _load_kept_units(conn: db.Connection, series_key: str | None) -> list[_RawUnit]:
    where = sql.SQL("pf.state = 'confirmed' AND ju.resolution = 'kept'")
    params: tuple[object, ...] = ()
    if series_key is not None:
        where = sql.SQL("{w} AND ju.series_key = %s").format(w=where)
        params = (series_key,)
    query = sql.SQL(
        """SELECT s.id, ju.series_key, s.name, pf.id, d.chapter_id, d.id, ju.unit_no,
                  ju.key_kind, ju.key_value, ju.nature, ju.determiner,
                  ju.decision_id, dec.id, ju.rule, ju.note, dec.images
           FROM published_file pf
           JOIN series s ON s.id = pf.series_id
           JOIN dossier d ON d.id = pf.junk_dossier
           JOIN judged_unit ju ON ju.dossier_id = d.id
           LEFT JOIN decision dec
             ON dec.id = ju.decision_id AND dec.superseded_by IS NULL AND dec.retired_by IS NULL
           WHERE {where}
             AND (ju.decision_id IS NULL OR dec.id IS NOT NULL OR ju.key_kind = 'signature')
           ORDER BY ju.series_key, ju.key_kind, (dec.id IS NULL), pf.id DESC, ju.unit_no"""
    ).format(where=where)
    kept: list[_RawUnit] = []
    retired: list[_RawUnit] = []
    for r in conn.execute(query, params).fetchall():
        raw_dec_id = None if r[11] is None else int(r[11])
        active_dec_id = None if r[12] is None else int(r[12])
        unit = _RawUnit(
            series_id=int(r[0]),
            series_key=str(r[1]),
            series_name=str(r[2]),
            file_id=int(r[3]),
            chapter_id=None if r[4] is None else int(r[4]),
            dossier_id=int(r[5]),
            unit_no=int(r[6]),
            key_kind=str(r[7]),
            key_value=str(r[8]),
            nature=str(r[9]),
            determiner=str(r[10]),
            decision_id=active_dec_id,
            rule=None if r[13] is None else str(r[13]),
            note=None if r[14] is None else str(r[14]),
            decision_images=None if r[15] is None else str(r[15]),
        )
        if raw_dec_id is not None and active_dec_id is None:
            retired.append(unit)
        else:
            kept.append(unit)
    if not retired:
        return kept
    by_series = decision_store.active_signature_decisions(conn, {u.series_key for u in retired})
    for unit in retired:
        try:
            sig = images.sig_from_str(unit.key_value)
        except ValueError:
            continue
        hit = by_series[unit.series_key].own_sig(sig)
        if hit is not None and hit.row.nature == "contains junk":
            kept.append(
                unit._replace(
                    decision_id=hit.row.id,
                    decision_images=hit.row.images,
                    nature=hit.row.nature,
                    determiner=hit.row.determiner,
                )
            )
    kept.sort(key=lambda u: (u.series_key, u.key_kind, u.decision_id is None, -u.file_id, u.unit_no))
    return kept


def _load_attempts(conn: db.Connection, series_keys: Sequence[str]) -> dict[tuple[str, str], list[AttemptRow]]:
    if not series_keys:
        return {}
    rows = conn.execute(
        """SELECT series_key, key_kind, key_value, method_version, result, tried_at
           FROM resolver_attempt
           WHERE series_key = ANY(%s)
           ORDER BY method_version DESC, tried_at DESC""",
        (list(set(series_keys)),),
    ).fetchall()
    by_bucket: dict[tuple[str, str], list[AttemptRow]] = {}
    for r in rows:
        att = AttemptRow(
            series_key=str(r[0]),
            key_kind=str(r[1]),
            key_value=str(r[2]),
            method_version=int(r[3]),
            result=str(r[4]),
            tried_at=str(r[5]),
        )
        by_bucket.setdefault((att.series_key, att.key_kind), []).append(att)
    return by_bucket


def worklist(
    conn: db.Connection,
    *,
    series_key: str | None = None,
    include_attempted: bool = False,
) -> list[WorklistItem]:
    """Return near-key-grouped worklist items from current dossiers' `kept` judged units.

    Matches `resolver_attempt` rows in Python via `decision_store.keys_match` (never exact `md5` SQL joins) so near
    signatures, similar wordings, and spot template variants share their attempt status.
    """
    raw = _load_kept_units(conn, series_key)
    if not raw:
        return []
    by_series_kind: dict[tuple[str, str], list[_RawUnit]] = {}
    for u in raw:
        by_series_kind.setdefault((u.series_key, u.key_kind), []).append(u)
    attempts = _load_attempts(conn, [k[0] for k in by_series_kind])

    items: list[WorklistItem] = []
    for (skey, kkind), bucket in by_series_kind.items():
        bucket_attempts = attempts.get((skey, kkind), [])
        for group in _cluster_units(bucket):
            member_keys = tuple(dict.fromkeys(u.key_value for u in group))
            matched = [
                att
                for att in bucket_attempts
                if any(decision_store.keys_match(kkind, att.key_value, mk) for mk in member_keys)
            ]
            last_att = matched[0] if matched else None
            attempted_current = any(att.method_version == METHOD_VERSION for att in matched)
            if attempted_current and not include_attempted:
                continue
            head = group[0]
            file_ids = tuple(dict.fromkeys(u.file_id for u in group))
            items.append(
                WorklistItem(
                    series_id=head.series_id,
                    series_key=head.series_key,
                    series_name=head.series_name,
                    key_kind=head.key_kind,
                    key_value=head.key_value,
                    member_keys=member_keys,
                    nature=head.nature,
                    determiner=head.determiner,
                    decision_id=head.decision_id,
                    rule=head.rule,
                    note=head.note,
                    decision_images=head.decision_images,
                    file_ids=file_ids,
                    sample_file_id=head.file_id,
                    sample_chapter_id=head.chapter_id,
                    sample_dossier_id=head.dossier_id,
                    sample_unit_no=head.unit_no,
                    unit_count=len(group),
                    last_attempt=last_att,
                    attempted_current=attempted_current,
                )
            )
    return items


def record_attempt(
    conn: db.Connection,
    series_key: str,
    key_kind: str,
    key_value: str,
    result: str,
) -> None:
    """Upsert a `resolver_attempt` row for `(series_key, key_kind, key_value, METHOD_VERSION)`."""
    if not series_key:
        msg = "resolver_attempt.series_key must be non-empty"
        raise ValueError(msg)
    if key_kind not in dossier_store.KEY_KINDS:
        msg = f"resolver_attempt.key_kind must be one of {dossier_store.KEY_KINDS}, got {key_kind!r}"
        raise ValueError(msg)
    if result not in ATTEMPT_RESULTS:
        msg = f"resolver_attempt.result must be one of {ATTEMPT_RESULTS}, got {result!r}"
        raise ValueError(msg)

    def _write() -> None:
        stamp = db.now(conn)
        conn.execute(
            """INSERT INTO resolver_attempt (series_key, key_kind, key_value, method_version, result, tried_at)
               VALUES (%s, %s, %s, %s, %s, %s)
               ON CONFLICT (series_key, key_kind, md5(key_value), method_version)
               DO UPDATE SET key_value = excluded.key_value, result = excluded.result, tried_at = excluded.tried_at""",
            (series_key, key_kind, key_value, METHOD_VERSION, result, stamp),
        )

    if db.in_transaction(conn):
        _write()
    else:
        with db.transaction(conn):
            _write()


def clear_resolved_for_series(
    conn: db.Connection,
    series_key: str,
    *,
    method_version: int = METHOD_VERSION,
) -> int:
    """Delete `result = 'resolved'` `resolver_attempt` rows for `series_key` at `method_version`."""

    def _delete() -> int:
        cur = conn.execute(
            "DELETE FROM resolver_attempt WHERE series_key = %s AND method_version = %s AND result = 'resolved'",
            (series_key, method_version),
        )
        return max(0, cur.rowcount)

    if db.in_transaction(conn):
        return _delete()
    with db.transaction(conn):
        return _delete()


def clear_attempt(
    conn: db.Connection,
    series_key: str,
    *,
    key_kind: str | None = None,
    key_value: str | None = None,
    method_version: int = METHOD_VERSION,
) -> int:
    """Delete `resolver_attempt` rows matching `series_key` (and optional near-matched `key_value`).

    Returns the number of deleted rows.
    """
    if key_kind is not None and key_kind not in dossier_store.KEY_KINDS:
        msg = f"resolver_attempt.key_kind must be one of {dossier_store.KEY_KINDS}, got {key_kind!r}"
        raise ValueError(msg)

    def _delete() -> int:
        if key_value is None:
            if key_kind is None:
                cur = conn.execute(
                    "DELETE FROM resolver_attempt WHERE series_key = %s AND method_version = %s",
                    (series_key, method_version),
                )
            else:
                cur = conn.execute(
                    "DELETE FROM resolver_attempt WHERE series_key = %s AND key_kind = %s AND method_version = %s",
                    (series_key, key_kind, method_version),
                )
            return max(0, cur.rowcount)
        if key_kind is None:
            rows = conn.execute(
                "SELECT key_kind, key_value FROM resolver_attempt WHERE series_key = %s AND method_version = %s",
                (series_key, method_version),
            ).fetchall()
        else:
            rows = conn.execute(
                """SELECT key_kind, key_value FROM resolver_attempt
                   WHERE series_key = %s AND key_kind = %s AND method_version = %s""",
                (series_key, key_kind, method_version),
            ).fetchall()
        deleted = 0
        for row in rows:
            rk, rv = str(row[0]), str(row[1])
            if rv == key_value or decision_store.keys_match(rk, rv, key_value):
                cur = conn.execute(
                    """DELETE FROM resolver_attempt
                       WHERE series_key = %s AND key_kind = %s
                         AND md5(key_value) = md5(%s) AND method_version = %s""",
                    (series_key, rk, rv, method_version),
                )
                deleted += max(0, cur.rowcount)
        return deleted

    if db.in_transaction(conn):
        return _delete()
    with db.transaction(conn):
        return _delete()
