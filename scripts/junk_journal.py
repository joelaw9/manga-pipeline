"""Decision journal export and replay over the junk decision store (SPEC "Junk decisions").

Exports active decisions (including `determiner='import'` so human tag/label/`no-train` edits on
converted rows survive export/replay; non-geometry before geometry, with `resolves` serialized by
target key and original `decided_at`), explicit retirements, and optional `decided/` image folders.
Note: in-place `set_tags`/`set_subject_origin` edits preserve `decision.id`, so a
full export (`--since-decision-id 0`) is required to capture them. Replays a journal idempotently
in 3 passes inside 1 transaction: non-geometry decisions, geometry decisions (remapping `resolves`
by target key), and retirements. `import` entries are metadata-only on replay (never passed to
`upsert`).

Usage, from the project root:
    python -m scripts.junk_journal export --out FILE [--config PATH] [--since-decision-id N] [--since-act-id N]
    python -m scripts.junk_journal replay --journal FILE [--config PATH]
"""

import argparse
import json
import shutil
import sys
from collections.abc import Iterable, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple, TypeIs

from manga_pipeline import config, db, images, settings
from manga_pipeline.junk import decision_store

JOURNAL_VERSION = 1
type Json = bool | int | float | str | list["Json"] | dict[str, "Json"] | None

_ACTIVE_SQL = """SELECT id, series_key, nature, determiner, subject, origin, tags, command,
        found_by, resolves, images, decided_at, geometry, learned_on
    FROM decision
    WHERE active AND id > %s AND (%s::text[] IS NULL OR series_key = ANY(%s::text[]))
    ORDER BY (geometry IS NOT NULL), id"""
_RETIRED_SQL = """SELECT id, series_key, retired_by
    FROM decision
    WHERE retired_by IS NOT NULL AND retired_by > %s AND (%s::text[] IS NULL OR series_key = ANY(%s::text[]))
    ORDER BY retired_by, id"""


@dataclass(frozen=True)
class ExportOptions:
    """Filter and image-copy options for `export_journal`."""

    since_decision_id: int = 0
    since_act_id: int = 0
    series_keys: Sequence[str] | None = None
    decided_src: Path | None = None
    decided_dst: Path | None = None


@dataclass(frozen=True)
class ReplayOptions:
    """Replay timestamp, image-copy roots, human-protection, and baseline options for `replay_journal`."""

    at: str | None = None
    decided_src: Path | None = None
    decided_dst: Path | None = None
    overwrite_human: bool = False
    baseline_at: str | None = None
    require_images: bool = False


class SupersededEntry(NamedTuple):
    """1 existing active decision replaced by a replayed journal entry."""

    series_key: str
    key_kind: str
    key_value: str
    old_id: int
    old_nature: str
    new_nature: str


class ReplayReport(NamedTuple):
    """Summary returned by `replay_journal`."""

    applied: int
    updated: int
    retired: int
    skipped: int
    superseded: tuple[SupersededEntry, ...]
    unresolved_resolves: tuple[str, ...]
    unmatched_imports: tuple[str, ...] = ()
    human_protected: tuple[SupersededEntry, ...] = ()
    changed_since: tuple[SupersededEntry, ...] = ()


@dataclass(frozen=True)
class _ResolvesKey:
    series_key: str
    key_kind: str
    key_value: str


@dataclass(frozen=True)
class _DecideEntry:
    series_key: str
    nature: str
    determiner: str
    subject: str | None
    origin: str | None
    tags: tuple[str, ...]
    command: str | None
    found_by: str | None
    geometry: str | None
    keys: tuple[decision_store.KeySpec, ...]
    resolves_key: _ResolvesKey | None
    images: str | None
    decided_at: str | None = None
    learned_on: str | None = None


@dataclass(frozen=True)
class _RetireEntry:
    series_key: str
    keys: tuple[decision_store.KeySpec, ...]


@dataclass
class _ReplayState:
    at: str
    overwrite_human: bool = False
    baseline_at: str | None = None
    act_id: int | None = None
    applied: int = 0
    updated: int = 0
    retired: int = 0
    skipped: int = 0
    superseded: list[SupersededEntry] = field(default_factory=list)
    unresolved: list[str] = field(default_factory=list)
    unmatched_imports: list[str] = field(default_factory=list)
    human_protected: list[SupersededEntry] = field(default_factory=list)
    changed_since: list[SupersededEntry] = field(default_factory=list)
    copied_images: set[str] = field(default_factory=set)

    def ensure_act(self, conn: db.Connection) -> int:
        if self.act_id is None:
            self.act_id = decision_store.new_act(conn, "junk journal replay", self.at)
        return self.act_id


def _is_dict(v: object) -> TypeIs[dict[object, object]]:
    return isinstance(v, dict)


def _is_list(v: object) -> TypeIs[list[object]]:
    return isinstance(v, list)


def _primary_unit_key(keys: Sequence[decision_store.KeySpec]) -> decision_store.KeySpec | None:
    sigs = [k for k in keys if k.key_kind == "signature"]
    if sigs:
        return min(sigs, key=lambda k: k.key_value)
    tpls = [k for k in keys if k.key_kind == "template"]
    if tpls:
        return min(tpls, key=lambda k: k.key_value)
    return None


def _check_images_folder(folder: str, label: str) -> str:
    if folder in ("", ".", "..") or "/" in folder or "\\" in folder or Path(folder).name != folder:
        msg = f"{label}: invalid images folder name {folder!r}"
        raise ValueError(msg)
    return folder


def _verify_folder_bytes(src: Path, dst: Path, folder: str) -> None:
    src_files = sorted(p for p in src.rglob("*") if p.is_file())
    for sf in src_files:
        rel = sf.relative_to(src)
        df = dst / rel
        if not df.is_file():
            msg = f"existing decided folder {folder!r} is missing file {rel.as_posix()} at {dst}"
            raise RuntimeError(msg)
        if sf.read_bytes() != df.read_bytes():
            msg = (
                f"existing decided folder {folder!r} differs byte-for-byte on {rel.as_posix()} between {src} and {dst}"
            )
            raise RuntimeError(msg)


def verify_image_folders(
    decided_src: Path,
    decided_dst: Path | None,
    folders: Iterable[str],
    *,
    require_src: bool = True,
) -> None:
    """Validate that image folders exist under `decided_src` and match bytes if already at `decided_dst`."""
    for folder in sorted(set(folders)):
        _check_images_folder(folder, "images")
        src = decided_src / folder
        if not src.is_dir():
            if require_src:
                msg = f"missing decided image folder {folder!r} under {decided_src}"
                raise RuntimeError(msg)
            continue
        if decided_dst is not None:
            dst = decided_dst / folder
            if dst.exists():
                if not dst.is_dir():
                    msg = f"existing decided path {dst} is not a directory"
                    raise RuntimeError(msg)
                _verify_folder_bytes(src, dst, folder)


def _copy_image_folder(src_root: Path | None, dst_root: Path | None, folder: str | None) -> None:
    if src_root is None or dst_root is None or not folder:
        return
    _check_images_folder(folder, "images")
    src = src_root / folder
    dst = dst_root / folder
    if not src.is_dir():
        return
    if dst.exists():
        if not dst.is_dir():
            msg = f"existing decided path {dst} is not a directory"
            raise RuntimeError(msg)
        _verify_folder_bytes(src, dst, folder)
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.parent / f"{dst.name}.part"
    if part.exists():
        shutil.rmtree(part)
    try:
        shutil.copytree(src, part)
        part.replace(dst)
    except BaseException:
        if part.exists():
            shutil.rmtree(part, ignore_errors=True)
        raise


def _key_to_json(k: decision_store.KeySpec) -> dict[str, Json]:
    return {"key_kind": k.key_kind, "key_value": k.key_value, "unit_height": k.unit_height}


def _resolves_key_json(conn: db.Connection, target_id: int | None) -> dict[str, Json] | None:
    if target_id is None:
        return None
    target = decision_store.get(conn, target_id)
    if target is None:
        return None
    pk = _primary_unit_key(decision_store.keys_of(conn, target_id))
    if pk is None:
        return None
    return {"series_key": target.series_key, "key_kind": pk.key_kind, "key_value": pk.key_value}


def _has_unsignable_sig(keys: Sequence[decision_store.KeySpec]) -> bool:
    return any(k.key_kind == "signature" and images.unsignable(images.sig_from_str(k.key_value)) for k in keys)


def export_journal(conn: db.Connection, opts: ExportOptions | None = None) -> dict[str, Json]:
    """Export active decisions (non-geometry first) and explicit retirements as a replayable journal."""
    eff = opts or ExportOptions()
    if eff.series_keys is not None and not eff.series_keys:
        return {"version": JOURNAL_VERSION, "exported_at": db.now(conn), "entries": []}
    exported_at = db.now(conn)
    entries: list[Json] = []
    series_list = None if eff.series_keys is None else list(eff.series_keys)

    active_rows = conn.execute(_ACTIVE_SQL, (eff.since_decision_id, series_list, series_list)).fetchall()
    for r in active_rows:
        did = int(r["id"])
        keys = decision_store.keys_of(conn, did)
        if not keys or _has_unsignable_sig(keys):
            continue
        raw_geom = r["geometry"]
        geom_obj: Json = None
        if raw_geom is not None:
            parsed: Json = json.loads(str(raw_geom))
            geom_obj = parsed
        images_dir = None if r["images"] is None else str(r["images"])
        _copy_image_folder(eff.decided_src, eff.decided_dst, images_dir)
        entries.append(
            {
                "op": "decide",
                "series_key": str(r["series_key"]),
                "nature": str(r["nature"]),
                "determiner": str(r["determiner"]),
                "subject": None if r["subject"] is None else str(r["subject"]),
                "origin": None if r["origin"] is None else str(r["origin"]),
                "tags": list[Json](r["tags"]),
                "command": None if r["command"] is None else str(r["command"]),
                "found_by": None if r["found_by"] is None else str(r["found_by"]),
                "geometry": geom_obj,
                "learned_on": None if r["learned_on"] is None else str(r["learned_on"]),
                "keys": [_key_to_json(k) for k in keys],
                "resolves_key": _resolves_key_json(conn, None if r["resolves"] is None else int(r["resolves"])),
                "images": images_dir,
                "decided_at": str(r["decided_at"]),
            }
        )

    seen_retired: set[tuple[str, str, str]] = set()
    for r in conn.execute(_RETIRED_SQL, (eff.since_act_id, series_list, series_list)).fetchall():
        did = int(r["id"])
        sk = str(r["series_key"])
        keys = decision_store.keys_of(conn, did)
        pk = _primary_unit_key(keys)
        if pk is None or _has_unsignable_sig((pk,)):
            continue
        ident = (sk, pk.key_kind, pk.key_value)
        if ident in seen_retired:
            continue
        if decision_store.active_on(conn, sk, pk.key_kind, pk.key_value) is not None:
            continue
        seen_retired.add(ident)
        entries.append({"op": "retire", "series_key": sk, "keys": [_key_to_json(pk)]})

    return {"version": JOURNAL_VERSION, "exported_at": exported_at, "entries": entries}


def _opt_str(value: object, label: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        msg = f"{label}: expected string or null"
        raise ValueError(msg)
    return value


def _req_str(value: object, label: str) -> str:
    if not isinstance(value, str) or not value:
        msg = f"{label}: expected non-empty string"
        raise ValueError(msg)
    return value


def _parse_keys(raw: object, label: str) -> tuple[decision_store.KeySpec, ...]:
    if not _is_list(raw) or not raw:
        msg = f"{label}: expected non-empty list of key objects"
        raise ValueError(msg)
    out: list[decision_store.KeySpec] = []
    for i, item in enumerate(raw):
        if not _is_dict(item):
            msg = f"{label}[{i}]: expected object"
            raise ValueError(msg)
        kind = _req_str(item.get("key_kind"), f"{label}[{i}].key_kind")
        if kind not in decision_store.KEY_KINDS:
            msg = f"{label}[{i}].key_kind: invalid {kind!r}"
            raise ValueError(msg)
        val = _req_str(item.get("key_value"), f"{label}[{i}].key_value")
        uh = item.get("unit_height")
        if uh is not None and (type(uh) is not int or uh <= 0):
            msg = f"{label}[{i}].unit_height: expected positive int or null"
            raise ValueError(msg)
        out.append(decision_store.KeySpec(kind, val, uh))
    return tuple(out)


def _parse_resolves_key(raw: object, label: str) -> _ResolvesKey | None:
    if raw is None:
        return None
    if not _is_dict(raw):
        msg = f"{label}: expected object or null"
        raise ValueError(msg)
    sk = _req_str(raw.get("series_key"), f"{label}.series_key")
    kk = _req_str(raw.get("key_kind"), f"{label}.key_kind")
    if kk not in ("signature", "template"):
        msg = f"{label}.key_kind: expected signature or template, got {kk!r}"
        raise ValueError(msg)
    kv = _req_str(raw.get("key_value"), f"{label}.key_value")
    return _ResolvesKey(sk, kk, kv)


def _parse_decide_entry(raw: dict[object, object], idx: int) -> _DecideEntry:
    label = f"entries[{idx}]"
    sk = _req_str(raw.get("series_key"), f"{label}.series_key")
    nature = _req_str(raw.get("nature"), f"{label}.nature")
    if nature not in decision_store.NATURES:
        msg = f"{label}.nature: invalid {nature!r}"
        raise ValueError(msg)
    determiner = _req_str(raw.get("determiner"), f"{label}.determiner")
    if determiner not in decision_store.DECIDERS:
        msg = f"{label}.determiner: invalid {determiner!r}"
        raise ValueError(msg)
    subject = _opt_str(raw.get("subject"), f"{label}.subject")
    if subject is not None and subject not in decision_store.SUBJECTS:
        msg = f"{label}.subject: invalid {subject!r}"
        raise ValueError(msg)
    origin = _opt_str(raw.get("origin"), f"{label}.origin")
    if origin is not None and origin not in decision_store.ORIGINS:
        msg = f"{label}.origin: invalid {origin!r}"
        raise ValueError(msg)
    raw_tags = raw.get("tags", [])
    if not _is_list(raw_tags) or not all(isinstance(t, str) for t in raw_tags):
        msg = f"{label}.tags: expected list of strings"
        raise ValueError(msg)
    tag_set = {str(t) for t in raw_tags}
    unknown = sorted(tag_set - set(decision_store.TAGS))
    if unknown:
        msg = f"{label}.tags: unknown tag(s) {unknown}"
        raise ValueError(msg)
    tags = tuple(t for t in decision_store.TAGS if t in tag_set)
    raw_geom = raw.get("geometry")
    if raw_geom is not None and not _is_dict(raw_geom):
        msg = f"{label}.geometry: expected JSON object or null"
        raise ValueError(msg)
    geometry = None if raw_geom is None else json.dumps(raw_geom, sort_keys=True)
    found_by = _opt_str(raw.get("found_by"), f"{label}.found_by")
    if found_by is not None and found_by not in decision_store.FOUND_BY:
        msg = f"{label}.found_by: invalid {found_by!r}"
        raise ValueError(msg)
    images_dir = _opt_str(raw.get("images"), f"{label}.images")
    if images_dir is not None:
        _check_images_folder(images_dir, f"{label}.images")
    return _DecideEntry(
        series_key=sk,
        nature=nature,
        determiner=determiner,
        subject=subject,
        origin=origin,
        tags=tags,
        command=_opt_str(raw.get("command"), f"{label}.command"),
        found_by=found_by,
        geometry=geometry,
        keys=_parse_keys(raw.get("keys"), f"{label}.keys"),
        resolves_key=_parse_resolves_key(raw.get("resolves_key"), f"{label}.resolves_key"),
        images=images_dir,
        decided_at=_opt_str(raw.get("decided_at"), f"{label}.decided_at"),
        learned_on=_opt_str(raw.get("learned_on"), f"{label}.learned_on"),
    )


def _parse_journal(raw: object) -> tuple[list[_DecideEntry], list[_RetireEntry]]:
    if not _is_dict(raw):
        msg = "journal must be a JSON object"
        raise ValueError(msg)
    if raw.get("version") != JOURNAL_VERSION:
        msg = f"unsupported journal version: {raw.get('version')!r} (expected {JOURNAL_VERSION})"
        raise ValueError(msg)
    raw_entries = raw.get("entries")
    if not _is_list(raw_entries):
        msg = "journal.entries must be a list"
        raise ValueError(msg)
    decides: list[_DecideEntry] = []
    retires: list[_RetireEntry] = []
    for i, item in enumerate(raw_entries):
        if not _is_dict(item):
            msg = f"entries[{i}]: expected object"
            raise ValueError(msg)
        op = item.get("op")
        if op == "decide":
            decides.append(_parse_decide_entry(item, i))
        elif op == "retire":
            sk = _req_str(item.get("series_key"), f"entries[{i}].series_key")
            keys = _parse_keys(item.get("keys"), f"entries[{i}].keys")
            retires.append(_RetireEntry(series_key=sk, keys=keys))
        else:
            msg = f"entries[{i}].op: expected 'decide' or 'retire', got {op!r}"
            raise ValueError(msg)
    return decides, retires


def _norm_geom(raw: str | None) -> Json:
    if raw is None:
        return None
    loaded: Json = json.loads(raw)
    return loaded


def _keys_signature(keys: Sequence[decision_store.KeySpec]) -> tuple[tuple[str, str, int | None], ...]:
    return tuple(sorted((k.key_kind, k.key_value, k.unit_height) for k in keys))


def _update_in_place(
    conn: db.Connection,
    state: _ReplayState,
    existing: decision_store.DecisionRow,
    entry: _DecideEntry,
) -> None:
    target_id = existing.id
    want_nt = decision_store.NO_TRAIN in entry.tags
    have_nt = decision_store.NO_TRAIN in existing.tags
    if want_nt != have_nt:
        act_id = state.ensure_act(conn)
        target_id = decision_store.set_no_train(conn, target_id, on=want_nt, act_id=act_id)
    if (existing.subject, existing.origin) != (entry.subject, entry.origin):
        decision_store.set_subject_origin(conn, target_id, entry.subject, entry.origin)
    cur_tags = decision_store.get(conn, target_id)
    if cur_tags is not None and cur_tags.tags != entry.tags:
        decision_store.set_tags(conn, target_id, entry.tags)
    state.updated += 1
    if entry.images:
        state.copied_images.add(entry.images)


def _reconcile_written_tags(
    conn: db.Connection,
    new_id: int,
    entry: _DecideEntry,
    act_id: int,
) -> None:
    """Undo `_inherited_tags` additions when a journal entry explicitly clears `no-train` or `reviewed`."""
    written = decision_store.get(conn, new_id)
    if written is None or written.tags == entry.tags:
        return
    cur_id = new_id
    if (
        (decision_store.NO_TRAIN in written.tags) != (decision_store.NO_TRAIN in entry.tags)
        and written.determiner != decision_store.ML
        and written.found_by != "search"
    ):
        cur_id = decision_store.set_no_train(conn, cur_id, on=decision_store.NO_TRAIN in entry.tags, act_id=act_id)
        written = decision_store.get(conn, cur_id)
        if written is None:
            return
    if written.tags != entry.tags and (decision_store.NO_TRAIN in written.tags) == (
        decision_store.NO_TRAIN in entry.tags
    ):
        decision_store.set_tags(conn, cur_id, entry.tags)


def _record_superseded(
    conn: db.Connection,
    state: _ReplayState,
    sup_ids: Sequence[int],
    new_nature: str,
) -> None:
    for old_id in sup_ids:
        old = decision_store.get(conn, old_id)
        if old is None:
            continue
        pk = _primary_unit_key(decision_store.keys_of(conn, old_id))
        kk, kv = (pk.key_kind, pk.key_value) if pk is not None else ("", "")
        state.superseded.append(SupersededEntry(old.series_key, kk, kv, old.id, old.nature, new_nature))


def _matches_entry_identically(
    conn: db.Connection,
    existing: decision_store.DecisionRow,
    entry: _DecideEntry,
    resolves_id: int | None,
) -> bool:
    existing_keys = decision_store.keys_of(conn, existing.id)
    return (
        existing.nature == entry.nature
        and existing.determiner == entry.determiner
        and existing.found_by == entry.found_by
        and _norm_geom(existing.geometry) == _norm_geom(entry.geometry)
        and _keys_signature(existing_keys) == _keys_signature(entry.keys)
        and existing.resolves == resolves_id
        and entry.learned_on in (None, existing.learned_on)
        and (existing.subject, existing.origin, existing.tags) == (entry.subject, entry.origin, entry.tags)
        and existing.images == entry.images
        and (entry.decided_at is None or existing.decided_at == entry.decided_at)
    )


def _active_unit_matches(
    conn: db.Connection, entry: _DecideEntry
) -> list[tuple[decision_store.DecisionRow, decision_store.KeySpec]]:
    seen: set[int] = set()
    matches: list[tuple[decision_store.DecisionRow, decision_store.KeySpec]] = []
    for k in entry.keys:
        if k.key_kind not in ("signature", "template"):
            continue
        hit = decision_store.active_on(conn, entry.series_key, k.key_kind, k.key_value)
        if hit is not None and hit.id not in seen:
            seen.add(hit.id)
            matches.append((hit, k))
    return matches


def _try_in_place_update(
    conn: db.Connection,
    state: _ReplayState,
    existing: decision_store.DecisionRow,
    entry: _DecideEntry,
    resolves_id: int | None,
) -> bool:
    existing_keys = decision_store.keys_of(conn, existing.id)
    same_struct = (
        existing.nature == entry.nature
        and existing.determiner == entry.determiner
        and existing.found_by == entry.found_by
        and _norm_geom(existing.geometry) == _norm_geom(entry.geometry)
        and _keys_signature(existing_keys) == _keys_signature(entry.keys)
        and existing.resolves == resolves_id
        and entry.learned_on in (None, existing.learned_on)
    )
    if not same_struct:
        return False
    if (existing.subject, existing.origin, existing.tags) == (entry.subject, entry.origin, entry.tags):
        state.skipped += 1
        if entry.images and existing.images == entry.images:
            state.copied_images.add(entry.images)
        return True
    can_toggle_nt = (decision_store.NO_TRAIN in existing.tags) == (decision_store.NO_TRAIN in entry.tags) or (
        existing.determiner != decision_store.ML and existing.found_by != "search"
    )
    if can_toggle_nt:
        _update_in_place(conn, state, existing, entry)
        return True
    return False


def _resolve_target_id(
    conn: db.Connection, state: _ReplayState, entry: _DecideEntry, pk: decision_store.KeySpec
) -> int | None:
    if entry.resolves_key is None:
        return None
    rk = entry.resolves_key
    hit = decision_store.active_on(conn, rk.series_key, rk.key_kind, rk.key_value)
    if hit is None:
        state.unresolved.append(f"{entry.series_key}/{pk.key_kind} -> {rk.series_key}/{rk.key_kind}:{rk.key_value}")
        return None
    return hit.id


def _check_pre_replay_guards(
    conn: db.Connection,
    state: _ReplayState,
    entry: _DecideEntry,
    resolves_id: int | None,
) -> bool:
    """Record `changed_since` / `human_protected`; return True when the entry must be skipped.

    Crash-recovery invariant: identical pre-replay rows fall through to `_try_in_place_update`, which re-adds
    `entry.images` to `state.copied_images` so a rerun after DB commit finishes copying missing folders.
    """
    matched = _active_unit_matches(conn, entry)
    if state.baseline_at is not None:
        for row, k in matched:
            if row.decided_at >= state.baseline_at and not _matches_entry_identically(conn, row, entry, resolves_id):
                state.changed_since.append(
                    SupersededEntry(row.series_key, k.key_kind, k.key_value, row.id, row.nature, entry.nature)
                )
    if not state.overwrite_human and entry.determiner != "human":
        humans = [(row, k) for row, k in matched if row.determiner == "human"]
        if humans:
            state.human_protected.extend(
                SupersededEntry(row.series_key, k.key_kind, k.key_value, row.id, row.nature, entry.nature)
                for row, k in humans
            )
            state.skipped += 1
            return True
    return False


def _apply_one_decide(
    conn: db.Connection,
    state: _ReplayState,
    entry: _DecideEntry,
) -> None:
    pk = _primary_unit_key(entry.keys)
    if pk is None:
        msg = f"journal decide entry in {entry.series_key!r} has no signature or template key"
        raise ValueError(msg)
    if _has_unsignable_sig(entry.keys):
        state.skipped += 1
        return
    resolves_id = _resolve_target_id(conn, state, entry, pk)
    if _check_pre_replay_guards(conn, state, entry, resolves_id):
        return
    existing = decision_store.active_on(conn, entry.series_key, pk.key_kind, pk.key_value)
    if existing is not None and _try_in_place_update(conn, state, existing, entry, resolves_id):
        return

    if entry.determiner == "import":
        state.skipped += 1
        state.unmatched_imports.append(f"{entry.series_key}/{pk.key_kind}:{pk.key_value}")
        return

    act_id = state.ensure_act(conn)
    write = decision_store.DecisionWrite(
        series_key=entry.series_key,
        nature=entry.nature,
        determiner=entry.determiner,
        decided_at=entry.decided_at if entry.decided_at is not None else state.at,
        keys=entry.keys,
        subject=entry.subject,
        origin=entry.origin,
        tags=entry.tags,
        command=entry.command,
        found_by=entry.found_by,
        resolves=resolves_id,
        images=entry.images,
        geometry=entry.geometry,
        learned_on=entry.learned_on,
    )
    res = decision_store.upsert(conn, write, act_id=act_id, supersede=True)
    if res.decision_id is None:
        state.skipped += 1
        return
    _reconcile_written_tags(conn, res.decision_id, entry, act_id)
    _record_superseded(conn, state, res.superseded_ids, entry.nature)
    state.applied += 1
    if entry.images:
        state.copied_images.add(entry.images)


def replay_journal(
    conn: db.Connection,
    journal: object,
    *,
    decided_src: Path | None = None,
    decided_dst: Path | None = None,
    options: ReplayOptions | None = None,
) -> ReplayReport:
    """Replay a validated journal in 3 passes inside 1 transaction: non-geometry, geometry, retirements."""
    eff = options or ReplayOptions()
    src_root = eff.decided_src if eff.decided_src is not None else decided_src
    dst_root = eff.decided_dst if eff.decided_dst is not None else decided_dst
    decides, retires = _parse_journal(journal)
    if (
        eff.require_images
        and src_root is None
        and any(e.images is not None and not _has_unsignable_sig(e.keys) for e in decides)
    ):
        msg = "require_images=True requires decided_src when journal decide entries carry images"
        raise ValueError(msg)
    if src_root is not None:
        verify_image_folders(
            src_root,
            dst_root,
            [e.images for e in decides if e.images is not None and not _has_unsignable_sig(e.keys)],
            require_src=eff.require_images,
        )
    non_geom = [e for e in decides if e.geometry is None]
    geom = [e for e in decides if e.geometry is not None]
    with db.transaction(conn):
        eff_at = eff.at if eff.at is not None else db.now(conn)
        state = _ReplayState(at=eff_at, overwrite_human=eff.overwrite_human, baseline_at=eff.baseline_at)
        for entry in non_geom:
            _apply_one_decide(conn, state, entry)
        for entry in geom:
            _apply_one_decide(conn, state, entry)
        for ret in retires:
            pk = _primary_unit_key(ret.keys)
            if pk is None:
                continue
            if _has_unsignable_sig(ret.keys):
                state.skipped += 1
                continue
            active = decision_store.active_on(conn, ret.series_key, pk.key_kind, pk.key_value)
            if active is None:
                state.skipped += 1
                continue
            act_id = state.ensure_act(conn)
            decision_store.retire(conn, [active.id], act_id)
            state.retired += 1
    for folder in sorted(state.copied_images):
        _copy_image_folder(src_root, dst_root, folder)
    return ReplayReport(
        applied=state.applied,
        updated=state.updated,
        retired=state.retired,
        skipped=state.skipped,
        superseded=tuple(state.superseded),
        unresolved_resolves=tuple(state.unresolved),
        unmatched_imports=tuple(state.unmatched_imports),
        human_protected=tuple(state.human_protected),
        changed_since=tuple(state.changed_since),
    )


def filter_delta(
    journal: Mapping[str, Json],
    *,
    since_decided_at: str,
    baseline_at: str,
) -> dict[str, Json]:
    """Return a version-1 delta journal containing only `decide` entries with `decided_at >= since_decided_at`.

    `retire` and metadata-only `import` entries are excluded because they carry no `decided_at` cutoff; the CLI reports
    how many non-`decide` entries were excluded so operators know to re-apply any post-baseline retirements manually.
    """
    if journal.get("version") != JOURNAL_VERSION:
        msg = f"unsupported journal version: {journal.get('version')!r} (expected {JOURNAL_VERSION})"
        raise ValueError(msg)
    raw_entries = journal.get("entries")
    if not isinstance(raw_entries, list):
        msg = "journal.entries must be a list"
        raise ValueError(msg)
    kept: list[Json] = [
        item
        for item in raw_entries
        if isinstance(item, dict)
        and item.get("op") == "decide"
        and isinstance(dec_at := item.get("decided_at"), str)
        and dec_at >= since_decided_at
    ]
    return {
        "version": JOURNAL_VERSION,
        "exported_at": journal.get("exported_at"),
        "baseline_at": baseline_at,
        "since_decided_at": since_decided_at,
        "entries": kept,
    }


def write_journal(path: Path, data: Mapping[str, Json]) -> None:
    """Write a journal JSON file atomically via `<name>.part` + replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    try:
        part.write_bytes((json.dumps(data, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
        part.replace(path)
    except BaseException:
        part.unlink(missing_ok=True)
        raise


def read_journal(path: Path) -> dict[str, Json]:
    """Read a journal JSON file and verify its top-level object shape."""
    raw: Json = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        msg = f"{path}: expected JSON object"
        raise ValueError(msg)
    return raw


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for exporting or replaying a decision journal."""
    parser = argparse.ArgumentParser(description="Export or replay a junk decision journal.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    exp = sub.add_parser("export", help="export active decisions and retirements to JSON")
    exp.add_argument("--config", help="config file (default: config.yaml)")
    exp.add_argument("--out", type=Path, required=True, help="output journal JSON path")
    exp.add_argument(
        "--since-decision-id",
        type=int,
        default=0,
        help="only export decisions with id > N (0 captures in-place tag/label edits too)",
    )
    exp.add_argument("--since-act-id", type=int, default=0)
    exp.add_argument("--series", action="append", default=None, help="limit to rules_key (repeatable)")
    exp.add_argument("--decided-src", type=Path, default=None)
    exp.add_argument("--decided-dst", type=Path, default=None)

    rep = sub.add_parser("replay", help="replay a journal JSON into the configured database")
    rep.add_argument("--config", help="config file (default: config.yaml)")
    rep.add_argument("--journal", type=Path, required=True, help="input journal JSON path")
    rep.add_argument("--decided-src", type=Path, default=None)
    rep.add_argument("--decided-dst", type=Path, default=None)

    dlt = sub.add_parser("delta", help="filter a full journal to decide entries since a timestamp")
    dlt.add_argument("--in", dest="in_path", type=Path, required=True, help="input journal JSON path")
    dlt.add_argument("--out", type=Path, required=True, help="output delta journal JSON path")
    dlt.add_argument("--since-decided-at", required=True, help="keep decide entries with decided_at >= ISO")
    dlt.add_argument("--baseline-at", required=True, help="baseline timestamp embedded for cutover changed_since")
    args = parser.parse_args(argv)

    if args.cmd == "delta":
        source_journal = read_journal(args.in_path)
        src_entries = source_journal.get("entries")
        non_decide = (
            sum(1 for item in src_entries if isinstance(item, dict) and item.get("op") != "decide")
            if isinstance(src_entries, list)
            else 0
        )
        delta_data = filter_delta(
            source_journal,
            since_decided_at=args.since_decided_at,
            baseline_at=args.baseline_at,
        )
        write_journal(args.out, delta_data)
        entries = delta_data["entries"]
        count = len(entries) if isinstance(entries, list) else 0
        sys.stdout.write(f"Wrote {count} delta journal entries -> {args.out}\n")
        if non_decide:
            sys.stderr.write(f"Note: excluded {non_decide} non-decide journal entry/entries from delta\n")
        return 0

    cfg = settings.load(config.load_machine(args.config))
    if args.cmd == "export":
        with db.read_only_snapshot(cfg) as conn:
            data = export_journal(
                conn,
                ExportOptions(
                    since_decision_id=args.since_decision_id,
                    since_act_id=args.since_act_id,
                    series_keys=args.series,
                    decided_src=args.decided_src,
                    decided_dst=args.decided_dst,
                ),
            )
        write_journal(args.out, data)
        entries = data["entries"]
        count = len(entries) if isinstance(entries, list) else 0
        sys.stdout.write(f"Exported {count} journal entries -> {args.out}\n")
        return 0

    journal = read_journal(args.journal)
    with closing(db.connect(cfg)) as conn:
        report = replay_journal(conn, journal, decided_src=args.decided_src, decided_dst=args.decided_dst)
    sys.stdout.write(
        f"Replayed journal: applied={report.applied} updated={report.updated} "
        f"retired={report.retired} skipped={report.skipped} "
        f"superseded={len(report.superseded)} unresolved_resolves={len(report.unresolved_resolves)} "
        f"unmatched_imports={len(report.unmatched_imports)}\n"
    )
    for sup in report.superseded:
        sys.stdout.write(
            f"  superseded {sup.series_key} {sup.key_kind}={sup.key_value}: "
            f"id={sup.old_id} {sup.old_nature} -> {sup.new_nature}\n"
        )
    for imp in report.unmatched_imports:
        sys.stdout.write(f"  unmatched import: {imp}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
