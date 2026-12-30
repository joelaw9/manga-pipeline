"""Published-file reach tracking and `infill_audit` answering (SPEC "Junk decisions").

`reach` holds confirmed published files touched by a decision change or new remembered geometry until rebuilt or
reworked. `record_since_dossier` looks back at a file's confirm for the changes made while it was in flight.
`record_for_decision` matches sightings (including inactive/retired decisions' `decision_key` rows and joined
file parts) purely from the database; `record_for_files` records geometry-search hits; `delete_for_decisions` clears
stale rows on undo; `answer_infill_audit` verifies on-disk originals before opening its transaction, disables infill on
still-active decisions via an undoable act, and cleans audit PNGs post-commit.
"""

import contextlib
import shutil
from collections.abc import Collection, Mapping, Sequence
from typing import NamedTuple

from manga_pipeline import config, db, errors, images, names, workflow
from manga_pipeline.junk import decision_store, dossier_store, keys, marks

_MD5_HEX = 32
_HEX_CHARS = frozenset("0123456789abcdef")


class ReachEntry(NamedTuple):
    """1 confirmed published file currently waiting on `reach`, grouped across its reaching decision ids."""

    published_file_id: int
    series_id: int
    series_key: str
    library_path: str
    has_original: bool
    decision_ids: tuple[int, ...]
    earliest_listed_at: str


class AuditOutcome(NamedTuple):
    """Result of answering an `infill_audit` row."""

    audit: dossier_store.InfillAuditRow
    act_id: int | None
    new_decision_id: int | None
    reached_files: int


class _SeriesFiles(NamedTuple):
    direct: dict[str, list[int]]
    joined: dict[tuple[str | None, str | None, str], list[tuple[int, int]]]
    with_original: dict[int, str]


def _load_series_files(conn: db.Connection, series_key: str, only_file: int | None = None) -> _SeriesFiles:
    rows = conn.execute(
        """SELECT pf.id, pf.identity, pf.joined_parts, pf.original
        FROM published_file pf
        JOIN series s ON s.id = pf.series_id
        WHERE s.rules_key = %s AND pf.state = 'confirmed' AND (%s::bigint IS NULL OR pf.id = %s)
        ORDER BY pf.id""",
        (series_key, only_file, only_file),
    ).fetchall()
    direct: dict[str, list[int]] = {}
    joined: dict[tuple[str | None, str | None, str], list[tuple[int, int]]] = {}
    with_original: dict[int, str] = {}
    for pf_id_raw, ident_raw, joined_parts, original in rows:
        pf_id = int(pf_id_raw)
        ident = str(ident_raw)
        direct.setdefault(ident, []).append(pf_id)
        if original:
            with_original[pf_id] = str(original)
        if joined_parts is not None:
            _group, season, side, number, _title = names.read_identity(ident)
            if number is not None and number.isdigit():
                joined.setdefault((season, side, number), []).append((pf_id, int(joined_parts)))
    return _SeriesFiles(direct, joined, with_original)


def _matching_file_ids(files: _SeriesFiles, identity: str) -> list[int]:
    out = list(files.direct.get(identity, ()))
    if not files.joined:
        return out
    _group, season, side, number, _title = names.read_identity(identity)
    if number is None or "." not in number:
        return out
    whole, part_s = number.split(".", 1)
    if not whole.isdigit() or not part_s.isdigit():
        return out
    part = int(part_s)
    if part < 1:
        return out
    for pf_id, max_part in files.joined.get((season, side, whole), ()):
        if part <= max_part:
            out.append(pf_id)
    return out


class _ParsedKey(NamedTuple):
    kind: str
    wording: str | None = None
    sig: images.Signature | None = None
    spot: marks.Template | None = None
    search_md5: str | None = None


def _parse_sig_key(raw: str) -> _ParsedKey | None:
    try:
        sig = images.sig_from_str(raw)
    except ValueError:
        return None
    return None if images.unsignable(sig) else _ParsedKey("signature", sig=sig)


def _parse_spot_key(raw: str) -> _ParsedKey | None:
    try:
        return _ParsedKey("template", spot=marks.Template.from_key(raw))
    except (ValueError, OSError):
        return None


def _parse_decision_key(found_by: str | None, dk: decision_store.KeySpec) -> _ParsedKey | None:
    if dk.key_kind == "signature":
        return _parse_sig_key(dk.key_value)
    if dk.key_kind == "wording":
        return _ParsedKey("wording", wording=dk.key_value)
    if dk.key_kind == "template":
        if found_by == "search":
            return _ParsedKey("template", search_md5=decision_store.search_template_id(dk.key_value))
        return _parse_spot_key(dk.key_value)
    return None


def _parse_sighting(s_kind: str, s_value: str) -> _ParsedKey | None:
    if s_kind == "signature":
        return _parse_sig_key(s_value)
    if s_kind == "wording":
        return _ParsedKey("wording", wording=s_value)
    if s_kind == "template" and "|" not in s_value:
        if len(s_value) == _MD5_HEX and all(c in _HEX_CHARS for c in s_value):
            return _ParsedKey("template", search_md5=s_value)
        return _parse_spot_key(s_value)
    return None


def _parsed_matches(dk: _ParsedKey, sv: _ParsedKey) -> bool:
    if dk.kind != sv.kind:
        return False
    if dk.kind == "signature" and dk.sig is not None and sv.sig is not None:
        return bool(images.matches(dk.sig, sv.sig))
    if dk.kind == "wording" and dk.wording is not None and sv.wording is not None:
        return bool(keys.wording_matches(dk.wording, sv.wording))
    if dk.kind == "template":
        if dk.search_md5 is not None:
            return dk.search_md5 == sv.search_md5
        if dk.spot is not None and sv.spot is not None:
            return bool(marks.same_variant(dk.spot, sv.spot))
    return False


def _collect_matched_pairs(
    files: _SeriesFiles,
    parsed_items: Sequence[tuple[int, tuple[_ParsedKey, ...]]],
    idents_by_key: Mapping[tuple[str, str], Sequence[str]],
    exclude_files: Collection[int],
) -> list[tuple[int, int]]:
    pairs: set[tuple[int, int]] = set()
    for (s_kind, s_val), idents in idents_by_key.items():
        sv = _parse_sighting(s_kind, s_val)
        if sv is None:
            continue
        matched_ids = [did for did, pks in parsed_items if any(_parsed_matches(pk, sv) for pk in pks)]
        if not matched_ids:
            continue
        for ident in idents:
            for pf_id in _matching_file_ids(files, ident):
                if pf_id not in exclude_files:
                    pairs.update((pf_id, did) for did in matched_ids)
    return sorted(pairs)


def _match_series_pairs(
    conn: db.Connection,
    series_key: str,
    items: Sequence[tuple[decision_store.DecisionRow, tuple[decision_store.KeySpec, ...]]],
    exclude_files: Collection[int],
    only_file: int | None = None,
) -> tuple[list[tuple[int, int]], _SeriesFiles]:
    files = _load_series_files(conn, series_key, only_file)
    key_kinds = sorted({k.key_kind for _, ks in items for k in ks})
    if not key_kinds or (not files.direct and not files.joined):
        return [], files
    identities = None if only_file is None else list(files.direct)
    sightings = conn.execute(
        """SELECT DISTINCT identity, key_kind, key_value FROM sighting
        WHERE series_key = %s AND key_kind = ANY(%s) AND (%s::text[] IS NULL OR identity = ANY(%s))""",
        (series_key, key_kinds, identities, identities),
    ).fetchall()
    if not sightings:
        return [], files
    parsed_items = [
        (row.id, pks)
        for row, ks in items
        if (pks := tuple(pk for k in ks if (pk := _parse_decision_key(row.found_by, k)) is not None))
    ]
    idents_by_key: dict[tuple[str, str], list[str]] = {}
    for ident_raw, s_kind_raw, s_val_raw in sightings:
        idents_by_key.setdefault((str(s_kind_raw), str(s_val_raw)), []).append(str(ident_raw))
    return _collect_matched_pairs(files, parsed_items, idents_by_key, exclude_files), files


def _insert_pairs(conn: db.Connection, pairs: Sequence[tuple[int, int]], at: str) -> int:
    if not pairs:
        return 0
    unique = sorted(set(pairs))
    pf_ids = [pf_id for pf_id, _ in unique]
    dec_ids = [did for _, did in unique]
    rows = conn.execute(
        """INSERT INTO reach (published_file_id, decision_id, listed_at)
        SELECT t.pf_id, t.dec_id, %s
        FROM unnest(%s::bigint[], %s::bigint[]) AS t(pf_id, dec_id)
        ON CONFLICT (published_file_id, decision_id) DO NOTHING
        RETURNING 1""",
        (at, pf_ids, dec_ids),
    ).fetchall()
    return len(rows)


def _collect_decision_keys(
    conn: db.Connection,
    decision_ids: Sequence[int],
    extra_keys: Mapping[int, Sequence[decision_store.KeySpec]] | None,
) -> dict[str, list[tuple[decision_store.DecisionRow, tuple[decision_store.KeySpec, ...]]]]:
    unique_ids = list(dict.fromkeys(decision_ids))
    rows = decision_store.get_many(conn, unique_ids)
    keys_by_id = decision_store.keys_of_many(conn, list(rows))
    by_series: dict[str, list[tuple[decision_store.DecisionRow, tuple[decision_store.KeySpec, ...]]]] = {}
    for did in unique_ids:
        row = rows.get(did)
        if row is None:
            continue
        combined: list[decision_store.KeySpec] = list(keys_by_id.get(did, ()))
        if extra_keys and did in extra_keys:
            seen_keys = {(k.key_kind, k.key_value) for k in combined}
            for ek in extra_keys[did]:
                if (ek.key_kind, ek.key_value) not in seen_keys:
                    combined.append(ek)
                    seen_keys.add((ek.key_kind, ek.key_value))
        if combined:
            by_series.setdefault(row.series_key, []).append((row, tuple(combined)))
    return by_series


def record_for_decision(
    conn: db.Connection,
    decision_ids: Sequence[int],
    *,
    extra_keys: Mapping[int, Sequence[decision_store.KeySpec]] | None = None,
    exclude_files: Collection[int] = (),
    only_file: int | None = None,
) -> int:
    """Insert `reach` rows for confirmed published files whose sightings match `decision_ids` (active or not).

    Reads `decision_key` without `WHERE active` so retired/undone decisions match sightings; `found_by='search'`
    templates match via `decision_store.search_template_id`. Maps joined files (`joined_parts`) from `<whole>.<k>`
    part identities. `only_file` limits the match to that file and the sightings of its own identity, not of joined
    parts. Returns the count of newly inserted rows.
    """
    db.require_transaction(conn, "record_for_decision")
    if not decision_ids:
        return 0
    by_series = _collect_decision_keys(conn, decision_ids, extra_keys)
    all_pairs: list[tuple[int, int]] = []
    for series_key, items in by_series.items():
        pairs, _ = _match_series_pairs(conn, series_key, items, exclude_files, only_file)
        all_pairs.extend(pairs)
    if not all_pairs:
        return 0
    return _insert_pairs(conn, all_pairs, db.now(conn))


def record_since_dossier(conn: db.Connection, file_id: int) -> int:
    """List a just confirmed file for the decisions changed since its junk run started; return the inserted count.

    Changed: retired, superseded or restored (ML ones too), or written by Claude or a person; `content` written over
    nothing only when the run removed something by agreement. A file without a dossier is skipped.
    """
    db.require_transaction(conn, "record_since_dossier")
    changed = conn.execute(
        """WITH run AS (
            SELECT d.series_key, d.decided_at, EXISTS (
                SELECT 1 FROM judged_unit j
                WHERE j.dossier_id = d.id AND j.determiner = 'agreement' AND j.resolution <> 'kept'
            ) AS agreed
            FROM published_file pf JOIN dossier d ON d.id = pf.junk_dossier
            WHERE pf.id = %s
        )
        SELECT dec.id FROM decision dec
        JOIN run ON run.series_key = dec.series_key
        LEFT JOIN decision newer ON newer.id = dec.superseded_by
        WHERE (dec.decided_at >= run.decided_at AND dec.determiner <> 'ml' AND (dec.nature <> 'content' OR run.agreed))
            OR newer.decided_at >= run.decided_at
            OR EXISTS (
                SELECT 1 FROM act_row ar JOIN act a ON a.id = ar.act
                WHERE ar.decision = dec.id AND ar.change IN ('retired', 'restored') AND a.at >= run.decided_at
            )
        ORDER BY dec.id""",
        (file_id,),
    ).fetchall()
    return record_for_decision(conn, [int(r[0]) for r in changed], only_file=file_id)


def record_for_files(conn: db.Connection, file_ids: Sequence[int], decision_id: int) -> int:
    """Insert `reach` rows for confirmed `file_ids` matched by `decision_id`; return newly inserted count."""
    db.require_transaction(conn, "record_for_files")
    unique_ids = sorted(set(file_ids))
    if not unique_ids:
        return 0
    confirmed = [
        int(r[0])
        for r in conn.execute(
            "SELECT id FROM published_file WHERE id = ANY(%s) AND state = 'confirmed' ORDER BY id",
            (unique_ids,),
        ).fetchall()
    ]
    if not confirmed:
        return 0
    return _insert_pairs(conn, [(pf_id, decision_id) for pf_id in confirmed], db.now(conn))


def delete_for_decisions(conn: db.Connection, decision_ids: Sequence[int]) -> set[int]:
    """Delete `reach` rows belonging to `decision_ids`; return the affected `published_file_id`s."""
    db.require_transaction(conn, "delete_for_decisions")
    unique_ids = sorted(set(decision_ids))
    if not unique_ids:
        return set()
    rows = conn.execute(
        "DELETE FROM reach WHERE decision_id = ANY(%s) RETURNING published_file_id",
        (unique_ids,),
    ).fetchall()
    return {int(r[0]) for r in rows}


def clear_files(conn: db.Connection, file_ids: Sequence[int]) -> int:
    """Delete `reach` rows belonging to `file_ids` inside the caller's transaction; return deleted count."""
    db.require_transaction(conn, "clear_files")
    unique_ids = sorted(set(file_ids))
    if not unique_ids:
        return 0
    return conn.execute(
        "DELETE FROM reach WHERE published_file_id = ANY(%s)",
        (unique_ids,),
    ).rowcount


def list_open(conn: db.Connection, *, series_id: int | None = None) -> list[ReachEntry]:
    """Return open `reach` entries grouped by confirmed published file, oldest `listed_at` first."""
    base = """SELECT pf.id, pf.series_id, coalesce(s.rules_key, ''), pf.library_path,
                     pf.original IS NOT NULL,
                     array_agg(r.decision_id ORDER BY r.decision_id),
                     min(r.listed_at)
              FROM reach r
              JOIN published_file pf ON pf.id = r.published_file_id
              JOIN series s ON s.id = pf.series_id"""
    if series_id is not None:
        rows = conn.execute(
            base + " WHERE pf.state = 'confirmed' AND pf.series_id = %s"
            " GROUP BY pf.id, pf.series_id, s.rules_key, pf.library_path, pf.original"
            " ORDER BY min(r.listed_at), pf.id",
            (series_id,),
        ).fetchall()
    else:
        rows = conn.execute(
            base + " WHERE pf.state = 'confirmed'"
            " GROUP BY pf.id, pf.series_id, s.rules_key, pf.library_path, pf.original"
            " ORDER BY min(r.listed_at), pf.id"
        ).fetchall()
    return [
        ReachEntry(
            published_file_id=int(r[0]),
            series_id=int(r[1]),
            series_key=str(r[2]),
            library_path=str(r[3]),
            has_original=bool(r[4]),
            decision_ids=tuple(int(d) for d in r[5]),
            earliest_listed_at=str(r[6]),
        )
        for r in rows
    ]


def _candidate_original_files(
    conn: db.Connection,
    dossier_id: int,
    dec: decision_store.DecisionRow,
) -> dict[int, str]:
    d_keys = tuple(decision_store.keys_of(conn, dec.id))
    pairs, files = (
        _match_series_pairs(conn, dec.series_key, [(dec, d_keys)], ())
        if d_keys
        else ([], _load_series_files(conn, dec.series_key))
    )
    candidate_ids = {pf_id for pf_id, _ in pairs}
    dossier_rows = conn.execute(
        """SELECT DISTINCT pf.id
        FROM published_file pf
        LEFT JOIN judged_unit ju ON ju.dossier_id = pf.junk_dossier AND ju.decision_id = %s
        WHERE pf.state = 'confirmed' AND pf.original IS NOT NULL
          AND (pf.junk_dossier = %s OR ju.dossier_id IS NOT NULL)""",
        (dec.id, dossier_id),
    ).fetchall()
    candidate_ids.update(int(r[0]) for r in dossier_rows)
    return {pf_id: files.with_original[pf_id] for pf_id in sorted(candidate_ids) if pf_id in files.with_original}


def _retained_on_disk(cfg: config.Config, originals: Mapping[int, str]) -> list[int]:
    if not originals:
        return []
    kept: list[int] = []
    with workflow.share_errors():
        for pf_id, stored in sorted(originals.items()):
            if workflow.unusable_here(stored):
                continue
            if errors.exists(config.to_local(cfg, stored)):
                kept.append(pf_id)
    return kept


def _remove_audit_images(cfg: config.Config, rel: str) -> None:
    cand_root = config.abs_path(cfg["paths"]["candidates"]).resolve()
    target = (cand_root / rel).resolve()
    if not target.is_relative_to(cand_root) or target == cand_root:
        return
    with workflow.share_errors(), contextlib.suppress(FileNotFoundError):
        shutil.rmtree(target)


def answer_infill_audit(
    cfg: config.Config,
    conn: db.Connection,
    dossier_id: int,
    unit_no: int,
    answer: str,
) -> AuditOutcome:
    """Answer an `infill_audit` row (`ok` or `bad`); disable infill & reach retained originals on first `bad`.

    Checks on-disk `original` existence BEFORE opening `db.transaction` (no share I/O under the write lock). A 2nd
    `bad` answer for an already-disabled decision still records the answer and removes its audit PNGs without raising.
    """
    if answer not in dossier_store.AUDIT_ANSWERS:
        msg = f"infill audit answer must be one of {dossier_store.AUDIT_ANSWERS}, got {answer!r}"
        raise errors.Refused(msg)
    row = conn.execute(
        "SELECT decision_id, images, answer FROM infill_audit WHERE dossier_id = %s AND unit_no = %s",
        (dossier_id, unit_no),
    ).fetchone()
    if row is None:
        msg = f"no infill audit for dossier {dossier_id} unit {unit_no}"
        raise errors.Refused(msg)
    if row[2] is not None:
        msg = f"infill audit for dossier {dossier_id} unit {unit_no} is already answered ({row[2]})"
        raise errors.Refused(msg)

    decision_id = None if row[0] is None else int(row[0])
    retained_ids: list[int] = []
    if answer == "bad" and decision_id is not None:
        dec = decision_store.get(conn, decision_id)
        if dec is not None and dec.active and decision_store.infill_enabled(dec):
            retained_ids = _retained_on_disk(cfg, _candidate_original_files(conn, dossier_id, dec))

    act_id: int | None = None
    new_decision_id: int | None = None
    reached = 0
    with db.transaction(conn):
        at = db.now(conn)
        audit_row = dossier_store.answer_infill_audit(conn, dossier_id, unit_no, answer, at)
        if answer == "bad" and audit_row.decision_id is not None:
            dec = decision_store.get(conn, audit_row.decision_id)
            if dec is not None and dec.active and decision_store.infill_enabled(dec):
                act_id = decision_store.new_act(conn, f"junk audit --answer {dossier_id} {unit_no} bad", at)
                new_decision_id = decision_store.set_infill(conn, dec.id, on=False, act_id=act_id)
                reached = record_for_files(conn, retained_ids, new_decision_id)

    _remove_audit_images(cfg, audit_row.images)
    return AuditOutcome(audit_row, act_id, new_decision_id, reached)
