"""Working scan, sighting, and repeating-key storage (SPEC "Junk decisions", Questions & proposals).

Owns `scan`, `sighting`, and `repeating_key`:
- `scan`: an open chapter's working JSON document, checked by `scanned_sql` / `is_current` on `series_id`, `series_key`,
  `layout`, `content_digest`, `segment_version`, and nullable `ocr_version` / `embedding_version` (`IS NOT DISTINCT
  FROM`). Does NOT check `search_templates` hashes: templates are searched fresh on every run.
- `sighting`: `(series_key, identity, key_kind, key_value)` rows feeding recurrence counts and reach. `SightingIndex`
  deduplicates `key_value -> set[identity]` BEFORE parsing any key, matches signatures via aspect binning +
  `images.matches` / `images.matches_many`, matches wordings ratio-only via `keys.WordingIndex(unit_height=1)`, and
  distinguishes 32-hex `search` md5 hashes from base64 PNG `spot` templates under `key_kind='template'`.
- `repeating_key`: `(series_key, key_kind, key_value)` rows for keys a series' chapters repeat.
"""

import json
import math
import re
from collections.abc import Iterable
from typing import TYPE_CHECKING, LiteralString, NamedTuple

import numpy as np
from numpy.typing import NDArray

from manga_pipeline import db, images
from manga_pipeline.db import sql
from manga_pipeline.junk import decision_store, dossier_store, keys, marks, ocr

if TYPE_CHECKING:
    from manga_pipeline.replies import Json

KEY_KINDS = ("signature", "wording", "template")
LAYOUTS = ("strip", "pages")
OCR_VERSION = ocr.OCR_VERSION
_SEARCH_MD5_RE = re.compile(r"[0-9a-f]{32}")
_ASPECT_BIN = decision_store.ASPECT_BIN
_BIN_SCAN_MAX = decision_store.BIN_SCAN_MAX


class ScanRow(NamedTuple):
    """1 row of `scan` with `questions` and `document` decoded."""

    chapter_id: int
    series_id: int
    series_key: str
    layout: str
    content_digest: str
    segment_version: int
    ocr_version: str | None
    embedding_version: str | None
    scanned_at: str
    questions: tuple[int, ...]
    document: dict[str, "Json"]


class Sighting(NamedTuple):
    """1 `(key_kind, key_value)` entry for `sighting` or `repeating_key`."""

    key_kind: str
    key_value: str


def _parse_questions(raw_text: str) -> tuple[int, ...]:
    raw: Json = json.loads(raw_text)
    if not isinstance(raw, list) or not all(isinstance(v, int) and not isinstance(v, bool) for v in raw):
        msg = f"scan.questions must be a JSON array of ints, got {type(raw).__name__}"
        raise ValueError(msg)
    return tuple(v for v in raw if isinstance(v, int) and not isinstance(v, bool))


def _validate_scan_row(row: ScanRow) -> None:
    if not row.series_key:
        msg = "scan.series_key must be non-empty"
        raise ValueError(msg)
    if row.layout not in LAYOUTS:
        msg = f"scan.layout must be one of {LAYOUTS}, got {row.layout!r}"
        raise ValueError(msg)
    if isinstance(row.segment_version, bool) or row.segment_version < 1:
        msg = f"scan.segment_version must be >= 1, got {row.segment_version!r}"
        raise ValueError(msg)


def save_scan(conn: db.Connection, row: ScanRow) -> None:
    """Insert or replace 1 chapter's `scan` row in the caller's transaction."""
    db.require_transaction(conn, "save_scan")
    _validate_scan_row(row)
    conn.execute(
        """INSERT INTO scan
            (chapter_id, series_id, series_key, layout, content_digest,
             segment_version, ocr_version, embedding_version, scanned_at, questions, document)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (chapter_id) DO UPDATE SET
            series_id = excluded.series_id,
            series_key = excluded.series_key,
            layout = excluded.layout,
            content_digest = excluded.content_digest,
            segment_version = excluded.segment_version,
            ocr_version = excluded.ocr_version,
            embedding_version = excluded.embedding_version,
            scanned_at = excluded.scanned_at,
            questions = excluded.questions,
            document = excluded.document""",
        (
            row.chapter_id,
            row.series_id,
            row.series_key,
            row.layout,
            row.content_digest,
            row.segment_version,
            row.ocr_version,
            row.embedding_version,
            row.scanned_at,
            json.dumps(list(row.questions)),
            json.dumps(row.document),
        ),
    )


def load_scan(conn: db.Connection, chapter_id: int) -> ScanRow | None:
    """Return the decoded `ScanRow` for `chapter_id`, or None."""
    row = conn.execute(
        """SELECT chapter_id, series_id, series_key, layout, content_digest,
                  segment_version, ocr_version, embedding_version, scanned_at, questions, document
        FROM scan WHERE chapter_id = %s""",
        (chapter_id,),
    ).fetchone()
    if row is None:
        return None
    return ScanRow(
        chapter_id=int(row[0]),
        series_id=int(row[1]),
        series_key=str(row[2]),
        layout=str(row[3]),
        content_digest=str(row[4]),
        segment_version=int(row[5]),
        ocr_version=None if row[6] is None else str(row[6]),
        embedding_version=None if row[7] is None else str(row[7]),
        scanned_at=str(row[8]),
        questions=_parse_questions(str(row[9])),
        document=dossier_store.parse_json_object(str(row[10]), "scan.document"),
    )


def delete_scan(conn: db.Connection, chapter_id: int) -> None:
    """Delete 1 chapter's `scan` row in the caller's transaction."""
    db.require_transaction(conn, "delete_scan")
    conn.execute("DELETE FROM scan WHERE chapter_id = %s", (chapter_id,))


def scanned_sql(
    c: sql.Identifier,
    *,
    segment_version: int,
    ocr_version: str | None = None,
    embedding_version: str | None = None,
) -> sql.Composable:
    """Return the SQL predicate for chapter `c` holding a current `scan` row.

    Does NOT check `search_templates` hashes: templates are searched fresh per run.
    """
    if isinstance(segment_version, bool) or segment_version < 1:
        msg = f"segment_version must be >= 1, got {segment_version!r}"
        raise ValueError(msg)
    ocr_lit = sql.SQL("NULL") if ocr_version is None else sql.Literal(ocr_version)
    emb_lit = sql.SQL("NULL") if embedding_version is None else sql.Literal(embedding_version)
    return sql.SQL(
        """EXISTS (SELECT 1 FROM scan sn
        JOIN series s ON s.id = sn.series_id
        JOIN series_conversion sc ON sc.series_id = sn.series_id
        WHERE sn.chapter_id = {c}.id AND sn.series_id = {c}.series_id
          AND sn.series_key = s.rules_key AND sn.layout = sc.layout
          AND sn.content_digest = {c}.content_digest
          AND sn.segment_version = {seg}
          AND sn.ocr_version IS NOT DISTINCT FROM {ocr}
          AND sn.embedding_version IS NOT DISTINCT FROM {emb})"""
    ).format(c=c, seg=sql.Literal(segment_version), ocr=ocr_lit, emb=emb_lit)


def is_current(
    conn: db.Connection,
    chapter_id: int,
    *,
    segment_version: int,
    ocr_version: str | None = None,
    embedding_version: str | None = None,
) -> bool:
    """Return True if `chapter_id` holds a current `scan` row under the given versions."""
    pred = scanned_sql(
        sql.Identifier("c"),
        segment_version=segment_version,
        ocr_version=ocr_version,
        embedding_version=embedding_version,
    )
    row = conn.execute(
        sql.SQL("SELECT 1 FROM chapter c WHERE c.id = %s AND {}").format(pred),
        (chapter_id,),
    ).fetchone()
    return row is not None


def _validate_template_sighting(value: str) -> None:
    if _SEARCH_MD5_RE.fullmatch(value):
        return
    if "|" in value:
        msg = "template sighting must be a 32-hex search md5 or raw base64 spot PNG (no '|')"
        raise ValueError(msg)
    try:
        marks.Template.from_key(value)
    except (ValueError, OSError) as e:
        msg = f"invalid spot template sighting: {e}"
        raise ValueError(msg) from e


def _valid_sightings(sightings: Iterable[Sighting]) -> list[Sighting]:
    out: list[Sighting] = []
    seen: set[tuple[str, str]] = set()
    for s in sightings:
        if s.key_kind not in KEY_KINDS:
            msg = f"invalid key_kind: {s.key_kind!r}"
            raise ValueError(msg)
        if not s.key_value:
            msg = f"empty key_value for key_kind {s.key_kind!r}"
            raise ValueError(msg)
        if s.key_kind == "signature" and images.unsignable(images.sig_from_str(s.key_value)):
            continue
        if s.key_kind == "wording" and keys.wording_key(s.key_value) != s.key_value:
            msg = f"wording sighting must be pre-normalized and >= {keys.WORDING_MIN_CHARS} chars"
            raise ValueError(msg)
        if s.key_kind == "template":
            _validate_template_sighting(s.key_value)
        pair = (s.key_kind, s.key_value)
        if pair in seen:
            continue
        seen.add(pair)
        out.append(s)
    return out


def _write_key_rows(
    conn: db.Connection,
    query: LiteralString,
    series_key: str,
    items: Iterable[Sighting],
    *,
    identity: str | None = None,
) -> int:
    fn_name = "write_repeating_keys" if identity is None else "write_sightings"
    db.require_transaction(conn, fn_name)
    if not series_key or (identity is not None and not identity):
        msg = "series_key and identity must be non-empty" if identity is not None else "series_key must be non-empty"
        raise ValueError(msg)
    cleaned = _valid_sightings(items)
    if not cleaned:
        return 0
    rows: list[tuple[str, ...]] = (
        [(series_key, s.key_kind, s.key_value) for s in cleaned]
        if identity is None
        else [(series_key, identity, s.key_kind, s.key_value) for s in cleaned]
    )
    db.executemany(conn, query, rows)
    return len(cleaned)


def write_sightings(conn: db.Connection, series_key: str, identity: str, sightings: Iterable[Sighting]) -> int:
    """Insert sighting rows for `(series_key, identity)` idempotently; return number of unique rows attempted."""
    return _write_key_rows(
        conn,
        """INSERT INTO sighting (series_key, identity, key_kind, key_value)
        VALUES (%s, %s, %s, %s)
        ON CONFLICT (series_key, key_kind, md5(key_value), identity) DO NOTHING""",
        series_key,
        sightings,
        identity=identity,
    )


def load_sightings(conn: db.Connection, series_key: str) -> list[tuple[str, str, str]]:
    """Return `(identity, key_kind, key_value)` rows for `series_key`."""
    rows = conn.execute(
        "SELECT identity, key_kind, key_value FROM sighting WHERE series_key = %s",
        (series_key,),
    )
    return [(str(r[0]), str(r[1]), str(r[2])) for r in rows]


def _aspect_bin(aspect: float) -> int:
    return math.floor(math.log(aspect) / _ASPECT_BIN)


class _SigBucket(NamedTuple):
    identities: list[frozenset[str]]
    tiles: NDArray[np.uint64]
    aspects: NDArray[np.float64]


class SightingIndex:
    """In-memory recurrence index over 1 series' `sighting` rows.

    Deduplicates `key_value -> set[identity]` BEFORE parsing any signature, wording, or template key.
    """

    def __init__(self, rows: Iterable[tuple[str, str, str]]) -> None:
        """Build recurrence structures from `(identity, key_kind, key_value)` rows."""
        sig_ids: dict[str, set[str]] = {}
        word_ids: dict[str, set[str]] = {}
        search_ids: dict[str, set[str]] = {}
        spot_ids: dict[str, set[str]] = {}

        for identity, key_kind, key_value in rows:
            if key_kind == "signature":
                sig_ids.setdefault(key_value, set()).add(identity)
            elif key_kind == "wording":
                word_ids.setdefault(key_value, set()).add(identity)
            elif key_kind == "template":
                if _SEARCH_MD5_RE.fullmatch(key_value):
                    search_ids.setdefault(key_value, set()).add(identity)
                else:
                    spot_ids.setdefault(key_value, set()).add(identity)
            else:
                msg = f"invalid sighting key_kind: {key_kind!r}"
                raise ValueError(msg)

        self._sig_bins: dict[tuple[int, int], list[tuple[images.Signature, frozenset[str]]]] = {}
        self._sig_tables: dict[int, _SigBucket] = {}
        self._build_sigs(sig_ids)

        # Ratio-only wording recurrence: dummy unit_height=1 ignores height differences (`within_height` ignored).
        norm_word_ids: dict[str, set[str]] = {}
        for text, ids in word_ids.items():
            norm = keys.normalize_wording(text)
            if len(norm) < keys.WORDING_MIN_CHARS:
                continue
            norm_word_ids.setdefault(norm, set()).update(ids)
        self._word_identities: list[frozenset[str]] = []
        word_entries: list[keys.WordingEntry] = []
        for norm, ids in norm_word_ids.items():
            entry_id = len(self._word_identities)
            self._word_identities.append(frozenset(ids))
            word_entries.append(keys.WordingEntry(entry_id, norm, 1))
        self._word_index = keys.WordingIndex(word_entries)

        self._search_ids: dict[str, frozenset[str]] = {k: frozenset(v) for k, v in search_ids.items()}
        self._spots: list[tuple[marks.Template, frozenset[str]]] = [
            (marks.Template.from_key(k), frozenset(v)) for k, v in spot_ids.items()
        ]

    def _build_sigs(self, sig_ids: dict[str, set[str]]) -> None:
        by_tiles: dict[int, list[tuple[images.Signature, frozenset[str]]]] = {}
        for key_value, ids in sig_ids.items():
            sig = images.sig_from_str(key_value)
            if images.unsignable(sig):
                continue
            frozen = frozenset(ids)
            n = len(sig[0])
            self._sig_bins.setdefault((n, _aspect_bin(sig[1])), []).append((sig, frozen))
            by_tiles.setdefault(n, []).append((sig, frozen))
        for n, entries in by_tiles.items():
            aspects = np.array([s[1] for s, _ in entries], dtype=np.float64)
            order = np.argsort(aspects, kind="stable")
            ordered = [entries[int(i)] for i in order.tolist()]
            tiles = np.array([s[0] for s, _ in ordered], dtype=np.uint64).reshape(len(ordered), n)
            self._sig_tables[n] = _SigBucket(
                [ids for _, ids in ordered],
                tiles,
                aspects[order],
            )

    @classmethod
    def from_db(cls, conn: db.Connection, series_key: str) -> "SightingIndex":
        """Load and index all `sighting` rows for `series_key`."""
        return cls(load_sightings(conn, series_key))

    def _with_current(self, found: set[str], current_identity: str | None) -> int:
        if current_identity is not None:
            found.add(current_identity)
        return len(found)

    def _identities_sig(self, sig: images.Signature) -> set[str]:
        if images.unsignable(sig):
            return set()
        tiles, aspect = sig
        n = len(tiles)
        b = _aspect_bin(aspect)
        bins = [self._sig_bins.get((n, k), []) for k in (b - 1, b, b + 1)]
        found: set[str] = set()
        if sum(map(len, bins)) <= _BIN_SCAN_MAX:
            for entries in bins:
                for stored, ids in entries:
                    if images.matches(stored, sig):
                        found.update(ids)
            return found
        bucket = self._sig_tables.get(n)
        if bucket is None:
            return found
        t = images.ASPECT_TOLERANCE
        lo = int(np.searchsorted(bucket.aspects, aspect * (1 - t) / (1 + 1e-9), side="left"))
        hi = int(np.searchsorted(bucket.aspects, aspect / (1 - t) * (1 + 1e-9), side="right"))
        hits = images.matches_many(bucket.tiles[lo:hi], bucket.aspects[lo:hi], sig)
        for offset in np.flatnonzero(hits).tolist():
            found.update(bucket.identities[lo + int(offset)])
        return found

    def _identities_wording(self, wording: str) -> set[str]:
        norm = keys.normalize_wording(wording)
        if len(norm) < keys.WORDING_MIN_CHARS:
            return set()
        found: set[str] = set()
        for match in self._word_index.lookup(norm, 1):
            found.update(self._word_identities[match.decision_id])
        return found

    def _identities_template(self, key_value: str) -> set[str]:
        found: set[str] = set()
        if _SEARCH_MD5_RE.fullmatch(key_value):
            found.update(self._search_ids.get(key_value, ()))
            return found
        tpl = marks.Template.from_key(key_value)
        for stored, ids in self._spots:
            if marks.same_variant(stored, tpl):
                found.update(ids)
        return found

    def identities(self, key_kind: str, key_value: str) -> set[str]:
        """Return matching chapter identities for `(key_kind, key_value)` (empty on invalid signature/template)."""
        if key_kind == "signature":
            try:
                return self._identities_sig(images.sig_from_str(key_value))
            except ValueError:
                return set()
        if key_kind == "wording":
            return self._identities_wording(key_value)
        if key_kind == "template":
            try:
                return self._identities_template(key_value)
            except (ValueError, OSError):
                return set()
        return set()

    def count_sig(self, sig: images.Signature, *, current_identity: str | None = None) -> int:
        """Return distinct chapter identities matching `sig` (unioning `current_identity` when given)."""
        if images.unsignable(sig):
            return 0
        return self._with_current(self._identities_sig(sig), current_identity)

    def count_wording(self, wording: str, *, current_identity: str | None = None) -> int:
        """Return distinct chapter identities matching `wording` by ratio only (height ignored)."""
        return self._with_current(self._identities_wording(wording), current_identity)

    def count_template(self, key_value: str, *, current_identity: str | None = None) -> int:
        """Return distinct chapter identities matching a 32-hex `search` md5 or base64 PNG `spot` template."""
        return self._with_current(self._identities_template(key_value), current_identity)

    def count(self, key_kind: str, key_value: str, *, current_identity: str | None = None) -> int:
        """Dispatch recurrence count by `key_kind` (`'signature'`, `'wording'`, or `'template'`)."""
        if key_kind == "signature":
            return self.count_sig(images.sig_from_str(key_value), current_identity=current_identity)
        if key_kind == "wording":
            return self.count_wording(key_value, current_identity=current_identity)
        if key_kind == "template":
            return self.count_template(key_value, current_identity=current_identity)
        msg = f"invalid key_kind: {key_kind!r}"
        raise ValueError(msg)


def write_repeating_keys(conn: db.Connection, series_key: str, repeating: Iterable[Sighting]) -> int:
    """Persist repeating keys for `series_key` idempotently; return number of unique rows attempted."""
    return _write_key_rows(
        conn,
        """INSERT INTO repeating_key (series_key, key_kind, key_value)
        VALUES (%s, %s, %s)
        ON CONFLICT (series_key, key_kind, md5(key_value)) DO NOTHING""",
        series_key,
        repeating,
    )


def load_repeating_keys(conn: db.Connection, series_key: str) -> list[Sighting]:
    """Return persisted `repeating_key` rows for `series_key`."""
    rows = conn.execute(
        "SELECT key_kind, key_value FROM repeating_key WHERE series_key = %s ORDER BY key_kind, key_value",
        (series_key,),
    )
    return [Sighting(str(r[0]), str(r[1])) for r in rows]
