"""Archive immutable pre-conversion originals, frozen metadata, and frozen junk knowledge for E2E regression packs.

Reads everything from 1 read-only snapshot (`db.read_only_snapshot`) so `manifest.json`,
`knowledge/oracle.json`, `knowledge/<table>.copy` (`backup.TABLES` in `columns.txt`), and
`knowledge/embedding.copy` (`embedding_columns.txt`) come from the exact same database
snapshot. Copies each pre-conversion CBZ via `archive.stream_copy` and verifies size, SHA-256, and
`archive.pages_digest`. Never modifies production `paths.retention`, `paths.library`, or the database.

Usage, from the project root:
    python -m scripts.archive_regression_packs --out PATH [--config PATH] [--ml-model ID] [--chapters FILE]
        [--carry-expected-new-from PATH] [--verify-only]
"""

import argparse
import hashlib
import json
import re
import shutil
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal, NamedTuple, NotRequired, TypedDict, TypeIs

import yaml

from manga_pipeline import archive, config, db, names, settings
from manga_pipeline.clients import suwayomi
from manga_pipeline.db import sql
from manga_pipeline.junk import backup, ml_scorer

SCHEMA_VERSION = 2
MANIFEST_FILE = "manifest.json"
ORACLE_FILE = "oracle.json"
EMBEDDING_TABLE = "embedding"
EMBEDDING_COLUMNS_FILE = "embedding_columns.txt"
EMBEDDING_COPY_FILE = "embedding.copy"
DEFAULT_OUT = Path(r"\\192.168.210.107\media\Manga\.pipeline-regression")
_HASH_CHUNK = 1024 * 1024
_PGCOPY_HEADER = b"PGCOPY\n\xff\r\n\x00"
_RETENTION_DEDUP_RE = re.compile(r" \(\d+\)$")

type Layout = Literal["pages", "strip"]
type MustCatchKind = Literal["page", "block"]
type Edge = Literal["head", "tail"]


class MustCatch(TypedDict):
    """Exact target unit assertion for 1 regression chapter."""

    orig_pf_id: int
    kind: MustCatchKind
    page: NotRequired[int]
    sig: NotRequired[str]
    row_span: NotRequired[list[int]]
    where: NotRequired[Edge]
    note: str


class SeriesSpec(NamedTuple):
    """Static definition of 1 series included in the E2E regression packs."""

    prod_series_id: int
    packs: tuple[str, ...]
    layout: Layout
    pf_ids: tuple[int, ...] | None  # None = all confirmed chapters with an original
    must_catch: tuple[MustCatch, ...]


class ChapterEntry(TypedDict):
    """Archived chapter metadata recorded in manifest.json."""

    orig_pf_id: int
    filename: str
    suwayomi_name: str
    scanlator: str | None
    number: float | None
    size_bytes: int
    sha256: str
    pages_digest: str
    pages_in: int | None
    pages_out: int | None
    prod_junk: float | None


class SourceIdEntry(TypedDict):
    """Archived `series_source_id` row."""

    source: str
    origin: str
    source_id: str


class FetchedEntry(TypedDict):
    """Archived `fetched` row."""

    source: str
    kind: str
    payload: object
    payload_hash: str
    fetched_at: str


class SeriesEntry(TypedDict):
    """Archived series metadata recorded in manifest.json."""

    prod_series_id: int
    packs: list[str]
    name: str
    prod_rules_key: str
    comicinfo_series: str | None
    localized_name: str | None
    layout: Layout
    page_aspect: str | None
    has_override: bool
    source_ids: list[SourceIdEntry]
    fetched: list[FetchedEntry]
    chapters: list[ChapterEntry]
    must_catch: list[MustCatch]


class Manifest(TypedDict):
    """Top-level schema of `<regression_root>/manifest.json`."""

    schema_version: int
    archived_at: str
    ml_model_id: str
    clip_sha256: str
    packs: dict[str, list[int]]
    series: list[SeriesEntry]


class OracleDecision(TypedDict):
    """1 frozen verdict entry stored in `knowledge/oracle.json`."""

    key_kind: str
    key: str
    nature: str
    determiner: str
    images: NotRequired[str | None]
    note: NotRequired[str]


class SeriesOracle(TypedDict):
    """Frozen oracle verdicts for 1 series (keyed by `str(prod_series_id)`)."""

    prod_series_id: int
    prod_rules_key: str
    series_decisions: list[OracleDecision]
    series_ml_decisions: list[OracleDecision]
    expected_new: list[OracleDecision]


class Oracle(TypedDict):
    """Top-level schema of `<regression_root>/knowledge/oracle.json`."""

    schema_version: int
    archived_at: str
    series: dict[str, SeriesOracle]


# 10 deduplicated series across both packs ("diverse": 4 page + 4 strip; "targets": s469 + s149 + s452).
SERIES_SPECS: tuple[SeriesSpec, ...] = (
    # --- diverse: pages (4)
    SeriesSpec(105, ("diverse",), "pages", None, ()),
    SeriesSpec(
        1152,
        ("diverse",),
        "pages",
        None,
        ({"orig_pf_id": 88037, "kind": "page", "page": 2, "note": "reserve-head p2 credit"},),
    ),
    SeriesSpec(
        692,
        ("diverse",),
        "pages",
        None,
        ({"orig_pf_id": 65783, "kind": "page", "page": 18, "note": "tail-OCR credit"},),
    ),
    SeriesSpec(
        469,
        ("diverse", "targets"),
        "pages",
        None,
        (
            {"orig_pf_id": 58129, "kind": "page", "page": 0, "note": "Ch.1 p0 head junk"},
            {"orig_pf_id": 58136, "kind": "page", "page": 0, "note": "Ch.5 p0 head junk"},
        ),
    ),
    # --- diverse: strip (4)
    SeriesSpec(128, ("diverse",), "strip", None, ()),
    SeriesSpec(416, ("diverse",), "strip", None, ()),
    SeriesSpec(617, ("diverse",), "strip", None, ()),
    SeriesSpec(1149, ("diverse",), "strip", None, ()),
    # --- targets extras (2)
    SeriesSpec(
        149,
        ("targets",),
        "pages",
        tuple(range(42512, 42528)),
        (
            {"orig_pf_id": 42512, "kind": "page", "page": 0, "note": "p0 head junk"},
            {"orig_pf_id": 42517, "kind": "page", "page": 0, "note": "p0 head junk"},
            {"orig_pf_id": 42518, "kind": "page", "page": 0, "note": "p0 head junk"},
        ),
    ),
    SeriesSpec(
        452,
        ("targets",),
        "strip",
        (
            57633,
            57744,
            57856,
            57938,
            57949,
            57650,
            57660,
            57699,
            57704,
            57705,
            57719,
            57746,
            57877,
            57884,
            57908,
            57986,
            57990,
        ),
        (
            {
                "orig_pf_id": 57650,
                "kind": "block",
                "sig": "c4cd4f921d693867|0.83",
                "row_span": [80426, 81090],
                "where": "tail",
                "note": "semantic tail block 664px",
            },
            {
                "orig_pf_id": 57660,
                "kind": "block",
                "sig": "90cb66356e69361e|0.41444444444444445",
                "row_span": [102800, 103173],
                "where": "tail",
                "note": "semantic tail block 373px",
            },
            {
                "orig_pf_id": 57699,
                "kind": "block",
                "sig": "9e64613179c6c6ce|0.08083333333333333",
                "row_span": [118982, 119135],
                "where": "tail",
                "note": "manhuagold.top tail banner (probe + remainder)",
            },
            {
                "orig_pf_id": 57704,
                "kind": "block",
                "sig": "99659267366632c7|0.2803347280334728",
                "row_span": [435, 703],
                "where": "head",
                "note": "semantic head banner 268px",
            },
            {
                "orig_pf_id": 57705,
                "kind": "block",
                "sig": "99659267366633c6|0.282",
                "row_span": [454, 736],
                "where": "head",
                "note": "semantic head banner 282px",
            },
            {
                "orig_pf_id": 57719,
                "kind": "block",
                "sig": "95e568126fb42b5a|0.0825",
                "row_span": [120646, 120745],
                "where": "tail",
                "note": "manhuagold.top tail end-card banner",
            },
            {
                "orig_pf_id": 57746,
                "kind": "block",
                "sig": "9e246d3269797165|0.065",
                "row_span": [1435, 1513],
                "where": "head",
                "note": "manhuagold.top head banner 78px",
            },
            {
                "orig_pf_id": 57877,
                "kind": "block",
                "sig": "f00f0e0fe0f0fee0|0.1525",
                "row_span": [4002, 4124],
                "where": "head",
                "note": "head banner 122px",
            },
            {
                "orig_pf_id": 57884,
                "kind": "block",
                "sig": "f00f0e0fe0f0fee0|0.1525",
                "row_span": [87382, 87504],
                "where": "tail",
                "note": "tail banner 122px",
            },
            {
                "orig_pf_id": 57990,
                "kind": "block",
                "sig": "87167858c3e9433f|0.0525",
                "row_span": [76541, 76583],
                "where": "tail",
                "note": "1stkissmanga.me tail banner 42px",
            },
        ),
    ),
)


def _is_dict(v: object) -> TypeIs[dict[object, object]]:
    return isinstance(v, dict)


def _is_list(v: object) -> TypeIs[list[object]]:
    return isinstance(v, list)


def clean_suwayomi_name(filename: str) -> str:
    """Return the clean chapter name from a retention filename, stripping `.cbz` and ` (<n>)` dedup suffixes."""
    stem = Path(filename).stem
    return _RETENTION_DEDUP_RE.sub("", stem)


def sha256_file(path: Path) -> str:
    """Return the hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(_HASH_CHUNK):
            h.update(chunk)
    return h.hexdigest()


def write_json_atomic(path: Path, data: object) -> None:
    """Write JSON atomically via `<name>.part` + replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    try:
        part.write_bytes((json.dumps(data, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
        part.replace(path)
    except BaseException:
        part.unlink(missing_ok=True)
        raise


def _table_columns(conn: db.Connection, table: str) -> list[str]:
    rows = conn.execute(
        """SELECT column_name FROM information_schema.columns
        WHERE table_schema = current_schema() AND table_name = %s
        ORDER BY ordinal_position""",
        (table,),
    )
    return [str(r[0]) for r in rows]


def _copy_table(
    conn: db.Connection,
    table: str,
    columns: Sequence[str],
    dest: Path,
    where: sql.Composable | None = None,
) -> None:
    """Stream 1 table (or filtered query) via PostgreSQL COPY BINARY into dest atomically."""
    part = dest.with_name(dest.name + ".part")
    cols = sql.SQL(", ").join(map(sql.Identifier, columns))
    if where is None:
        query = sql.SQL("COPY {} ({}) TO STDOUT (FORMAT binary)").format(sql.Identifier(table), cols)
    else:
        query = sql.SQL("COPY (SELECT {} FROM {} WHERE {}) TO STDOUT (FORMAT binary)").format(
            cols, sql.Identifier(table), where
        )
    try:
        with part.open("wb") as out, conn.cursor().copy(query) as copy:
            for data in copy:
                out.write(data)
        part.replace(dest)
    except BaseException:
        part.unlink(missing_ok=True)
        raise


COLUMNS_FILE = backup.COLUMNS_FILE

_V1_KEY_KIND: dict[str, str] = {
    "page": "signature",
    "block": "signature",
    "band": "signature",
    "piece": "signature",
    "probe": "signature",
    "logo": "template",
    "badge": "template",
}


def _export_knowledge(conn: db.Connection, knowledge_dir: Path, clip_sha256: str) -> None:
    """Export `backup.TABLES` (`columns.txt`) and filtered `embedding` (`embedding_columns.txt`)."""
    knowledge_dir.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for table in backup.TABLES:
        cols = _table_columns(conn, table)
        lines.append(f"{table}: {', '.join(cols)}")
        _copy_table(conn, table, cols, knowledge_dir / f"{table}.copy")
    col_part = knowledge_dir / f"{COLUMNS_FILE}.part"
    col_part.write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
    col_part.replace(knowledge_dir / COLUMNS_FILE)

    emb_cols = _table_columns(conn, EMBEDDING_TABLE)
    emb_where = sql.SQL("model_sha = {}").format(sql.Literal(clip_sha256)) if clip_sha256 else sql.SQL("false")
    _copy_table(conn, EMBEDDING_TABLE, emb_cols, knowledge_dir / EMBEDDING_COPY_FILE, emb_where)
    emb_part = knowledge_dir / f"{EMBEDDING_COLUMNS_FILE}.part"
    emb_part.write_bytes(f"{EMBEDDING_TABLE}: {', '.join(emb_cols)}\n".encode())
    emb_part.replace(knowledge_dir / EMBEDDING_COLUMNS_FILE)


_V2_KEY_KINDS = frozenset(("signature", "wording", "template"))
_V1_UNCONVERTIBLE_KINDS = frozenset(("frame", "cut"))


def _parse_expected_new_item(
    item: object, oracle_path: Path, key: str, idx: int
) -> tuple[OracleDecision | None, str | None]:
    if not _is_dict(item):
        msg = f"malformed {oracle_path}: series {key!r} expected_new[{idx}] is not an object"
        raise ValueError(msg)
    if "key_kind" in item and "key" in item and "nature" in item:
        kk = str(item["key_kind"])
        if kk in _V1_UNCONVERTIBLE_KINDS:
            note = f" ({item['note']})" if isinstance(item.get("note"), str) else ""
            return None, f"s{key}: {kk}{note}"
        if kk not in _V2_KEY_KINDS:
            msg = f"malformed {oracle_path}: series {key!r} expected_new[{idx}] invalid key_kind {kk!r}"
            raise ValueError(msg)
        entry: OracleDecision = {
            "key_kind": kk,
            "key": str(item.get("resigned_key") or item["key"]),
            "nature": str(item["nature"]),
            "determiner": str(item.get("determiner") or item.get("decider") or "human"),
        }
    elif "kind" in item and "key" in item and "verdict" in item:
        raw_kind = str(item["kind"])
        mapped = _V1_KEY_KIND.get(raw_kind)
        if mapped is None:
            note = f" ({item['note']})" if isinstance(item.get("note"), str) else ""
            return None, f"s{key}: {raw_kind}{note}"
        verdict = str(item["verdict"])
        entry = {
            "key_kind": mapped,
            "key": str(item.get("resigned_key") or item["key"]),
            "nature": "content" if verdict == "keep" else "junk",
            "determiner": str(item.get("determiner") or item.get("decider") or "human"),
        }
    else:
        msg = (
            f"malformed {oracle_path}: series {key!r} expected_new[{idx}] "
            "missing key_kind/key/nature or legacy kind/key/verdict"
        )
        raise ValueError(msg)
    if isinstance(item.get("images"), str):
        entry["images"] = str(item["images"])
    if isinstance(item.get("note"), str):
        entry["note"] = str(item["note"])
    return entry, None


def _existing_expected_new(oracle_path: Path) -> tuple[dict[str, list[OracleDecision]], list[str]]:
    """Read preserved `expected_new` entries from an existing oracle.json; return `(by_series, dropped_labels)`."""
    if not oracle_path.is_file():
        return {}, []
    raw: object = json.loads(oracle_path.read_text(encoding="utf-8"))
    series_raw = raw.get("series") if _is_dict(raw) else None
    if not _is_dict(series_raw):
        msg = f"malformed {oracle_path}: expected JSON object with 'series' mapping"
        raise ValueError(msg)
    preserved: dict[str, list[OracleDecision]] = {}
    dropped: list[str] = []
    for key, val in series_raw.items():
        if not isinstance(key, str) or not _is_dict(val):
            msg = f"malformed {oracle_path}: invalid series entry {key!r}"
            raise ValueError(msg)
        new_raw = val.get("expected_new", [])
        if not _is_list(new_raw):
            msg = f"malformed {oracle_path}: series {key!r} expected_new is not a list"
            raise ValueError(msg)
        entries: list[OracleDecision] = []
        for idx, item in enumerate(new_raw):
            parsed, dropped_label = _parse_expected_new_item(item, oracle_path, key, idx)
            if parsed is None:
                if dropped_label is not None:
                    dropped.append(dropped_label)
            else:
                entries.append(parsed)
        preserved[key] = entries
    return preserved, dropped


def _resolve_clip_sha(cfg: config.Config, ml_model: str | None) -> tuple[str, str]:
    """Return `(ml_model_id, clip_sha256)`; empty strings when ML is disabled."""
    model_id = cfg["junk"]["ml_model"] if ml_model is None else ml_model
    model_id = model_id.strip()
    if not model_id:
        return "", ""
    eff_cfg: config.Config = {**cfg, "junk": {**cfg["junk"], "ml_model": model_id}}
    sha = ml_scorer.clip_sha256(eff_cfg)
    if not sha:
        msg = f"ml_model {model_id!r} resolved no clip_sha256"
        raise ValueError(msg)
    return model_id, sha


def _copy_original(src: Path, dest: Path) -> tuple[int, str, str]:
    """Copy src -> dest atomically if missing or changed; return `(size_bytes, sha256, pages_digest)`."""
    if not src.is_file():
        msg = f"missing original CBZ on disk: {src}"
        raise FileNotFoundError(msg)
    src_size = src.stat().st_size
    src_sha = sha256_file(src)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not (dest.is_file() and dest.stat().st_size == src_size and sha256_file(dest) == src_sha):
        archive.stream_copy(src, dest)
    digest = archive.digest_or_none(dest)
    if digest is None:
        msg = f"original CBZ has no readable pages: {dest}"
        raise ValueError(msg)
    return src_size, src_sha, digest


_IDENTITY_NUMBER_INDEX = 3  # [scanlator, season, side, number, title]


def _chapter_number(identity_json: str) -> float | None:
    ident = names.read_identity(identity_json)
    num = ident[_IDENTITY_NUMBER_INDEX] if len(ident) > _IDENTITY_NUMBER_INDEX else None
    return None if num is None else float(num)


class _SeriesSnapshot(NamedTuple):
    """All DB rows loaded for 1 series inside the archiver's single read-only snapshot."""

    series_row: db.Row
    source_ids: list[SourceIdEntry]
    fetched: list[FetchedEntry]
    files: list[db.Row]


def _load_series_rows(
    conn: db.Connection, specs: Sequence[SeriesSpec]
) -> tuple[
    dict[int, db.Row],
    dict[int, list[SourceIdEntry]],
    dict[int, list[FetchedEntry]],
    dict[int, list[db.Row]],
    dict[str, tuple[list[OracleDecision], list[OracleDecision]]],
]:
    """Load all DB state for `specs` inside the caller's single read-only snapshot."""
    sids = [s.prod_series_id for s in specs]
    series_rows = {
        int(r["id"]): r
        for r in conn.execute(
            """SELECT s.id, s.name, s.rules_key, s.comicinfo_series, s.localized_name,
                      sc.layout, sc.page_aspect
            FROM series s
            JOIN series_conversion sc ON sc.series_id = s.id
            WHERE s.id = ANY(%s)""",
            (sids,),
        )
    }
    missing = [sid for sid in sids if sid not in series_rows]
    if missing:
        msg = f"series missing from DB or series_conversion: {missing}"
        raise ValueError(msg)

    source_ids: dict[int, list[SourceIdEntry]] = {sid: [] for sid in sids}
    for r in conn.execute(
        """SELECT series_id, source, origin, source_id FROM series_source_id
        WHERE series_id = ANY(%s) ORDER BY series_id, source, origin, source_id""",
        (sids,),
    ):
        source_ids[int(r["series_id"])].append(
            {"source": str(r["source"]), "origin": str(r["origin"]), "source_id": str(r["source_id"])}
        )

    fetched: dict[int, list[FetchedEntry]] = {sid: [] for sid in sids}
    for r in conn.execute(
        """SELECT series_id, source, kind, payload, payload_hash, fetched_at FROM fetched
        WHERE series_id = ANY(%s) ORDER BY series_id, source, kind""",
        (sids,),
    ):
        fetched[int(r["series_id"])].append(
            {
                "source": str(r["source"]),
                "kind": str(r["kind"]),
                "payload": r["payload"],
                "payload_hash": str(r["payload_hash"]),
                "fetched_at": str(r["fetched_at"]),
            }
        )

    files_by_series: dict[int, list[db.Row]] = {}
    for spec in specs:
        if spec.pf_ids is None:
            rows = conn.execute(
                """SELECT id, original, identity, pages_in, pages_out, junk
                FROM published_file
                WHERE series_id = %s AND state = 'confirmed' AND original IS NOT NULL
                ORDER BY id""",
                (spec.prod_series_id,),
            ).fetchall()
        else:
            rows = conn.execute(
                """SELECT id, original, identity, pages_in, pages_out, junk
                FROM published_file
                WHERE series_id = %s AND state = 'confirmed' AND original IS NOT NULL AND id = ANY(%s)
                ORDER BY id""",
                (spec.prod_series_id, list(spec.pf_ids)),
            ).fetchall()
            got = {int(r["id"]) for r in rows}
            absent = [pf_id for pf_id in spec.pf_ids if pf_id not in got]
            if absent:
                msg = f"series {spec.prod_series_id} missing confirmed published_file(s) with original: {absent}"
                raise ValueError(msg)
        if not rows:
            msg = f"series {spec.prod_series_id} has 0 confirmed published_file rows with original"
            raise ValueError(msg)
        files_by_series[spec.prod_series_id] = rows

    rules_keys = [str(series_rows[sid]["rules_key"]) for sid in sids]
    decisions = _load_oracle_decisions(conn, rules_keys)
    return series_rows, source_ids, fetched, files_by_series, decisions


def _load_oracle_decisions(
    conn: db.Connection, rules_keys: Sequence[str]
) -> dict[str, tuple[list[OracleDecision], list[OracleDecision]]]:
    decisions: dict[str, tuple[list[OracleDecision], list[OracleDecision]]] = {rk: ([], []) for rk in rules_keys}
    for r in conn.execute(
        """SELECT d.series_key, dk.key_kind, dk.key_value, d.nature, d.determiner, d.images
        FROM decision d
        JOIN decision_key dk ON dk.decision_id = d.id
        WHERE d.series_key = ANY(%s) AND d.active
        ORDER BY d.id, dk.key_kind, dk.key_value""",
        (list(rules_keys),),
    ):
        entry: OracleDecision = {
            "key_kind": str(r["key_kind"]),
            "key": str(r["key_value"]),
            "nature": str(r["nature"]),
            "determiner": str(r["determiner"]),
        }
        if r["images"] is not None:
            entry["images"] = str(r["images"])
        non_ml, ml_list = decisions[str(r["series_key"])]
        if entry["determiner"] == "ml":
            ml_list.append(entry)
        else:
            non_ml.append(entry)
    return decisions


def _build_series_entry(
    cfg: config.Config,
    out_dir: Path,
    spec: SeriesSpec,
    snap: _SeriesSnapshot,
) -> SeriesEntry:
    """Copy a series' originals and optional naming override; return its Manifest SeriesEntry."""
    srow = snap.series_row
    actual_layout = str(srow["layout"])
    if actual_layout != spec.layout:
        msg = f"series {spec.prod_series_id} layout mismatch: expected {spec.layout!r}, DB has {actual_layout!r}"
        raise ValueError(msg)
    rules_key = str(srow["rules_key"])
    if not rules_key:
        msg = f"series {spec.prod_series_id} has empty rules_key"
        raise ValueError(msg)

    seen_names: set[str] = set()
    chapters: list[ChapterEntry] = []
    for frow in snap.files:
        orig_stored = str(frow["original"])
        src = config.to_local(cfg, orig_stored)
        suw_name = clean_suwayomi_name(src.name)
        filename = suwayomi.chapter_file(None, suw_name)
        if filename in seen_names:
            msg = f"series {spec.prod_series_id} has duplicate Suwayomi chapter filename {filename!r}"
            raise ValueError(msg)
        seen_names.add(filename)
        dest = out_dir / "originals" / f"s{spec.prod_series_id}" / filename
        size_bytes, sha, digest = _copy_original(src, dest)
        chapters.append(
            {
                "orig_pf_id": int(frow["id"]),
                "filename": filename,
                "suwayomi_name": suw_name,
                "scanlator": None,
                "number": _chapter_number(str(frow["identity"])),
                "size_bytes": size_bytes,
                "sha256": sha,
                "pages_digest": digest,
                "pages_in": None if frow["pages_in"] is None else int(frow["pages_in"]),
                "pages_out": None if frow["pages_out"] is None else int(frow["pages_out"]),
                "prod_junk": None if frow["junk"] is None else float(frow["junk"]),
            }
        )

    override_src = config.abs_path(cfg["paths"]["naming_overrides"]) / f"{rules_key}.yaml"
    has_override = override_src.is_file()
    if has_override:
        override_dst = out_dir / "overrides" / f"s{spec.prod_series_id}.yaml"
        override_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(override_src, override_dst)

    return {
        "prod_series_id": spec.prod_series_id,
        "packs": list(spec.packs),
        "name": str(srow["name"]),
        "prod_rules_key": rules_key,
        "comicinfo_series": None if srow["comicinfo_series"] is None else str(srow["comicinfo_series"]),
        "localized_name": None if srow["localized_name"] is None else str(srow["localized_name"]),
        "layout": spec.layout,
        "page_aspect": None if srow["page_aspect"] is None else str(srow["page_aspect"]),
        "has_override": has_override,
        "source_ids": snap.source_ids,
        "fetched": snap.fetched,
        "chapters": chapters,
        "must_catch": list(spec.must_catch),
    }


def _load_carried_expected_new(
    out_dir: Path,
    specs: Sequence[SeriesSpec],
    carry_expected_new_from: Path | None,
) -> dict[str, list[OracleDecision]]:
    """Validate `out_dir` version/carry guards and load carried `expected_new` verdicts."""
    manifest_path = out_dir / MANIFEST_FILE
    if manifest_path.is_file():
        existing_manifest: object = json.loads(manifest_path.read_text(encoding="utf-8"))
        existing_ver = existing_manifest.get("schema_version") if _is_dict(existing_manifest) else None
        if existing_ver != SCHEMA_VERSION:
            msg = (
                f"refusing to overwrite {out_dir} in place: existing {MANIFEST_FILE} has "
                f"schema_version={existing_ver!r} (expected {SCHEMA_VERSION}); archive to a new --out folder"
            )
            raise ValueError(msg)
    out_oracle = out_dir / "knowledge" / ORACLE_FILE
    if carry_expected_new_from is not None:
        if not carry_expected_new_from.is_file():
            msg = f"missing --carry-expected-new-from file: {carry_expected_new_from}"
            raise FileNotFoundError(msg)
        if out_oracle.exists():
            msg = (
                f"refusing --carry-expected-new-from when {out_oracle} already exists "
                "(re-archiving without the flag preserves existing expected_new entries)"
            )
            raise ValueError(msg)
    carry_path = carry_expected_new_from if carry_expected_new_from is not None else out_oracle
    preserved_new, dropped_labels = _existing_expected_new(carry_path)
    selected_keys = {str(s.prod_series_id) for s in specs}
    kept_new = sum(len(preserved_new.get(k, [])) for k in selected_keys)
    skipped_series = sorted(k for k, v in preserved_new.items() if v and k not in selected_keys)
    if kept_new or dropped_labels or skipped_series:
        sys.stdout.write(
            f"Carried expected_new entries: {kept_new} kept, {len(dropped_labels)} legacy unconvertible dropped\n"
        )
        for label in dropped_labels:
            sys.stdout.write(f"  dropped expected_new: {label}\n")
        if skipped_series:
            sys.stdout.write(f"  note: expected_new in unselected series omitted: {', '.join(skipped_series)}\n")
    return preserved_new


def archive_packs(
    cfg: config.Config,
    out_dir: Path,
    *,
    ml_model: str | None = None,
    specs: Sequence[SeriesSpec] = SERIES_SPECS,
    carry_expected_new_from: Path | None = None,
) -> Manifest:
    """Archive originals, frozen metadata, frozen knowledge, and oracle.json into `out_dir` from 1 DB snapshot."""
    model_id, clip_sha = _resolve_clip_sha(cfg, ml_model)
    preserved_new = _load_carried_expected_new(out_dir, specs, carry_expected_new_from)
    out_dir.mkdir(parents=True, exist_ok=True)
    knowledge_dir = out_dir / "knowledge"

    with db.read_only_snapshot(cfg) as conn:
        archived_at = db.now(conn)
        series_rows, source_ids, fetched, files_by_series, decisions = _load_series_rows(conn, specs)
        _export_knowledge(conn, knowledge_dir, clip_sha)

    series_entries: list[SeriesEntry] = []
    packs_map: dict[str, list[int]] = {}
    oracle_series: dict[str, SeriesOracle] = {}
    for spec in specs:
        snap = _SeriesSnapshot(
            series_rows[spec.prod_series_id],
            source_ids[spec.prod_series_id],
            fetched[spec.prod_series_id],
            files_by_series[spec.prod_series_id],
        )
        entry = _build_series_entry(cfg, out_dir, spec, snap)
        series_entries.append(entry)
        for pack in spec.packs:
            packs_map.setdefault(pack, []).append(spec.prod_series_id)
        rk = entry["prod_rules_key"]
        non_ml, ml_list = decisions[rk]
        sid_key = str(spec.prod_series_id)
        oracle_series[sid_key] = {
            "prod_series_id": spec.prod_series_id,
            "prod_rules_key": rk,
            "series_decisions": non_ml,
            "series_ml_decisions": ml_list,
            "expected_new": preserved_new.get(sid_key, []),
        }

    oracle_data: Oracle = {
        "schema_version": SCHEMA_VERSION,
        "archived_at": archived_at,
        "series": oracle_series,
    }
    manifest: Manifest = {
        "schema_version": SCHEMA_VERSION,
        "archived_at": archived_at,
        "ml_model_id": model_id,
        "clip_sha256": clip_sha,
        "packs": packs_map,
        "series": series_entries,
    }
    write_json_atomic(knowledge_dir / ORACLE_FILE, oracle_data)
    write_json_atomic(out_dir / MANIFEST_FILE, manifest)
    return manifest


def _check_copy_file(path: Path) -> str | None:
    if not path.is_file():
        return f"missing {path}"
    with path.open("rb") as f:
        header = f.read(len(_PGCOPY_HEADER))
    if header != _PGCOPY_HEADER:
        return f"invalid PGCOPY binary header in {path}"
    return None


def _verify_knowledge(knowledge_dir: Path) -> list[str]:
    """Verify `columns.txt` (strictly `backup.TABLES`), `embedding_columns.txt`, `.copy` headers, and `oracle.json`."""
    problems: list[str] = []
    col_path = knowledge_dir / COLUMNS_FILE
    if not col_path.is_file():
        problems.append(f"missing {col_path}")
    else:
        tables = [line.partition(": ")[0] for line in col_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if sorted(tables) != sorted(backup.TABLES):
            problems.append(f"{col_path} tables {tables} != {list(backup.TABLES)}")
        problems.extend(
            err for table in backup.TABLES if (err := _check_copy_file(knowledge_dir / f"{table}.copy")) is not None
        )

    emb_col = knowledge_dir / EMBEDDING_COLUMNS_FILE
    emb_copy = knowledge_dir / EMBEDDING_COPY_FILE
    if not emb_col.is_file():
        problems.append(f"missing {emb_col}")
    else:
        emb_line = emb_col.read_text(encoding="utf-8").strip()
        emb_table, sep, emb_cols = emb_line.partition(": ")
        if emb_table != EMBEDDING_TABLE or not sep or not emb_cols.strip():
            problems.append(f"invalid {emb_col}: {emb_line!r}")
    if err := _check_copy_file(emb_copy):
        problems.append(err)

    oracle_path = knowledge_dir / ORACLE_FILE
    if not oracle_path.is_file():
        problems.append(f"missing {oracle_path}")
    else:
        raw: object = json.loads(oracle_path.read_text(encoding="utf-8"))
        if not _is_dict(raw) or raw.get("schema_version") != SCHEMA_VERSION:
            problems.append(f"invalid {oracle_path}")
    return problems


def _verify_chapter(out_dir: Path, sid: int, ch: object) -> list[str]:
    if not _is_dict(ch):
        return [f"s{sid}: invalid chapter entry"]
    fname = ch.get("filename")
    if not isinstance(fname, str):
        return [f"s{sid}: missing chapter filename"]
    path = out_dir / "originals" / f"s{sid}" / fname
    if not path.is_file():
        return [f"s{sid}/{fname}: missing file"]
    problems: list[str] = []
    size = path.stat().st_size
    if size != ch.get("size_bytes"):
        problems.append(f"s{sid}/{fname}: size {size} != {ch.get('size_bytes')}")
    if sha256_file(path) != ch.get("sha256"):
        problems.append(f"s{sid}/{fname}: sha256 mismatch")
    digest = archive.digest_or_none(path)
    if digest != ch.get("pages_digest"):
        problems.append(f"s{sid}/{fname}: pages_digest {digest!r} != {ch.get('pages_digest')!r}")
    return problems


def _verify_series(out_dir: Path, entry: Mapping[object, object]) -> list[str]:
    problems: list[str] = []
    sid = entry.get("prod_series_id")
    if not isinstance(sid, int):
        return [f"invalid prod_series_id: {sid!r}"]
    if entry.get("has_override") and not (out_dir / "overrides" / f"s{sid}.yaml").is_file():
        problems.append(f"s{sid}: missing override YAML")
    chapters = entry.get("chapters")
    if not _is_list(chapters) or not chapters:
        return [*problems, f"s{sid}: missing chapters list"]
    for ch in chapters:
        problems.extend(_verify_chapter(out_dir, sid, ch))
    return problems


def verify(out_dir: Path) -> list[str]:
    """Verify every file, SHA-256, pages_digest, and knowledge artifact under `out_dir`; return error lines."""
    manifest_path = out_dir / MANIFEST_FILE
    if not manifest_path.is_file():
        return [f"missing {manifest_path}"]
    raw: object = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not _is_dict(raw) or raw.get("schema_version") != SCHEMA_VERSION:
        return [f"invalid manifest schema in {manifest_path}"]
    problems: list[str] = _verify_knowledge(out_dir / "knowledge")
    series = raw.get("series")
    if not _is_list(series) or not series:
        return [*problems, f"{manifest_path}: empty or invalid series list"]
    for item in series:
        if not _is_dict(item):
            problems.append(f"{manifest_path}: invalid series entry")
            continue
        problems.extend(_verify_series(out_dir, item))
    return problems


def _parse_must_catch(raw: object, label: str) -> tuple[MustCatch, ...]:
    if not _is_list(raw):
        msg = f"{label}: must_catch must be a list"
        raise ValueError(msg)
    out: list[MustCatch] = []
    for i, item in enumerate(raw):
        if not _is_dict(item):
            msg = f"{label}[{i}]: expected object"
            raise ValueError(msg)
        pf_id = item.get("orig_pf_id")
        kind = item.get("kind")
        note = item.get("note")
        if type(pf_id) is not int or kind not in ("page", "block") or not isinstance(note, str):
            msg = f"{label}[{i}]: requires int orig_pf_id, kind ('page'|'block'), and str note"
            raise ValueError(msg)
        entry: MustCatch = {
            "orig_pf_id": pf_id,
            "kind": "page" if kind == "page" else "block",
            "note": note,
        }
        page_val = item.get("page")
        if type(page_val) is int:
            entry["page"] = page_val
        sig_val = item.get("sig")
        if isinstance(sig_val, str):
            entry["sig"] = sig_val
        span = item.get("row_span")
        if _is_list(span) and all(type(x) is int for x in span):
            entry["row_span"] = [x for x in span if type(x) is int]
        where = item.get("where")
        if where in ("head", "tail"):
            entry["where"] = "head" if where == "head" else "tail"
        out.append(entry)
    return tuple(out)


def load_chapter_specs(path: Path) -> tuple[SeriesSpec, ...]:
    """Load custom `SeriesSpec` entries from a JSON or YAML `--chapters` file."""
    text = path.read_text(encoding="utf-8")
    raw: object = json.loads(text) if path.suffix.lower() == ".json" else yaml.safe_load(text)
    if not _is_list(raw) or not raw:
        msg = f"{path}: expected non-empty list of series specs"
        raise ValueError(msg)
    specs: list[SeriesSpec] = []
    for i, item in enumerate(raw):
        if not _is_dict(item):
            msg = f"{path}[{i}]: expected object"
            raise ValueError(msg)
        sid = item.get("prod_series_id")
        layout = item.get("layout")
        packs_raw = item.get("packs")
        if (
            type(sid) is not int
            or layout not in ("pages", "strip")
            or not _is_list(packs_raw)
            or not packs_raw
            or not all(isinstance(p, str) for p in packs_raw)
        ):
            msg = f"{path}[{i}]: requires int prod_series_id, layout ('pages'|'strip'), and non-empty packs list"
            raise ValueError(msg)
        pf_raw = item.get("pf_ids")
        pf_ids: tuple[int, ...] | None = None
        if pf_raw is not None:
            if not _is_list(pf_raw) or not all(type(p) is int for p in pf_raw):
                msg = f"{path}[{i}]: pf_ids must be null or a list of ints"
                raise ValueError(msg)
            pf_ids = tuple(p for p in pf_raw if type(p) is int)
        mc = _parse_must_catch(item.get("must_catch", []), f"{path}[{i}].must_catch")
        eff_layout: Layout = "pages" if layout == "pages" else "strip"
        specs.append(SeriesSpec(sid, tuple(str(p) for p in packs_raw), eff_layout, pf_ids, mc))
    return tuple(specs)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: archive or verify the E2E regression packs."""
    parser = argparse.ArgumentParser(description="Archive or verify E2E regression packs from a read-only snapshot.")
    parser.add_argument("--config", help="machine config file (default: config.yaml)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="regression archive directory")
    parser.add_argument("--ml-model", default=None, help="override junk.ml_model for embedding export")
    parser.add_argument("--chapters", type=Path, default=None, help="JSON/YAML file of custom SeriesSpec entries")
    parser.add_argument(
        "--carry-expected-new-from",
        type=Path,
        default=None,
        help="carry forward expected_new entries from an existing v1 or v2 oracle.json into the new archive",
    )
    parser.add_argument("--verify-only", action="store_true", help="only verify an existing archive")
    args = parser.parse_args(argv)

    if args.verify_only:
        problems = verify(args.out)
        if problems:
            sys.stderr.write("".join(f"FAIL: {p}\n" for p in problems))
            return 1
        sys.stdout.write(f"OK: verified regression archive at {args.out}\n")
        return 0

    cfg = settings.load(config.load_machine(args.config))
    specs = SERIES_SPECS if args.chapters is None else load_chapter_specs(args.chapters)
    manifest = archive_packs(
        cfg,
        args.out,
        ml_model=args.ml_model,
        specs=specs,
        carry_expected_new_from=args.carry_expected_new_from,
    )
    n_series = len(manifest["series"])
    n_chapters = sum(len(s["chapters"]) for s in manifest["series"])
    total_mb = sum(c["size_bytes"] for s in manifest["series"] for c in s["chapters"]) / 1e6
    sys.stdout.write(
        f"Archived {n_series} series ({n_chapters} chapters, {total_mb:.1f} MB) -> {args.out} "
        f"(ml_model={manifest['ml_model_id'] or 'none'})\n"
    )
    problems = verify(args.out)
    if problems:
        sys.stderr.write("".join(f"FAIL: {p}\n" for p in problems))
        return 1
    sys.stdout.write("OK: post-archive verification passed\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
