"""Isolated end-to-end regression runner for archived manga-pipeline regression packs.

Runs the real `intake` -> `process` (`junk` + `convert`) -> `export` (`comicinfo` + `publish` + `confirm`) Python parts
with real RapidOCR, real ONNX CLIP/LightGBM scorer, and real image tools (or `--fast-convert` fakes) against an
isolated local PostgreSQL scratch database (`mp_test_e2e_<pid>`) and scratch share folder, with `FakeSuwayomi`,
`FakeKavita`, `FakeSources`, `FakeDiscord`, and `block_network` enforced. Always writes a structured Markdown + JSON
run report (stage wall times, ML model version, junk kinds detected, and decision methods used).

Usage, from the project root:
    python -m tests.e2e_regression --pack diverse|targets|all [--fast-convert] [--claude] [--keep-scratch]
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from collections import Counter
from contextlib import closing, contextmanager, nullcontext
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml
from PIL import Image

from manga_pipeline import (
    archive,
    comicinfo,
    config,
    db,
    errors,
    export,
    fleet,
    intake,
    lock,
    names,
    process,
    state,
    workflow,
)
from manga_pipeline.clients import suwayomi as suwayomi_client
from manga_pipeline.convert import image as convert_image
from manga_pipeline.convert import plan as convert_plan
from manga_pipeline.convert import tools as convert_tools
from manga_pipeline.convert import vship as convert_vship
from manga_pipeline.db import sql
from manga_pipeline.junk import auto_rules, candidates, marks, ml_scorer, ocr, page_units, review, settle, store
from manga_pipeline.metadata import ids as metadata_ids
from scripts import archive_regression_packs as archiver

from tests import real_load
from tests.builders import settle as settle_mtime
from tests.conftest import block_network
from tests.fakes import convert as fake_convert
from tests.fakes.discord import FakeDiscord
from tests.fakes.kavita import FakeKavita
from tests.fakes.sources import FakeSources, fake_sources
from tests.fakes.suwayomi import FakeSuwayomi

if TYPE_CHECKING:
    from collections.abc import Generator, Mapping, Sequence

LIBRARY_ID = 4
LOGIN = {"host": "localhost", "port": 5432, "user": "mp_test", "password": "mp_test"}
TOOLS = ("avifenc", "jpegtran", "oxipng", "vship")
TOKEN_ENV = f"{config.ENV_PREFIX}_JUNK_CLAUDE_TOKEN"
MAX_PROCESS_ROUNDS = 8
MAX_EXPORT_ROUNDS = 3
MIN_STRIP_HEIGHT_PX = 1500
STRIP_KINDS = frozenset({"block", "probe", "piece"})
DEFAULT_REPORT_DIR = config.ROOT / "state" / "e2e-reports"


class E2EAssertionError(AssertionError):
    """An end-to-end regression assertion failed."""

    def __init__(self, message: str, *, report: dict[str, Any] | None = None) -> None:
        """Initialize an assertion error with an optional partial run report."""
        super().__init__(message)
        self.report = report


class UnmatchedCandidateError(E2EAssertionError):
    """An open junk candidate had no matching verdict in oracle.json."""


@dataclass(frozen=True)
class RunOptions:
    """Options controlling an isolated E2E regression run."""

    pack: str | None = None
    series_tokens: tuple[str, ...] = ()
    ml_model: str | None = None
    fast_convert: bool = False
    use_claude: bool = False
    claude_token: str | None = None
    record_oracle_path: Path | None = None
    keep_scratch: bool = False
    db_name: str | None = None
    enforce_network_guard: bool = True


@dataclass(frozen=True)
class _Fakes:
    """In-process fakes and ID mappings for 1 E2E run."""

    suwayomi: FakeSuwayomi
    kavita: FakeKavita
    sources: FakeSources
    discord: FakeDiscord
    manga_to_prod: dict[int, int]
    suw_ch_to_pf: dict[int, int]


@dataclass
class _OracleState:
    """Mutable state carried across process rounds when resolving candidates from oracle.json."""

    oracle_data: Mapping[str, Any]
    scratch_to_prod: Mapping[str, int]
    applied_cuts: set[str]
    record_oracle_path: Path | None


@dataclass
class _CandidateSpy:
    """Captured `candidates.select` picks across a run (both `semantic_only` and trigger stats)."""

    semantic_only: set[tuple[str, str, str]] = field(default_factory=set)
    picked: dict[tuple[str, str, str], dict[str, Any]] = field(default_factory=dict)


@dataclass
class _StageTimings:
    """Wall-clock seconds spent in each stage of an E2E run."""

    seed: float = 0.0
    intake: float = 0.0
    process: float = 0.0
    export: float = 0.0
    verify: float = 0.0
    total: float = 0.0
    process_rounds: list[dict[str, Any]] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "seed_seconds": round(self.seed, 2),
            "intake_seconds": round(self.intake, 2),
            "process_seconds": round(self.process, 2),
            "export_seconds": round(self.export, 2),
            "verify_seconds": round(self.verify, 2),
            "total_seconds": round(self.total, 2),
            "process_rounds": list(self.process_rounds),
        }


def _log(message: str) -> None:
    sys.stdout.write(f"[e2e] {message}\n")
    sys.stdout.flush()


def _placeholder_jpeg() -> bytes:
    """Return a valid non-uniform 100x150 RGB JPEG for offline cover fetches."""
    im = Image.new("RGB", (100, 150), (40, 80, 140))
    im.paste((180, 110, 60), (0, 75, 100, 150))
    out = io.BytesIO()
    im.save(out, "JPEG", quality=85)
    return out.getvalue()


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _series_source_ids(series_entry: Mapping[str, Any]) -> dict[str, str]:
    """Return `{source: source_id}` using first-seen precedence across `source_ids`."""
    sids: dict[str, str] = {}
    for row in series_entry.get("source_ids", []):
        sids.setdefault(str(row["source"]), str(row["source_id"]))
    return sids


def _admitted_rules_key(series_entry: Mapping[str, Any]) -> str:
    """Return the rules_key `admit.run` will choose for an archived series."""
    preferred = series_entry.get("comicinfo_series") or series_entry["name"]
    return names.folder_name(str(preferred))


def select_series(
    manifest: Mapping[str, Any],
    *,
    pack: str | None = None,
    series_tokens: Sequence[str] = (),
) -> list[dict[str, Any]]:
    """Select series entries from manifest by `--pack` or `--series` tokens (`s105` or `105`)."""
    all_series: list[dict[str, Any]] = list(manifest["series"])
    if series_tokens:
        wanted: set[int] = set()
        for tok in series_tokens:
            clean = tok.strip().lower().removeprefix("s")
            if not clean.isdigit():
                msg = f"invalid --series token {tok!r}: expected s<id> or <id>"
                raise ValueError(msg)
            wanted.add(int(clean))
        selected = [s for s in all_series if int(s["prod_series_id"]) in wanted]
        got = {int(s["prod_series_id"]) for s in selected}
        missing = sorted(wanted - got)
        if missing:
            msg = f"series id(s) not in manifest: {missing}"
            raise ValueError(msg)
        return selected
    if pack in (None, "all"):
        return all_series
    packs_map: Mapping[str, list[int]] = manifest.get("packs", {})
    if pack not in packs_map:
        msg = f"unknown pack {pack!r}: available {sorted(packs_map)}"
        raise ValueError(msg)
    ids = set(packs_map[pack])
    return [s for s in all_series if int(s["prod_series_id"]) in ids]


def e2e_scratch_config(
    machine_cfg: config.Config,
    scratch_dir: Path,
    *,
    db_name: str,
    ml_model: str,
) -> tuple[config.Config, Path]:
    """Write a complete isolated scratch config.yaml under `scratch_dir`; return `(cfg, cfg_path)`."""
    share = scratch_dir / "share"
    paths_map = {
        "downloads": share / "downloads",
        "library": share / "library",
        "staging": share / "staging",
        "retention": share / "retention",
        "candidates": share / "candidates",
        "covers": share / "covers",
        "scratch": scratch_dir / "scratch",
        "naming_overrides": scratch_dir / "overrides",
    }
    for folder in paths_map.values():
        folder.mkdir(parents=True, exist_ok=True)
    (paths_map["downloads"] / suwayomi_client.MANGAS_FOLDER).mkdir(parents=True, exist_ok=True)
    (scratch_dir / "logs").mkdir(parents=True, exist_ok=True)

    ml_models_path = str(config.abs_path(machine_cfg["paths"]["ml_models"]))
    raw: dict[str, Any] = yaml.safe_load((config.ROOT / "config.yaml.example").read_text(encoding="utf-8"))
    raw["database"].update({**LOGIN, "name": db_name})
    for key, folder in paths_map.items():
        raw["paths"][key] = folder.as_posix()
    raw["paths"]["ml_models"] = Path(ml_models_path).as_posix()
    raw["paths"]["kavita_path_map"] = {"/kavita": share.as_posix()}
    raw["logging"]["dir"] = (scratch_dir / "logs").as_posix()
    raw["kavita"]["library_id"] = LIBRARY_ID
    raw["preflight"]["min_free_mb"] = 0
    raw["preflight"]["min_share_free_mb"] = 0
    raw["convert"]["min_scratch_free_mb"] = 0
    raw["junk"]["ml_model"] = ml_model
    raw["junk"]["ml_auto_junk"] = True
    raw["junk"]["ocr_device"] = machine_cfg["junk"]["ocr_device"]
    raw["junk"]["ocr_workers"] = machine_cfg["junk"]["ocr_workers"]
    raw["junk"]["claude_path"] = machine_cfg["junk"]["claude_path"]
    raw["junk"]["claude_model"] = machine_cfg["junk"]["claude_model"]
    tools_cfg = machine_cfg["tools"]
    for name in TOOLS:
        raw["tools"][name] = Path(config.abs_path(tools_cfg[name])).as_posix()

    cfg_path = scratch_dir / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    return real_load(cfg_path, env={}), cfg_path


def drop_database(cfg: config.Config) -> None:
    """Drop an isolated `mp_test_*` scratch database; refuses any non-test database name."""
    db_name = cfg["database"]["name"]
    if not db_name.startswith("mp_test_"):
        msg = f"refusing to drop non-test database {db_name!r}"
        raise ValueError(msg)
    with closing(db.open_connection(cfg, db.MAINTENANCE_DATABASE)) as conn:
        conn.execute(sql.SQL("DROP DATABASE IF EXISTS {}").format(sql.Identifier(db_name)))


def restore_legacy(conn: db.Connection, folder: Path) -> dict[str, int]:
    """Temporary B1 legacy-pack restore over junk_* tables (removed in Phase 5)."""
    tables = archiver.LEGACY_TABLES
    col_path = folder / archiver.COLUMNS_FILE
    if not col_path.is_file():
        msg = f"{folder} is no legacy junk backup: it holds no {archiver.COLUMNS_FILE}"
        raise errors.Refused(msg)
    wanted: dict[str, list[str]] = {}
    for line in col_path.read_text(encoding="utf-8").splitlines():
        table, _, names = line.partition(": ")
        wanted[table] = names.split(", ")
    if sorted(wanted) != sorted(tables) or any(not (folder / f"{t}.copy").is_file() for t in tables):
        msg = f"{folder} is no legacy junk backup of {', '.join(tables)}"
        raise errors.Refused(msg)
    with db.transaction(conn):
        for table in tables:
            if conn.execute(sql.SQL("SELECT 1 FROM {} LIMIT 1").format(sql.Identifier(table))).fetchone():
                msg = f"{table} holds rows: legacy backup restores only into empty tables"
                raise errors.Refused(msg)
        counts: dict[str, int] = {}
        for table in tables:
            query = sql.SQL("COPY {} ({}) FROM STDIN (FORMAT binary)").format(
                sql.Identifier(table), sql.SQL(", ").join(map(sql.Identifier, wanted[table]))
            )
            with (folder / f"{table}.copy").open("rb") as src, conn.cursor().copy(query) as copy:
                while data := src.read(1 << 20):
                    copy.write(data)
            counts[table] = db.one_row(conn, sql.SQL("SELECT count(*) FROM {}").format(sql.Identifier(table)), ())[0]
        for table in ("junk_act", "junk_decision"):
            conn.execute(
                sql.SQL("SELECT setval(pg_get_serial_sequence(%s, 'id'), max(id)) FROM {} HAVING count(*) > 0").format(
                    sql.Identifier(table)
                ),
                (table,),
            )
    return counts


def _restore_knowledge(
    conn: db.Connection,
    knowledge_dir: Path,
    strip_rules_keys: Sequence[str],
) -> dict[str, int]:
    """Restore frozen junk tables + embeddings, then strip target series rows (and orphaned embeddings)."""
    counts = restore_legacy(conn, knowledge_dir)

    emb_col_path = knowledge_dir / archiver.EMBEDDING_COLUMNS_FILE
    emb_copy_path = knowledge_dir / archiver.EMBEDDING_COPY_FILE
    line = emb_col_path.read_text(encoding="utf-8").strip()
    table, _, cols_raw = line.partition(": ")
    if table != archiver.EMBEDDING_TABLE:
        msg = f"{emb_col_path}: expected {archiver.EMBEDDING_TABLE!r}, got {table!r}"
        raise ValueError(msg)
    cols = cols_raw.split(", ")
    with db.transaction(conn):
        query = sql.SQL("COPY {} ({}) FROM STDIN (FORMAT binary)").format(
            sql.Identifier(archiver.EMBEDDING_TABLE),
            sql.SQL(", ").join(map(sql.Identifier, cols)),
        )
        with emb_copy_path.open("rb") as src, conn.cursor().copy(query) as copy:
            while chunk := src.read(1 << 20):
                copy.write(chunk)

        keys = list(strip_rules_keys)
        if keys:
            conn.execute(
                """DELETE FROM junk_decision_embedding
                WHERE images IN (SELECT images FROM junk_decision WHERE series_key = ANY(%s) AND images IS NOT NULL)
                  AND images NOT IN (
                      SELECT images FROM junk_decision WHERE NOT (series_key = ANY(%s)) AND images IS NOT NULL
                  )""",
                (keys, keys),
            )
            conn.execute(
                "DELETE FROM junk_act_row WHERE decision IN (SELECT id FROM junk_decision WHERE series_key = ANY(%s))",
                (keys,),
            )
            conn.execute(
                """UPDATE junk_decision SET superseded_by = NULL
                WHERE series_key = ANY(%s)
                   OR superseded_by IN (SELECT id FROM junk_decision WHERE series_key = ANY(%s))""",
                (keys, keys),
            )
            conn.execute("DELETE FROM junk_decision WHERE series_key = ANY(%s)", (keys,))
            conn.execute("DELETE FROM junk_seen WHERE series_key = ANY(%s)", (keys,))
            conn.execute("DELETE FROM junk_watermark WHERE series_key = ANY(%s)", (keys,))

        counts[archiver.EMBEDDING_TABLE] = int(
            db.one_row(conn, sql.SQL("SELECT count(*) FROM {}").format(sql.Identifier(archiver.EMBEDDING_TABLE)), ())[0]
        )
        counts["junk_decision"] = int(db.one_row(conn, "SELECT count(*) FROM junk_decision", ())[0])
    return counts


def _wire_mangabaka_and_mu(
    sources: FakeSources,
    title: str,
    sids: Mapping[str, str],
    fetched_map: Mapping[tuple[str, str], Any],
) -> None:
    mb_id = sids.get("mangabaka")
    mb_payload = fetched_map.get(("mangabaka", "series"))
    if mb_id and mb_payload is not None:
        sources.mangabaka.records[("series", mb_id)] = mb_payload
        sources.mangabaka.results.setdefault(title, []).append(mb_payload)
        if "anilist" in sids:
            sources.mangabaka.records[("anilist", sids["anilist"])] = mb_payload
        if "mangaupdates" in sids:
            mu_b36 = metadata_ids.to_base36(int(sids["mangaupdates"]), 7)
            sources.mangabaka.records[("manga-updates", mu_b36)] = mb_payload

    mu_id = sids.get("mangaupdates")
    mu_payload = fetched_map.get(("mangaupdates", "series"))
    if mu_id and mu_payload is not None:
        sources.mangaupdates.records[("series", mu_id)] = mu_payload
        sources.mangaupdates.results.setdefault(title, []).append(mu_payload)


def _wire_anilist(
    sources: FakeSources,
    title: str,
    sids: Mapping[str, str],
    fetched_map: Mapping[tuple[str, str], Any],
    cover_bytes: bytes,
) -> None:
    al_id = sids.get("anilist")
    al_payload = fetched_map.get(("anilist", "media"))
    if not (al_id and al_payload is not None):
        return
    sources.anilist.records[("media", al_id)] = al_payload
    sources.anilist.results.setdefault(title, []).append(al_payload)
    cover_obj = al_payload.get("coverImage") if isinstance(al_payload, dict) else None
    if isinstance(cover_obj, dict):
        for url_key in ("extraLarge", "large", "medium"):
            url = cover_obj.get(url_key)
            if isinstance(url, str) and url:
                sources.anilist.images[url] = cover_bytes


def _cover_filenames(md_manga: object, md_covers: object) -> list[str]:
    found: list[str] = []
    if isinstance(md_manga, dict):
        for rel in md_manga.get("relationships", []):
            attrs = rel.get("attributes") if isinstance(rel, dict) else None
            if isinstance(attrs, dict) and rel.get("type") == "cover_art" and isinstance(attrs.get("fileName"), str):
                found.append(attrs["fileName"])
    if isinstance(md_covers, list):
        for item in md_covers:
            if not isinstance(item, dict):
                continue
            attrs = item.get("attributes")
            fname = item.get("fileName") or (attrs.get("fileName") if isinstance(attrs, dict) else None)
            if isinstance(fname, str) and fname:
                found.append(fname)
    return found


def _wire_mangadex(
    sources: FakeSources,
    title: str,
    sids: Mapping[str, str],
    fetched_map: Mapping[tuple[str, str], Any],
    cover_bytes: bytes,
) -> None:
    md_id = sids.get("mangadex")
    if not md_id:
        return
    for kind in ("manga", "aggregate", "covers", "chapters", "latest"):
        payload = fetched_map.get(("mangadex", kind))
        if payload is not None:
            sources.mangadex.records[(kind, md_id)] = payload
    md_manga = fetched_map.get(("mangadex", "manga"))
    if isinstance(md_manga, dict):
        sources.mangadex.results.setdefault(title, []).append(md_manga)
    for fname in _cover_filenames(md_manga, fetched_map.get(("mangadex", "covers"))):
        sources.mangadex.images[(md_id, fname)] = cover_bytes


def _platform_episodes(payload: Mapping[str, Any]) -> list[tuple[int, str, str | None, int | None]]:
    return [
        (int(ep["number"]), str(ep["raw_title"]), ep.get("date"), ep.get("id")) for ep in payload.get("episodes", [])
    ]


def wire_platforms(sources: FakeSources, fetched_map: Mapping[tuple[str, str], Any]) -> None:
    """Reconstruct `FakeTapas` and `FakeWebtoons` records from frozen `PlatformList` payloads."""
    for (src, _kind), payload in fetched_map.items():
        if not isinstance(payload, dict):
            continue
        ref = payload.get("ref")
        if not isinstance(ref, str) or not ref:
            continue
        if src == "tapas":
            series_id = payload.get("series_id")
            if isinstance(series_id, str) and series_id:
                items = _platform_episodes(payload)
                sources.tapas.records[("series_id", ref)] = series_id
                sources.tapas.records[("episodes", series_id)] = (items, len(items))
        elif src == "webtoons":
            items = _platform_episodes(payload)
            coverage = payload.get("coverage")
            app_only = isinstance(coverage, dict) and coverage.get("reason") == "app-only"
            sources.webtoons.records[("episodes", ref)] = items
            sources.webtoons.records[("app_only", ref)] = app_only


def _wire_series_sources(
    sources: FakeSources,
    series_entry: Mapping[str, Any],
    sids: Mapping[str, str],
    cover_bytes: bytes,
) -> None:
    """Populate `FakeSources` with all frozen `fetched` records, `by_source`, search results, and cover JPEGs."""
    title = str(series_entry["name"])
    fetched_map: dict[tuple[str, str], Any] = {
        (str(f["source"]), str(f["kind"])): f["payload"] for f in series_entry.get("fetched", [])
    }
    _wire_mangabaka_and_mu(sources, title, sids, fetched_map)
    _wire_anilist(sources, title, sids, fetched_map, cover_bytes)
    _wire_mangadex(sources, title, sids, fetched_map, cover_bytes)
    wire_platforms(sources, fetched_map)


def _populate_fakes(
    cfg: config.Config,
    selected_series: Sequence[Mapping[str, Any]],
    regression_dir: Path,
) -> _Fakes:
    """Build and populate all 4 offline fakes from archived manifest + originals (verifying SHA-256 on copy)."""
    mangas_root = config.abs_path(cfg["paths"]["downloads"]) / suwayomi_client.MANGAS_FOLDER
    overrides_dir = config.abs_path(cfg["paths"]["naming_overrides"])
    suw = FakeSuwayomi(mangas_root)
    kav = FakeKavita({LIBRARY_ID: "/kavita/library"}, cfg["paths"]["kavita_path_map"])
    srcs = fake_sources()
    disc = FakeDiscord()

    source_id = suw.add_source("Regression")
    cover_bytes = _placeholder_jpeg()
    manga_to_prod: dict[int, int] = {}
    suw_ch_to_pf: dict[int, int] = {}

    for entry in selected_series:
        prod_sid = int(entry["prod_series_id"])
        manga_id = suw.add_manga(str(entry["name"]), source_id)
        suw.thumbnails[manga_id] = cover_bytes
        manga_to_prod[manga_id] = prod_sid

        sids = _series_source_ids(entry)
        if "anilist" in sids:
            suw.add_tracker(manga_id, 2, sids["anilist"])
        if "mangaupdates" in sids:
            suw.add_tracker(manga_id, 7, sids["mangaupdates"])

        _wire_series_sources(srcs, entry, sids, cover_bytes)

        if entry.get("has_override"):
            src_ov = regression_dir / "overrides" / f"s{prod_sid}.yaml"
            shutil.copy2(src_ov, overrides_dir / f"{_admitted_rules_key(entry)}.yaml")

        for ch in entry["chapters"]:
            src_cbz = regression_dir / "originals" / f"s{prod_sid}" / str(ch["filename"])
            if not src_cbz.is_file():
                msg = f"missing archived original CBZ: {src_cbz}"
                raise FileNotFoundError(msg)
            expected_sha = ch.get("sha256")
            if isinstance(expected_sha, str) and expected_sha:
                actual_sha = archiver.sha256_file(src_cbz)
                if actual_sha != expected_sha:
                    msg = f"SHA-256 mismatch on archived original {src_cbz}: got {actual_sha}, expected {expected_sha}"
                    raise E2EAssertionError(msg)
            cid = suw.add_chapter(
                manga_id,
                str(ch["suwayomi_name"]),
                ch.get("scanlator"),
                ch.get("number"),
            )
            dst = suw.path(cid)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_cbz, dst)
            settle_mtime(dst)
            suw.chapter_rows[cid]["isDownloaded"] = True
            suw_ch_to_pf[cid] = int(ch["orig_pf_id"])

    return _Fakes(suw, kav, srcs, disc, manga_to_prod, suw_ch_to_pf)


@contextmanager
def _fast_convert_patch() -> Generator[None]:
    """Patch only convert execution helpers (leaving `fleet.tool_versions` and real binaries untouched)."""
    orig_run = convert_tools.run
    orig_pool = convert_image.pool
    orig_scorer = convert_vship.Scorer
    convert_tools.run = fake_convert.fake_run
    convert_image.pool = fake_convert.PicklingPool
    convert_vship.Scorer = fake_convert.FakeScorer
    try:
        yield
    finally:
        convert_tools.run = orig_run
        convert_image.pool = orig_pool
        convert_vship.Scorer = orig_scorer


@contextmanager
def _spy_candidates(spy: _CandidateSpy) -> Generator[None]:
    """Wrap `candidates.select` to capture every pick's `kind`, `reason`, and `semantic_only` flag."""
    real_select = candidates.select

    def _wrapped(conn, series_key, undecided, words, *, semantic=None):
        picks = real_select(conn, series_key, undecided, words, semantic=semantic)
        for pick in picks:
            ident = (str(series_key), str(pick["kind"]), str(pick["key"]))
            if pick.get("semantic_only"):
                spy.semantic_only.add(ident)
            rec = spy.picked.setdefault(
                ident,
                {"kind": str(pick["kind"]), "reasons": set(), "semantic_only": False},
            )
            if pick.get("reason"):
                rec["reasons"].add(str(pick["reason"]))
            if pick.get("semantic_only"):
                rec["semantic_only"] = True
        return picks

    candidates.select = _wrapped
    try:
        yield
    finally:
        candidates.select = real_select


@contextmanager
def _workflow_progress_logging() -> Generator[None]:
    """Attach a concise INFO stream handler to `manga_pipeline.workflow` so long runs report per-chapter progress."""
    logger = logging.getLogger("manga_pipeline.workflow")
    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(logging.INFO)
    handler.setFormatter(logging.Formatter("[e2e:wf] %(message)s"))
    prev_level = logger.level
    logger.addHandler(handler)
    if prev_level == logging.NOTSET or prev_level > logging.INFO:
        logger.setLevel(logging.INFO)
    try:
        yield
    finally:
        logger.removeHandler(handler)
        handler.close()
        logger.setLevel(prev_level)


@contextmanager
def _network_guard() -> Generator[None]:
    """Apply `block_network` for the duration of the E2E run and restore socket functions afterwards."""
    saved: list[tuple[object, str, object]] = []

    def _patch(obj: object, attr: str, value: object) -> None:
        saved.append((obj, attr, getattr(obj, attr)))
        setattr(obj, attr, value)

    block_network(_patch)
    try:
        yield
    finally:
        for obj, attr, orig in reversed(saved):
            setattr(obj, attr, orig)


def _run_part(cfg: config.Config, part_module: Any, fakes: _Fakes) -> None:
    """Run 1 pipeline part with a fresh `workflow.Context` (so `KavitaCache` never goes stale)."""
    part = part_module.__name__.rsplit(".", 1)[1]
    fakes.kavita.refused = None
    with closing(db.connect(cfg)) as conn, lock.held(conn, cfg, [workflow.owner(part)], lock.SHARED):
        ctx = workflow.Context(
            cfg,
            conn,
            part,
            owner=workflow.owner(part),
            suwayomi=fakes.suwayomi,
            kavita=fakes.kavita,
            sources=fakes.sources,
            discord=fakes.discord,
        )
        workflow.run_part(ctx, part_module.work)


def _match_oracle_entry(
    kind: str,
    key: str,
    ser_oracle: Mapping[str, Any],
) -> dict[str, Any] | None:
    """Find the first matching oracle verdict in `expected_new` -> `series_decisions` -> `series_ml_decisions`."""
    unit = store.parse_key(kind, key)
    deciding = store.DECIDING.get(kind, (kind,))
    for bucket in ("expected_new", "series_decisions", "series_ml_decisions"):
        for dec in ser_oracle.get(bucket, []):
            if dec["kind"] not in deciding:
                continue
            try:
                parsed = store.parse_key(dec["kind"], dec["key"])
            except ValueError:
                continue
            if store.matches(parsed, unit):
                return dict(dec)
    return None


def _apply_matched_candidate(
    conn: db.Connection,
    row: db.Row,
    hit: Mapping[str, Any],
    *,
    at: str,
    bundled: set[int],
) -> bool:
    """Apply 1 matched oracle verdict; return True if a chained decision needs `settle.run`."""
    if hit.get("chain"):
        dec_row: store.Decision = {
            "series_key": str(row["series_key"]),
            "kind": str(row["kind"]),
            "key": str(row["key"]),
            "verdict": str(hit["verdict"]),
            "decider": "human",
            "decided_at": at,
            "source": "e2e-oracle",
            "images": str(row["folder"]),
            "chain": str(hit["chain"]),
            "bundle": bool(hit.get("bundle", False) or int(row["id"]) in bundled),
        }
        with db.transaction(conn):
            store.upsert(conn, [dec_row])
        return True
    review.decide(conn, [int(row["id"])], str(hit["verdict"]), None, at)
    return False


def _apply_series_cuts(
    conn: db.Connection,
    unmatched: Sequence[Mapping[str, Any]],
    ostate: _OracleState,
    at: str,
) -> set[str]:
    """Record each unmatched strip series' oracle `cut` decisions at most once; return newly settled series keys."""
    settled: set[str] = set()
    for item in unmatched:
        sk = str(item["scratch_rules_key"])
        prod_sid = item["prod_series_id"]
        if item["kind"] not in STRIP_KINDS or sk in ostate.applied_cuts or prod_sid is None:
            continue
        ser_oracle = ostate.oracle_data.get("series", {}).get(str(prod_sid), {})
        cuts = [d for d in ser_oracle.get("series_decisions", []) if d["kind"] == "cut"]
        if not cuts:
            continue
        cut_rows: list[store.Decision] = [
            {
                "series_key": sk,
                "kind": "cut",
                "key": str(c["key"]),
                "verdict": str(c["verdict"]),
                "decider": "human",
                "decided_at": at,
                "source": "e2e-oracle",
                "chain": None if c.get("chain") is None else str(c["chain"]),
                "credit": bool(c.get("credit", False)),
            }
            for c in cuts
        ]
        with db.transaction(conn):
            store.upsert(conn, cut_rows)
        ostate.applied_cuts.add(sk)
        settled.add(sk)
    return settled


def _resolve_candidates_oracle(conn: db.Connection, cfg: config.Config, ostate: _OracleState) -> None:
    """Resolve open candidates from `oracle.json`, or fail fast naming unmatched candidates."""
    open_rows = review.listing(conn, cfg, everything=True)
    if not open_rows:
        return

    at = db.now(conn)
    bundled = {cid for group in candidates.bundles(conn) for cid in group}
    acted = False
    settled_series: set[str] = set()
    unmatched: list[dict[str, Any]] = []

    for row in open_rows:
        sk = str(row["series_key"])
        prod_sid = ostate.scratch_to_prod.get(sk)
        ser_oracle = ostate.oracle_data.get("series", {}).get(str(prod_sid), {}) if prod_sid is not None else {}
        hit = _match_oracle_entry(str(row["kind"]), str(row["key"]), ser_oracle)
        if hit is None:
            unmatched.append(
                {
                    "prod_series_id": prod_sid,
                    "scratch_rules_key": sk,
                    "candidate_id": int(row["id"]),
                    "kind": str(row["kind"]),
                    "key": str(row["key"]),
                    "reason": str(row["reason"]),
                    "folder": str(row["folder"]),
                }
            )
            continue
        if _apply_matched_candidate(conn, row, hit, at=at, bundled=bundled):
            settled_series.add(sk)
        acted = True

    cut_settled = _apply_series_cuts(conn, unmatched, ostate, at)
    settled_series |= cut_settled
    if cut_settled:
        acted = True

    if settled_series:
        strip_open = [
            int(r["id"])
            for r in review.listing(conn, cfg, everything=True)
            if str(r["series_key"]) in settled_series and str(r["kind"]) in STRIP_KINDS
        ]
        if strip_open:
            settle.run(conn, strip_open, None)
        return

    if unmatched and not acted:
        if ostate.record_oracle_path is not None:
            archiver.write_json_atomic(ostate.record_oracle_path, {"unmatched": unmatched})
            _log(f"Wrote {len(unmatched)} unmatched candidate(s) to {ostate.record_oracle_path}")
        first = unmatched[0]
        msg = (
            f"{len(unmatched)} unmatched candidate(s); first: series s{first['prod_series_id']} "
            f"({first['scratch_rules_key']!r}) cid={first['candidate_id']} kind={first['kind']} "
            f"reason={first['reason']!r} folder={first['folder']}"
        )
        raise UnmatchedCandidateError(msg)


def _run_claude_review(cfg: config.Config, cfg_path: Path, token: str) -> None:
    """Invoke `python -m manga_pipeline.cli --config <cfg_path> junk review` and check for unsure/stuck outcomes."""
    prefix = f"{config.ENV_PREFIX}_"
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith(prefix)} | {TOKEN_ENV: token}
    res = subprocess.run(
        [sys.executable, "-m", "manga_pipeline.cli", "--config", str(cfg_path), "junk", "review"],
        env=env,
        cwd=config.ROOT,
        check=False,
    )
    if res.returncode != 0:
        msg = f"junk review exited with status {res.returncode}"
        raise E2EAssertionError(msg)
    limit = int(cfg["junk"]["review_limit"])
    with closing(db.connect(cfg)) as conn:
        stuck = conn.execute(
            """SELECT id, series_key, kind, verdict, reviews
            FROM junk_candidate
            WHERE verdict = 'unsure' OR reviews >= %s""",
            (limit,),
        ).fetchall()
    if stuck:
        sample = [dict(r) for r in stuck[:5]]
        msg = f"junk review left {len(stuck)} unsure/stuck candidate(s): {sample}"
        raise E2EAssertionError(msg)


def strip_span_covered(
    removed: Sequence[Mapping[str, Any]],
    row_span: Sequence[int],
    *,
    min_fraction: float = 0.8,
) -> bool:
    """Return whether the union of `strip_removed` intervals covers at least `min_fraction` of `[start, end)`."""
    start, end = int(row_span[0]), int(row_span[1])
    total = end - start
    if total <= 0:
        return False
    clipped = sorted(
        (max(start, int(rng["start"])), min(end, int(rng["end"])))
        for rng in removed
        if int(rng["end"]) > start and int(rng["start"]) < end
    )
    covered = 0
    cur_s, cur_e = 0, 0
    for s, e in clipped:
        if s >= cur_e:
            covered += cur_e - cur_s
            cur_s, cur_e = s, e
        elif e > cur_e:
            cur_e = e
    covered += cur_e - cur_s
    return covered / total >= min_fraction


def _check_one_must_catch(
    conn: db.Connection,
    sid: int,
    mc: Mapping[str, Any],
    pf_to_chapter: Mapping[int, int],
) -> str | None:
    orig_pf_id = int(mc["orig_pf_id"])
    ch_id = pf_to_chapter.get(orig_pf_id)
    if ch_id is None:
        return f"s{sid} pf={orig_pf_id}: no scratch chapter found"
    row = conn.execute("SELECT edit FROM chapter_edit WHERE chapter_id = %s", (ch_id,)).fetchone()
    if row is None:
        return f"s{sid} pf={orig_pf_id} (ch={ch_id}): no chapter_edit row"
    edit = convert_plan.check_edit(str(row["edit"]))
    if mc["kind"] == "page":
        page_idx = int(mc["page"])
        if page_idx not in edit["drop_pages"]:
            return (
                f"s{sid} pf={orig_pf_id} (ch={ch_id}): target page {page_idx} passed clean "
                f"(drop_pages={edit['drop_pages']}, bands={edit['bands']})"
            )
        return None

    removed = edit["strip_removed"]
    sig_val = mc.get("sig")
    matched = False
    if isinstance(sig_val, str) and sig_val:
        target_key = store.parse_key("block", sig_val)
        matched = any(
            isinstance((h := rng.get("hash")), str) and store.matches(target_key, store.parse_key("block", h))
            for rng in removed
        )
    if not matched and isinstance(mc.get("row_span"), list) and len(mc["row_span"]) == 2:
        matched = strip_span_covered(removed, mc["row_span"])
    if not matched:
        return (
            f"s{sid} pf={orig_pf_id} (ch={ch_id}): target strip block {sig_val} "
            f"({mc.get('where')}, {mc.get('note')}) not removed (strip_removed={len(removed)})"
        )
    return None


def _check_must_catch(
    conn: db.Connection,
    selected_series: Sequence[Mapping[str, Any]],
    suw_ch_to_pf: Mapping[int, int],
) -> None:
    """Verify every `must_catch` unit in selected series was removed in `chapter_edit`."""
    pf_to_chapter: dict[int, int] = {}
    for r in conn.execute("SELECT id, suwayomi_chapter_id FROM chapter WHERE suwayomi_chapter_id IS NOT NULL"):
        scid = int(r["suwayomi_chapter_id"])
        if scid in suw_ch_to_pf:
            pf_to_chapter[suw_ch_to_pf[scid]] = int(r["id"])

    failures = [
        err
        for entry in selected_series
        for mc in entry.get("must_catch", [])
        if (err := _check_one_must_catch(conn, int(entry["prod_series_id"]), mc, pf_to_chapter)) is not None
    ]
    if failures:
        raise E2EAssertionError("must_catch failures:\n  " + "\n  ".join(failures))


def check_semantic_only_safety(conn: db.Connection, captured: set[tuple[str, str, str]]) -> None:
    """Assert 0 `semantic_only` units entered `junk_decision (decider='ml')` and all ML-scored ones are `held`."""
    if not captured:
        return
    ml_rows = conn.execute(
        "SELECT series_key, kind, key FROM junk_decision WHERE decider = 'ml' AND retired_by IS NULL"
    ).fetchall()
    ml_set = {(str(r["series_key"]), str(r["kind"]), str(r["key"])) for r in ml_rows}
    bad_ml = sorted(captured & ml_set)
    if bad_ml:
        msg = f"semantic_only unit(s) Auto-JUNKed by ML: {bad_ml}"
        raise E2EAssertionError(msg)

    pred_rows = conn.execute(
        "SELECT series_key, kind, key, outcome FROM junk_ml_prediction WHERE outcome <> 'held'"
    ).fetchall()
    bad_pred = [
        (str(r["series_key"]), str(r["kind"]), str(r["key"]), str(r["outcome"]))
        for r in pred_rows
        if (str(r["series_key"]), str(r["kind"]), str(r["key"])) in captured
    ]
    if bad_pred:
        msg = f"semantic_only unit(s) had non-held ML prediction outcome: {bad_pred}"
        raise E2EAssertionError(msg)


def _cbz_digests(cbz_path: Path, row_id: object) -> tuple[str, str]:
    """Return `(file_sha256, pages_digest)` for a verified CBZ archive."""
    file_sha256 = archiver.sha256_file(cbz_path)
    pages_digest = archive.pages_digest(cbz_path)
    if pages_digest is None:
        msg = f"published_file {row_id} returned no pages_digest: {cbz_path}"
        raise E2EAssertionError(msg)
    return file_sha256, pages_digest


def _verify_one_cbz(cfg: config.Config, row: db.Row) -> tuple[int, str, str]:
    """Verify 1 confirmed published CBZ and return `(pages_out, file_sha256, pages_digest)`."""
    if str(row["state"]) != "confirmed":
        msg = f"published_file {row['id']} state is {row['state']!r}, expected 'confirmed'"
        raise E2EAssertionError(msg)
    cbz_path = config.to_local(cfg, str(row["library_path"]))
    if not cbz_path.is_file():
        msg = f"published_file {row['id']} missing on disk: {cbz_path}"
        raise E2EAssertionError(msg)
    is_strip = str(row["layout"]) == "strip"
    total_strip_h = 0
    with zipfile.ZipFile(cbz_path) as zf:
        bad_member = zf.testzip()
        if bad_member is not None:
            msg = f"published_file {row['id']} corrupt zip member {bad_member!r}: {cbz_path}"
            raise E2EAssertionError(msg)
        page_members = archive.archive_pages(zf.namelist())
        if not page_members:
            msg = f"published_file {row['id']} has 0 page members: {cbz_path}"
            raise E2EAssertionError(msg)
        if is_strip:
            for member in page_members:
                with Image.open(io.BytesIO(zf.read(member))) as im:
                    total_strip_h += im.height
        ci_bytes = archive.read_comicinfo_zip(zf)
    if is_strip and total_strip_h < MIN_STRIP_HEIGHT_PX:
        msg = f"published_file {row['id']} strip total height {total_strip_h}px < {MIN_STRIP_HEIGHT_PX}px: {cbz_path}"
        raise E2EAssertionError(msg)
    if ci_bytes is None:
        msg = f"published_file {row['id']} missing ComicInfo.xml: {cbz_path}"
        raise E2EAssertionError(msg)
    ci_errors = comicinfo.validate(ci_bytes)
    if ci_errors:
        msg = f"published_file {row['id']} invalid ComicInfo.xml: {ci_errors}"
        raise E2EAssertionError(msg)
    file_sha256, pages_digest = _cbz_digests(cbz_path, row["id"])
    return len(page_members), file_sha256, pages_digest


def _collect_chapter_outcomes(
    conn: db.Connection,
    scratch_to_prod_sid: Mapping[int, int],
    suw_ch_to_pf: Mapping[int, int],
) -> list[dict[str, Any]]:
    """Return every chapter's stage outcome, sorted deterministically with `None` IDs guarded."""
    rows = conn.execute(
        """SELECT series_id, suwayomi_chapter_id, kind, identity, stage, status, notes, last_error
        FROM chapter
        ORDER BY series_id, id"""
    ).fetchall()
    outcomes: list[dict[str, Any]] = []
    for r in rows:
        prod_sid = scratch_to_prod_sid.get(int(r["series_id"]))
        scid = r["suwayomi_chapter_id"]
        orig_pf_id = None if scid is None else suw_ch_to_pf.get(int(scid))
        outcomes.append(
            {
                "prod_series_id": prod_sid,
                "orig_pf_id": orig_pf_id,
                "kind": str(r["kind"]),
                "identity": str(r["identity"]),
                "stage": str(r["stage"]),
                "status": str(r["status"]),
                "notes": sorted(workflow.read_notes(r["notes"] or "[]")),
                "last_error": None if r["last_error"] is None else str(r["last_error"]),
            }
        )
    outcomes.sort(
        key=lambda d: (
            -1 if d["prod_series_id"] is None else int(d["prod_series_id"]),
            -1 if d["orig_pf_id"] is None else int(d["orig_pf_id"]),
            str(d["identity"]),
            str(d["kind"]),
            str(d["stage"]),
            str(d["status"]),
            str(d["last_error"] or ""),
        )
    )
    return outcomes


def verify_published_outputs(
    cfg: config.Config,
    conn: db.Connection,
    expected_chapters: int,
    scratch_to_prod_sid: Mapping[int, int],
    suw_ch_to_pf: Mapping[int, int],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Verify all chapters done and published CBZs valid; return `(per_series, published_files, chapter_outcomes)`."""
    not_done = conn.execute(
        "SELECT id, series_id, stage, status, last_error FROM chapter WHERE stage <> 'confirm' OR status <> 'done'"
    ).fetchall()
    if not_done:
        msg = f"{len(not_done)} chapter(s) did not finish at confirm/done; sample: {[dict(r) for r in not_done[:5]]}"
        raise E2EAssertionError(msg)

    pf_rows = conn.execute(
        """SELECT f.id, f.series_id, s.name, sc.layout, f.identity, f.library_path, f.state,
            f.pages_in, f.pages_out, f.junk, c.suwayomi_chapter_id
        FROM published_file f
        JOIN series s ON s.id = f.series_id
        JOIN series_conversion sc ON sc.series_id = f.series_id
        LEFT JOIN chapter c ON c.id = f.junk_chapter
        ORDER BY f.series_id, f.id"""
    ).fetchall()
    if len(pf_rows) < expected_chapters:
        msg = f"expected at least {expected_chapters} published_file rows, found {len(pf_rows)}"
        raise E2EAssertionError(msg)

    per_series: dict[int, dict[str, Any]] = {}
    published_files: list[dict[str, Any]] = []
    for row in pf_rows:
        pages_out, file_sha256, pages_digest = _verify_one_cbz(cfg, row)
        sid = int(row["series_id"])
        prod_sid = scratch_to_prod_sid.get(sid)
        scid = row["suwayomi_chapter_id"]
        orig_pf_id = None if scid is None else suw_ch_to_pf.get(int(scid))
        published_files.append(
            {
                "prod_series_id": prod_sid,
                "orig_pf_id": orig_pf_id,
                "identity": str(row["identity"]),
                "library_path": str(row["library_path"]),
                "pages_out": pages_out,
                "junk": None if row["junk"] is None else round(float(row["junk"]), 3),
                "sha256": file_sha256,
                "pages_digest": pages_digest,
            }
        )
        summary = per_series.setdefault(
            sid,
            {
                "prod_series_id": prod_sid,
                "scratch_series_id": sid,
                "name": str(row["name"]),
                "layout": str(row["layout"]),
                "chapters": 0,
                "pages_in": 0,
                "pages_out": 0,
                "junk": 0.0,
            },
        )
        summary["chapters"] += 1
        summary["pages_in"] += int(row["pages_in"] or 0)
        summary["pages_out"] += pages_out
        summary["junk"] = round(float(summary["junk"]) + float(row["junk"] or 0.0), 3)
    published_files.sort(
        key=lambda d: (
            -1 if d["prod_series_id"] is None else int(d["prod_series_id"]),
            -1 if d["orig_pf_id"] is None else int(d["orig_pf_id"]),
            str(d["library_path"]),
        )
    )
    chapter_outcomes = _collect_chapter_outcomes(conn, scratch_to_prod_sid, suw_ch_to_pf)
    return list(per_series.values()), published_files, chapter_outcomes


_COMPARED_SETTINGS = (
    "selection",
    "fast_convert",
    "mode",
    "ml_model",
    "ml_auto_junk",
    "clip_sha256",
    "manifest_sha256",
    "oracle_sha256",
)
_REQUIRED_STR_SETTINGS = ("manifest_sha256", "oracle_sha256")


@dataclass(frozen=True)
class _SectionSpec:
    """Comparison rules for 1 list section of an E2E report."""

    label: str
    key_fields: tuple[str, ...]
    fields: tuple[str, ...]
    required_str_fields: tuple[str, ...] = ()


_FILE_SECTION = _SectionSpec(
    label="published_files",
    key_fields=("prod_series_id", "orig_pf_id", "identity"),
    fields=("library_path", "sha256", "pages_digest", "pages_out", "junk"),
    required_str_fields=("library_path", "sha256", "pages_digest"),
)
_OUTCOME_SECTION = _SectionSpec(
    label="chapter_outcomes",
    key_fields=("prod_series_id", "orig_pf_id", "identity", "kind"),
    fields=("stage", "status", "notes"),
)


def _index_entries(
    items: Sequence[Mapping[str, Any]],
    side: str,
    spec: _SectionSpec,
    diffs: list[str],
) -> dict[tuple[Any, ...], Mapping[str, Any]]:
    indexed: dict[tuple[Any, ...], Mapping[str, Any]] = {}
    for item in items:
        key = tuple(item.get(k) for k in spec.key_fields)
        if key in indexed:
            diffs.append(f"{side} {spec.label} has duplicate key {key}")
            continue
        indexed[key] = item
    return indexed


def _check_required_str_fields(
    indexed: Mapping[tuple[Any, ...], Mapping[str, Any]],
    side: str,
    spec: _SectionSpec,
    diffs: list[str],
) -> None:
    diffs.extend(
        f"{side} {spec.label} {key} missing or empty {field_name}: {item.get(field_name)!r}"
        for key, item in sorted(indexed.items(), key=lambda pair: repr(pair[0]))
        for field_name in spec.required_str_fields
        if not isinstance(item.get(field_name), str) or not item[field_name]
    )


def _compare_section(
    before: Mapping[str, Any],
    after: Mapping[str, Any],
    spec: _SectionSpec,
    diffs: list[str],
) -> None:
    label = spec.label
    b_raw = before.get(label)
    a_raw = after.get(label)
    if not isinstance(b_raw, list) or not b_raw:
        diffs.append(f"before {label} missing, not a list, or empty")
    if not isinstance(a_raw, list) or not a_raw:
        diffs.append(f"after {label} missing, not a list, or empty")
    if not isinstance(b_raw, list) or not isinstance(a_raw, list) or not b_raw or not a_raw:
        return
    b_map = _index_entries(b_raw, "before", spec, diffs)
    a_map = _index_entries(a_raw, "after", spec, diffs)
    if spec.required_str_fields:
        _check_required_str_fields(b_map, "before", spec, diffs)
        _check_required_str_fields(a_map, "after", spec, diffs)
    diffs.extend(f"{label} missing in after: {key}" for key in sorted(b_map.keys() - a_map.keys(), key=repr))
    diffs.extend(f"{label} extra in after: {key}" for key in sorted(a_map.keys() - b_map.keys(), key=repr))
    diffs.extend(
        f"{label} {key} {field_name}: {b_map[key].get(field_name)!r} != {a_map[key].get(field_name)!r}"
        for key in sorted(b_map.keys() & a_map.keys(), key=repr)
        for field_name in spec.fields
        if b_map[key].get(field_name) != a_map[key].get(field_name)
    )


def _compare_settings(before: Mapping[str, Any], after: Mapping[str, Any], diffs: list[str]) -> None:
    for setting in _COMPARED_SETTINGS:
        if setting not in before or setting not in after:
            diffs.append(f"setting {setting} missing from {'before' if setting not in before else 'after'}")
            continue
        if setting in _REQUIRED_STR_SETTINGS:
            for side, report in (("before", before), ("after", after)):
                if not isinstance(report[setting], str) or not report[setting]:
                    diffs.append(f"{side} setting {setting} missing or empty: {report[setting]!r}")
        if before[setting] != after[setting]:
            diffs.append(f"setting {setting}: {before[setting]!r} != {after[setting]!r}")


def compare_reports(before: Mapping[str, Any], after: Mapping[str, Any]) -> list[str]:
    """Compare two passing E2E JSON reports; return human-readable diff lines (`[]` means equal)."""
    diffs: list[str] = []
    if before.get("passed") is not True:
        diffs.append(f"before report did not pass (passed={before.get('passed')!r})")
    if after.get("passed") is not True:
        diffs.append(f"after report did not pass (passed={after.get('passed')!r})")
    _compare_settings(before, after, diffs)
    _compare_section(before, after, _FILE_SECTION, diffs)
    _compare_section(before, after, _OUTCOME_SECTION, diffs)
    return diffs


# --- Report statistics & formatting


_TRIGGER_EXACT: dict[str, str] = {
    "width": "page_size",
    "tall": "page_size",
    "short": "page_size",
    "text": "page_text",
    "offered": "offered",
    candidates.REST_REASON.lower(): "rest_of_block",
}
_TRIGGER_RULES: tuple[tuple[tuple[str, ...], str], ...] = (
    (("clip similarity", "clip cosine"), "clip_similarity"),
    (("clip linear",), "clip_linear"),
    (("beside removed junk",), "beside_junk"),
    (("tail piece",), "tail_piece"),
    (("frame",), "frame_rule"),
    (("band",), "band_rule"),
    (("logo", "mark"), "logo_rule"),
    (("offered by a person",), "offered"),
)
_TRIGGER_PREFIXES: tuple[tuple[str, str], ...] = (
    ("text ", "ocr_keyword"),
    ("near decision ", "near_decision"),
    ("seen in ", "recurrence"),
)


def classify_trigger(clause: str) -> str:
    """Categorize 1 `; `-delimited clause from `junk_candidate.reason`."""
    low = clause.strip().lower()
    if low in _TRIGGER_EXACT:
        return _TRIGGER_EXACT[low]
    for prefix, label in _TRIGGER_PREFIXES:
        if low.startswith(prefix):
            return label
    for needles, label in _TRIGGER_RULES:
        if any(needle in low for needle in needles):
            return label
    return "other"


def method_from_row(row: db.Row | Mapping[str, Any] | None, chapter_series_key: str, review_mode: str) -> str:
    """Label which decision mechanism produced `row` for a unit in `chapter_series_key`."""
    if row is None:
        return "unknown"
    decider = str(row["decider"])
    sk = str(row["series_key"])
    if decider == store.AGREEMENT or sk not in {store.GLOBAL, chapter_series_key}:
        return "cross_series_agreement"
    if sk == store.GLOBAL:
        return "global_rule"
    mapped = {
        store.ML: "ml_auto_junk",
        "claude": "claude",
        "human": "oracle" if review_mode == "oracle" else "human",
    }
    return mapped.get(decider, decider)


@dataclass
class EditTally:
    """Running counters accumulated while scanning `chapter_edit` rows for a report."""

    review_mode: str
    decisions_by_id: Mapping[int, Mapping[str, Any]]
    words: ocr.WordLists
    removed_counts: Counter[tuple[str, str]] = field(default_factory=Counter)
    removed_px: Counter[tuple[str, str]] = field(default_factory=Counter)
    strip_by_why: dict[str, dict[str, int]] = field(default_factory=dict)
    pages_dropped: int = 0
    bands_cropped: int = 0
    logos_blanked: int = 0
    strip_ranges: int = 0
    strip_px_total: int = 0


def _drop_page_kind_method(
    page_idx: int,
    edges_by_page: Mapping[int, Mapping[str, Any]],
    decisions: store.Decisions,
    tally: EditTally,
) -> tuple[str, str]:
    edge = edges_by_page.get(page_idx)
    hits: list[db.Row] = []
    if edge is not None:
        sig = edge.get("sig")
        if isinstance(sig, str) and sig and not store.unsignable("page", sig):
            hit = decisions.decide("page", store.parse_key("page", sig))
            if hit is not None:
                hits.append(hit)
        frame_key = edge.get("frame")
        if isinstance(frame_key, str) and frame_key:
            hit = decisions.decide("frame", store.parse_key("frame", frame_key))
            if hit is not None:
                hits.append(hit)
    winner = store.in_lookup_order(hits)[0] if hits else None
    kind = str(winner["kind"]) if winner is not None else "page"
    return kind, method_from_row(winner, decisions.series_key, tally.review_mode)


def _tally_blanks(
    edit: Mapping[str, Any],
    sc: Mapping[str, Any],
    decisions: store.Decisions,
    tally: EditTally,
) -> None:
    """Tally blanked logos for either a page or strip chapter using `marks.cluster` + `marks.resolve`."""
    blanks = edit.get("blank", [])
    if not blanks:
        return
    live = [g for g in sc.get("marks", []) if marks.blankable(float(g["ring_frac"]))]
    templates = [marks.Template.from_key(str(g["template"])) for g in live]
    row_by_box: dict[tuple[int, tuple[int, ...]], db.Row | None] = {}
    for group in marks.cluster(templates):
        reps = [t.key_text() for t in marks.representatives([templates[i] for i in group])]
        row = marks.resolve([decisions.decide("logo", store.parse_key("logo", k)) for k in reps])
        for i in group:
            g = live[i]
            row_by_box[(int(g["page"]), tuple(int(v) for v in g["box"]))] = row
    for bl in blanks:
        hit = row_by_box.get((int(bl["page"]), tuple(int(v) for v in bl["box"])))
        tally.removed_counts[("logo", method_from_row(hit, decisions.series_key, tally.review_mode))] += 1
    tally.logos_blanked += len(blanks)


def _band_crop_methods(
    page_bands: Sequence[Mapping[str, Any]],
    decisions: store.Decisions,
    tally: EditTally,
) -> list[str]:
    """Return the deciding method for each junk band cropped on 1 page (decision store or deterministic rule)."""
    methods: list[str] = []
    for band in page_bands:
        sig = band.get("sig")
        hit = (
            decisions.decide("band", store.parse_key("band", sig))
            if isinstance(sig, str) and not store.unsignable("band", sig)
            else None
        )
        if hit is not None:
            if hit["verdict"] == "junk":
                methods.append(method_from_row(hit, decisions.series_key, tally.review_mode))
            continue
        meta = band.get("meta")
        if meta is not None and auto_rules.band_verdict(meta, int(band["height"]), tally.words) == "junk":
            methods.append("heuristic_rule")
    return methods or ["unknown"]


def tally_page_edit(
    edit: Mapping[str, Any],
    sc: Any,
    decisions: store.Decisions,
    tally: EditTally,
) -> None:
    """Tally page-layout edits (`drop_pages`, `bands`, `blank`) into `tally`, handling both PageScan and SplitScan."""
    white = set(sc.get("white", []))
    raw_edges = page_units.scan_edges(sc) if "split" in sc else sc.get("edges", [])
    edges_by_page = {int(u["page"]): u for u in raw_edges}
    for page_idx in edit["drop_pages"]:
        if page_idx in white:
            tally.removed_counts[("white_page", "white_edge_rule")] += 1
        else:
            tally.removed_counts[_drop_page_kind_method(int(page_idx), edges_by_page, decisions, tally)] += 1

    bands_map = page_units.scan_bands(sc) if "split" in sc else sc.get("bands", {})
    for band_crop in edit["bands"]:
        methods = _band_crop_methods(bands_map.get(str(band_crop["page"]), []), decisions, tally)
        for method in methods:
            tally.removed_counts[("band", method)] += 1
        tally.bands_cropped += len(methods)

    _tally_blanks(edit, sc, decisions, tally)
    tally.pages_dropped += len(edit["drop_pages"])


def _tally_strip_edit(
    edit: Mapping[str, Any],
    sc: Mapping[str, Any],
    decisions: store.Decisions,
    tally: EditTally,
) -> None:
    """Tally `strip_removed` ranges and any strip-chapter `blank` logos into `tally`."""
    chapter_sk = decisions.series_key
    for rng in edit["strip_removed"]:
        px = max(0, int(rng["end"]) - int(rng["start"]))
        tally.strip_px_total += px
        why = str(rng.get("why", "unknown"))
        why_rec = tally.strip_by_why.setdefault(why, {"count": 0, "strip_px": 0})
        why_rec["count"] += 1
        why_rec["strip_px"] += px

        dec_id = rng.get("decision")
        if isinstance(dec_id, int) and dec_id in tally.decisions_by_id:
            drow = tally.decisions_by_id[dec_id]
            pair = (f"strip:{drow['kind']}", method_from_row(drow, chapter_sk, tally.review_mode))
        else:
            pair = (f"strip_rule:{why}", "heuristic_rule")
        tally.removed_counts[pair] += 1
        tally.removed_px[pair] += px
    tally.strip_ranges += len(edit["strip_removed"])
    _tally_blanks(edit, sc, decisions, tally)


def _empty_junk_stats(spy: _CandidateSpy) -> dict[str, Any]:
    cand_by_kind: Counter[str] = Counter()
    cand_by_trigger: Counter[str] = Counter()
    for rec in spy.picked.values():
        cand_by_kind[str(rec["kind"])] += 1
        triggers = {classify_trigger(part) for raw in rec["reasons"] for part in str(raw).split("; ") if part.strip()}
        for trig in triggers or {"other"}:
            cand_by_trigger[trig] += 1
    return {
        "removed_summary": {
            "pages_dropped": 0,
            "bands_cropped": 0,
            "logos_blanked": 0,
            "strip_ranges_removed": 0,
            "strip_pixels_removed": 0,
        },
        "removed_by_kind_and_method": [],
        "strip_removed_by_why": {},
        "candidates_picked": {
            "total": len(spy.picked),
            "semantic_only": len(spy.semantic_only),
            "by_kind": dict(sorted(cand_by_kind.items())),
            "by_trigger": dict(sorted(cand_by_trigger.items())),
        },
        "ml_predictions": [],
        "target_decisions": [],
    }


def _collect_junk_stats(
    conn: db.Connection,
    cfg: config.Config,
    target_keys: set[str],
    review_mode: str,
    spy: _CandidateSpy,
) -> dict[str, Any]:
    """Collect full junk detection & decision-method breakdown from the scratch DB and candidate spy."""
    if not target_keys:
        target_keys = {
            str(r["rules_key"])
            for r in conn.execute("SELECT rules_key FROM series WHERE rules_key IS NOT NULL AND rules_key <> ''")
        }
    decisions_by_id: dict[int, Mapping[str, Any]] = {
        int(r["id"]): dict(r)
        for r in conn.execute("SELECT id, series_key, kind, verdict, decider, source FROM junk_decision")
    }
    tally = EditTally(
        review_mode=review_mode,
        decisions_by_id=decisions_by_id,
        words=ocr.word_lists(cfg["junk"]),
    )

    dec_cache: dict[str, store.Decisions] = {}
    edit_rows = conn.execute(
        """SELECT ce.edit, ce.scan, s.rules_key
        FROM chapter_edit ce
        JOIN chapter c ON c.id = ce.chapter_id
        JOIN series s ON s.id = c.series_id"""
    ).fetchall()
    for erow in edit_rows:
        sk = str(erow["rules_key"])
        edit = convert_plan.check_edit(str(erow["edit"]))
        sc = json.loads(str(erow["scan"])) if erow["scan"] else {}
        if sk not in dec_cache:
            dec_cache[sk] = store.Decisions(conn, sk)
        if sc.get("layout") == "strip":
            _tally_strip_edit(edit, sc, dec_cache[sk], tally)
        else:
            tally_page_edit(edit, sc, dec_cache[sk], tally)

    base = _empty_junk_stats(spy)
    ml_preds = [
        {
            "kind": str(r["kind"]),
            "verdict": str(r["verdict"]),
            "outcome": str(r["outcome"]),
            "count": int(r["n"]),
        }
        for r in conn.execute(
            """SELECT kind, verdict, outcome, count(*) AS n
            FROM junk_ml_prediction
            GROUP BY kind, verdict, outcome
            ORDER BY kind, verdict, outcome"""
        )
    ]

    target_dec_counts: Counter[tuple[str, str, str]] = Counter()
    if target_keys:
        for r in conn.execute(
            """SELECT series_key, kind, verdict, decider
            FROM junk_decision
            WHERE series_key = ANY(%s) AND superseded_by IS NULL AND retired_by IS NULL""",
            (sorted(target_keys),),
        ):
            method = method_from_row(r, str(r["series_key"]), review_mode)
            target_dec_counts[(str(r["kind"]), method, str(r["verdict"]))] += 1

    return {
        **base,
        "removed_summary": {
            "pages_dropped": tally.pages_dropped,
            "bands_cropped": tally.bands_cropped,
            "logos_blanked": tally.logos_blanked,
            "strip_ranges_removed": tally.strip_ranges,
            "strip_pixels_removed": tally.strip_px_total,
        },
        "removed_by_kind_and_method": [
            {"kind": k, "method": m, "count": tally.removed_counts[(k, m)], "strip_px": tally.removed_px[(k, m)]}
            for k, m in sorted(tally.removed_counts)
        ],
        "strip_removed_by_why": dict(sorted(tally.strip_by_why.items())),
        "ml_predictions": ml_preds,
        "target_decisions": [
            {"kind": k, "method": m, "verdict": v, "count": n} for (k, m, v), n in sorted(target_dec_counts.items())
        ],
    }


def _collect_partial_series(
    conn: db.Connection,
    scratch_to_prod_sid: Mapping[int, int],
) -> list[dict[str, Any]]:
    """Collect best-effort per-series progress rows on a failed run."""
    rows = conn.execute(
        """SELECT s.id, s.name, COALESCE(sc.layout, 'unknown') AS layout, count(c.id) AS chapters
        FROM series s
        LEFT JOIN series_conversion sc ON sc.series_id = s.id
        LEFT JOIN chapter c ON c.series_id = s.id
        GROUP BY s.id, s.name, sc.layout
        ORDER BY s.id"""
    ).fetchall()
    return [
        {
            "prod_series_id": scratch_to_prod_sid.get(int(r["id"])),
            "scratch_series_id": int(r["id"]),
            "name": str(r["name"]),
            "layout": str(r["layout"]),
            "chapters": int(r["chapters"]),
            "pages_in": 0,
            "pages_out": 0,
            "junk": 0.0,
        }
        for r in rows
    ]


def _md_error_lines(report: Mapping[str, Any]) -> list[str]:
    if not report.get("error"):
        return []
    err_text = str(report["error"])
    if "\n" in err_text:
        return ["", "**Error:**", "```text", err_text, "```"]
    return [f"- **Error:** `{err_text}`"]


def format_report_markdown(report: Mapping[str, Any]) -> str:
    """Format a structured E2E run report as readable Markdown tables."""
    status = "PASS" if report.get("passed") else "FAIL"
    clip_sha = str(report.get("clip_sha256") or "")
    clip_short = clip_sha[:12] if clip_sha else "none"
    lines = [
        f"# E2E Regression Report — {status}",
        "",
        f"- **Started (UTC):** `{report.get('started_at', '')}`",
        f"- **Selection:** `{report.get('selection', '')}`",
        (
            f"- **ML model:** `{report.get('ml_model') or 'off'}` (CLIP SHA-256: `{clip_short}`, "
            f"auto-junk: `{report.get('ml_auto_junk', False)}`)"
        ),
        (
            f"- **Convert mode:** `{'fast-fake' if report.get('fast_convert') else 'real'}` | "
            f"**Review mode:** `{report.get('mode', 'oracle')}`"
        ),
        *_md_error_lines(report),
    ]

    st = report.get("stage_times", {})
    lines.extend(
        [
            "",
            "## Stage Wall Times",
            "",
            "| Stage | Wall Time (s) |",
            "|---|---:|",
            f"| Seed (DB + fakes) | {st.get('seed_seconds', 0.0):.2f} |",
            f"| Intake | {st.get('intake_seconds', 0.0):.2f} |",
            f"| Process (`junk` + `convert`) | {st.get('process_seconds', 0.0):.2f} |",
            f"| Export (`comicinfo` + `publish` + `confirm`) | {st.get('export_seconds', 0.0):.2f} |",
            f"| Verify | {st.get('verify_seconds', 0.0):.2f} |",
            f"| **Total** | **{st.get('total_seconds', report.get('elapsed_seconds', 0.0)):.2f}** |",
        ]
    )
    rounds = st.get("process_rounds", [])
    if rounds:
        lines.extend(
            [
                "",
                "### Process Rounds",
                "",
                "| Round | Wall Time (s) | Open Candidates | Remaining in Process |",
                "|---:|---:|---:|---:|",
            ]
        )
        lines.extend(
            f"| {r['round']} | {r['elapsed_seconds']:.2f} | {r['open_candidates']} | {r['remaining_in_process']} |"
            for r in rounds
        )

    junk = report.get("junk_stats", {})
    rs = junk.get("removed_summary", {})
    lines.extend(
        [
            "",
            "## Junk Detected & Removed",
            "",
            (
                f"- **Pages dropped:** {rs.get('pages_dropped', 0)} | "
                f"**Bands cropped:** {rs.get('bands_cropped', 0)} | "
                f"**Logos blanked:** {rs.get('logos_blanked', 0)} | "
                f"**Strip ranges removed:** {rs.get('strip_ranges_removed', 0)} "
                f"({rs.get('strip_pixels_removed', 0):,} px)"
            ),
        ]
    )
    by_km = junk.get("removed_by_kind_and_method", [])
    if by_km:
        lines.extend(
            [
                "",
                "| Junk Kind | Decided By | Count | Strip Px |",
                "|---|---|---:|---:|",
            ]
        )
        lines.extend(f"| `{row['kind']}` | `{row['method']}` | {row['count']} | {row['strip_px']:,} |" for row in by_km)

    cands = junk.get("candidates_picked", {})
    lines.extend(
        [
            "",
            "## Candidate Triggers & Decision Methods",
            "",
            (
                f"- **Unique candidates picked:** {cands.get('total', 0)} "
                f"(semantic-only CLIP: {cands.get('semantic_only', 0)})"
            ),
        ]
    )
    if cands.get("by_kind"):
        kind_str = ", ".join(f"`{k}`={v}" for k, v in cands["by_kind"].items())
        lines.append(f"- **Candidates by kind:** {kind_str}")
    if cands.get("by_trigger"):
        trig_str = ", ".join(f"`{k}`={v}" for k, v in cands["by_trigger"].items())
        lines.append(f"- **Candidates by trigger:** {trig_str}")

    ml_preds = junk.get("ml_predictions", [])
    if ml_preds:
        lines.extend(
            [
                "",
                "### Local ML Scorer Predictions (`junk_ml_prediction`)",
                "",
                "| Unit Kind | Verdict | Outcome | Count |",
                "|---|---|---|---:|",
            ]
        )
        lines.extend(f"| `{r['kind']}` | `{r['verdict']}` | `{r['outcome']}` | {r['count']} |" for r in ml_preds)

    tdecs = junk.get("target_decisions", [])
    if tdecs:
        lines.extend(
            [
                "",
                "### New Target-Series Decisions Written (`junk_decision`)",
                "",
                "| Unit Kind | Method | Verdict | Count |",
                "|---|---|---|---:|",
            ]
        )
        lines.extend(f"| `{r['kind']}` | `{r['method']}` | `{r['verdict']}` | {r['count']} |" for r in tdecs)

    series = report.get("series", [])
    if series:
        lines.extend(
            [
                "",
                "## Per-Series Summary",
                "",
                "| Series ID | Name | Layout | Chapters | Pages In | Pages Out | Junk |",
                "|---|---|---|---:|---:|---:|---:|",
            ]
        )
        for s in series:
            sid_label = f"s{s['prod_series_id']}" if s.get("prod_series_id") is not None else "-"
            safe_name = str(s["name"]).replace("|", r"\|")
            lines.append(
                f"| `{sid_label}` | {safe_name} | `{s['layout']}` | {s['chapters']} | "
                f"{s['pages_in']} | {s['pages_out']} | {s['junk']} |"
            )
    lines.append("")
    return "\n".join(lines)


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    try:
        part.write_bytes(text.encode("utf-8"))
        part.replace(path)
    except BaseException:
        part.unlink(missing_ok=True)
        raise


def write_report_files(
    report: Mapping[str, Any],
    report_path: Path | None,
    label: str,
) -> tuple[Path, Path]:
    """Write both Markdown (`.md`) and JSON (`.json`) report files atomically; return `(md_path, json_path)`."""
    if report_path is None:
        stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%SZ")
        safe_label = "".join(c if c.isalnum() or c in ("-", "_") else "-" for c in label)
        base = DEFAULT_REPORT_DIR / f"e2e-{stamp}-{safe_label}"
        md_path = base.with_suffix(".md")
        json_path = base.with_suffix(".json")
    elif report_path.suffix.lower() == ".json":
        json_path = report_path
        md_path = report_path.with_suffix(".md")
    elif report_path.suffix.lower() == ".md":
        md_path = report_path
        json_path = report_path.with_suffix(".json")
    else:
        md_path = report_path.with_name(report_path.name + ".md")
        json_path = report_path.with_name(report_path.name + ".json")

    archiver.write_json_atomic(json_path, report)
    _write_text_atomic(md_path, format_report_markdown(report))
    return md_path, json_path


# --- Pipeline phase drivers


def _run_intake_phase(
    cfg: config.Config,
    fakes: _Fakes,
    selected: Sequence[Mapping[str, Any]],
    timings: _StageTimings,
) -> tuple[dict[str, int], dict[int, int]]:
    """Run `intake`, assert all series admitted + overrides pre-staged + chapters at junk/ready."""
    t_stage = time.monotonic()
    try:
        # Pass 1 discovers downloads and admits new series; pass 2 validates chapters of newly admitted series.
        _run_part(cfg, intake, fakes)
        _run_part(cfg, intake, fakes)
    finally:
        timings.intake = time.monotonic() - t_stage
    _log(f"Stage intake complete in {timings.intake:.1f}s")

    scratch_to_prod: dict[str, int] = {}
    prod_to_scratch_sid: dict[int, int] = {}
    overrides_dir = config.abs_path(cfg["paths"]["naming_overrides"])
    with closing(db.connect(cfg)) as conn:
        rows = conn.execute(
            """SELECT s.id, s.rules_key, s.admitted_at, sm.manga_id
            FROM series s
            JOIN suwayomi_manga sm ON sm.series_id = s.id"""
        ).fetchall()
        for r in rows:
            mid = int(r["manga_id"])
            if mid not in fakes.manga_to_prod:
                continue
            prod_sid = fakes.manga_to_prod[mid]
            if r["admitted_at"] is None or not r["rules_key"]:
                msg = f"series s{prod_sid} was not admitted during intake (rules_key={r['rules_key']!r})"
                raise E2EAssertionError(msg)
            rk = str(r["rules_key"])
            scratch_to_prod[rk] = prod_sid
            prod_to_scratch_sid[prod_sid] = int(r["id"])

        if len(prod_to_scratch_sid) != len(selected):
            msg = f"admitted {len(prod_to_scratch_sid)}/{len(selected)} series during intake"
            raise E2EAssertionError(msg)

        for entry in selected:
            prod_sid = int(entry["prod_series_id"])
            if entry.get("has_override"):
                scratch_rk = next(rk for rk, ps in scratch_to_prod.items() if ps == prod_sid)
                ov_path = overrides_dir / f"{scratch_rk}.yaml"
                if not ov_path.is_file():
                    msg = (
                        f"s{prod_sid} admitted under unexpected rules_key {scratch_rk!r}; "
                        f"override was not pre-staged before intake ({ov_path})"
                    )
                    raise E2EAssertionError(msg)

        bad_intake = conn.execute(
            "SELECT id, stage, status, last_error FROM chapter WHERE stage <> 'junk' OR status <> 'ready'"
        ).fetchall()
        if bad_intake:
            msg = f"chapters did not reach junk/ready after intake: {[dict(r) for r in bad_intake[:5]]}"
            raise E2EAssertionError(msg)

    return scratch_to_prod, prod_to_scratch_sid


def _verify_layouts(
    conn: db.Connection,
    selected: Sequence[Mapping[str, Any]],
    prod_to_scratch_sid: Mapping[int, int],
) -> None:
    for entry in selected:
        sc_sid = prod_to_scratch_sid[int(entry["prod_series_id"])]
        lrow = conn.execute("SELECT layout FROM series_conversion WHERE series_id = %s", (sc_sid,)).fetchone()
        if lrow is None or str(lrow["layout"]) != str(entry["layout"]):
            got = None if lrow is None else lrow["layout"]
            msg = f"s{entry['prod_series_id']} layout mismatch after scan: expected {entry['layout']!r}, got {got!r}"
            raise E2EAssertionError(msg)


@dataclass(frozen=True)
class _ProcessCtx:
    """Bundled inputs for `_run_process_phase`."""

    cfg: config.Config
    cfg_path: Path
    fakes: _Fakes
    selected: Sequence[Mapping[str, Any]]
    prod_to_scratch_sid: Mapping[int, int]
    ostate: _OracleState
    opts: RunOptions
    timings: _StageTimings


def _run_process_phase(pctx: _ProcessCtx) -> int:
    """Run `process` + candidate resolution (oracle or `--claude`) until no chapters remain in junk/convert."""
    t_stage = time.monotonic()
    layout_checked = False
    try:
        for round_num in range(1, MAX_PROCESS_ROUNDS + 1):
            r_t0 = time.monotonic()
            _run_part(pctx.cfg, process, pctx.fakes)
            with closing(db.connect(pctx.cfg)) as conn:
                if not layout_checked:
                    _verify_layouts(conn, pctx.selected, pctx.prod_to_scratch_sid)
                    layout_checked = True

                stuck = conn.execute(
                    "SELECT id, stage, status, last_error FROM chapter WHERE status = 'needs_human'"
                ).fetchall()
                if stuck:
                    sample = [dict(r) for r in stuck[:5]]
                    msg = f"chapter(s) failed/needs_human in process round {round_num}: {sample}"
                    raise E2EAssertionError(msg)

                open_cands = review.listing(conn, pctx.cfg, everything=True)
                still_proc = conn.execute(
                    "SELECT count(*) FROM chapter WHERE stage IN ('junk', 'convert') AND status <> 'done'"
                ).fetchone()
                remaining_proc = int(still_proc[0]) if still_proc else 0
                if not open_cands:
                    r_elapsed = round(time.monotonic() - r_t0, 2)
                    pctx.timings.process_rounds.append(
                        {
                            "round": round_num,
                            "elapsed_seconds": r_elapsed,
                            "open_candidates": 0,
                            "remaining_in_process": remaining_proc,
                        }
                    )
                    _log(f"Process round {round_num} ({r_elapsed:.1f}s): open_candidates=0, remaining={remaining_proc}")
                    if remaining_proc == 0:
                        return round_num
                    continue

                if pctx.opts.use_claude:
                    assert pctx.opts.claude_token is not None
                    _run_claude_review(pctx.cfg, pctx.cfg_path, pctx.opts.claude_token)
                else:
                    _resolve_candidates_oracle(conn, pctx.cfg, pctx.ostate)
                r_elapsed = round(time.monotonic() - r_t0, 2)
                pctx.timings.process_rounds.append(
                    {
                        "round": round_num,
                        "elapsed_seconds": r_elapsed,
                        "open_candidates": len(open_cands),
                        "remaining_in_process": remaining_proc,
                    }
                )
                _log(
                    f"Process round {round_num} ({r_elapsed:.1f}s): "
                    f"open_candidates={len(open_cands)}, remaining_in_process={remaining_proc}"
                )
        msg = f"process did not settle within {MAX_PROCESS_ROUNDS} rounds"
        raise E2EAssertionError(msg)
    finally:
        pctx.timings.process = time.monotonic() - t_stage
        _log(f"Stage process ended in {pctx.timings.process:.1f}s ({len(pctx.timings.process_rounds)} round(s))")


def _run_export_phase(cfg: config.Config, fakes: _Fakes, timings: _StageTimings) -> None:
    """Run `export` + `FakeKavita.run_scans()` + `export` confirm until all chapters reach confirm/done."""
    t_stage = time.monotonic()
    n_all = 0
    try:
        for exp_round in range(1, MAX_EXPORT_ROUNDS + 1):
            _run_part(cfg, export, fakes)
            fakes.kavita.run_scans()
            _run_part(cfg, export, fakes)
            with closing(db.connect(cfg)) as conn:
                all_pending = conn.execute(
                    "SELECT count(*) FROM chapter WHERE stage <> 'confirm' OR status <> 'done'"
                ).fetchone()
            n_all = int(all_pending[0]) if all_pending else 0
            _log(f"Export round {exp_round}: remaining_chapters={n_all}")
            if n_all == 0:
                break
        if n_all > 0:
            msg = f"export did not finish within {MAX_EXPORT_ROUNDS} rounds ({n_all} chapter(s) still pending)"
            raise E2EAssertionError(msg)
    finally:
        timings.export = time.monotonic() - t_stage
    _log(f"Stage export complete in {timings.export:.1f}s")


def _init_scratch_db(
    cfg: config.Config,
    knowledge_dir: Path,
    selected: Sequence[Mapping[str, Any]],
    t0: float,
) -> None:
    drop_database(cfg)
    with closing(db.connect(cfg)) as conn:
        state.adopt(cfg, conn)
        with db.transaction(conn):
            fleet.store(conn, cfg)  # before any fast-convert patch so real FLEET_VERSION is stored
        strip_keys = [str(s["prod_rules_key"]) for s in selected]
        restored = _restore_knowledge(conn, knowledge_dir, strip_keys)
    _log(
        f"Seeded scratch DB in {time.monotonic() - t0:.1f}s: "
        f"decisions={restored.get('junk_decision', 0)}, "
        f"embeddings={restored.get(archiver.EMBEDDING_TABLE, 0)} "
        f"(stripped {len(strip_keys)} target series)"
    )


def verify_clip_sha(cfg: config.Config, manifest: Mapping[str, Any], eff_ml_model: str) -> str:
    """Verify live `clip_sha256(cfg)` matches `manifest['clip_sha256']` when ML is enabled; return SHA-256.

    A bundle the program refuses (one of an older feature version, as an archive's `ml_model_id` may name) is a
    ValueError naming `--ml-model`.
    """
    if not eff_ml_model:
        return ""
    try:
        live_sha = ml_scorer.clip_sha256(cfg)
    except errors.Unreachable as e:
        msg = f"ml_model={eff_ml_model!r} does not load ({e}): pass --ml-model with a current bundle"
        raise ValueError(msg) from e
    manifest_sha = str(manifest.get("clip_sha256", ""))
    if not live_sha or manifest_sha != live_sha:
        msg = (
            f"CLIP SHA-256 mismatch for ml_model={eff_ml_model!r}: "
            f"archive has {manifest_sha!r}, live model has {live_sha!r} (re-archive or align ml_model)"
        )
        raise ValueError(msg)
    return live_sha


def _selection_label(opts: RunOptions) -> str:
    if opts.series_tokens:
        return "series-" + "-".join(opts.series_tokens)
    return f"pack-{opts.pack or 'all'}"


@dataclass(frozen=True)
class _ReportInputs:
    """Metadata bundled for assembling a pass or fail run report."""

    started_at: str
    selection: str
    db_name: str
    ml_model: str
    clip_sha256: str
    ml_auto_junk: bool
    opts: RunOptions
    timings: _StageTimings
    process_rounds: int
    spy: _CandidateSpy
    manifest_sha256: str = ""
    oracle_sha256: str = ""


@dataclass(frozen=True)
class _ReportData:
    """Computed tables and digests bundled for `_build_report`."""

    series: list[dict[str, Any]]
    junk_stats: dict[str, Any]
    published_files: Sequence[dict[str, Any]] = ()
    chapter_outcomes: Sequence[dict[str, Any]] = ()


@dataclass(frozen=True)
class _IdMaps:
    """Scratch-to-production ID mappings passed to `_attach_failure_report`."""

    scratch_to_prod: Mapping[str, int]
    prod_to_scratch_sid: Mapping[int, int]
    suw_ch_to_pf: Mapping[int, int]


def _build_report(
    rinputs: _ReportInputs,
    data: _ReportData,
    *,
    passed: bool,
    error: str | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "passed": passed,
        "started_at": rinputs.started_at,
        "selection": rinputs.selection,
        "elapsed_seconds": round(rinputs.timings.total, 2),
        "db_name": rinputs.db_name,
        "ml_model": rinputs.ml_model,
        "clip_sha256": rinputs.clip_sha256,
        "manifest_sha256": rinputs.manifest_sha256,
        "oracle_sha256": rinputs.oracle_sha256,
        "ml_auto_junk": rinputs.ml_auto_junk,
        "fast_convert": rinputs.opts.fast_convert,
        "mode": "claude" if rinputs.opts.use_claude else "oracle",
        "process_rounds": rinputs.process_rounds,
        "semantic_only_captured": len(rinputs.spy.semantic_only),
        "stage_times": rinputs.timings.as_dict(),
        "junk_stats": data.junk_stats,
        "series": data.series,
        "published_files": list(data.published_files),
        "chapter_outcomes": list(data.chapter_outcomes),
    }
    if error is not None:
        out["error"] = error
    return out


def _attach_failure_report(
    exc: E2EAssertionError,
    cfg: config.Config | None,
    rinputs: _ReportInputs,
    id_maps: _IdMaps,
) -> None:
    """Attach a partial failure report to `exc` (falling back to a minimal report if DB is unavailable)."""
    if exc.report is not None:
        return
    review_mode = "claude" if rinputs.opts.use_claude else "oracle"
    scratch_to_prod_sid = {v: k for k, v in id_maps.prod_to_scratch_sid.items()}
    if cfg is not None:
        try:
            with closing(db.connect(cfg)) as conn:
                junk_stats = _collect_junk_stats(conn, cfg, set(id_maps.scratch_to_prod), review_mode, rinputs.spy)
                partial_series = _collect_partial_series(conn, scratch_to_prod_sid)
                chapter_outcomes = _collect_chapter_outcomes(conn, scratch_to_prod_sid, id_maps.suw_ch_to_pf)
        except (db.Error, OSError, ValueError, RuntimeError, KeyError, TypeError) as rep_exc:
            _log(f"Warning: could not collect DB failure stats; writing minimal report: {rep_exc}")
        else:
            data = _ReportData(partial_series, junk_stats, chapter_outcomes=chapter_outcomes)
            exc.report = _build_report(rinputs, data, passed=False, error=str(exc))
            return
    data = _ReportData([], _empty_junk_stats(rinputs.spy))
    exc.report = _build_report(rinputs, data, passed=False, error=str(exc))


def _cleanup_scratch(cfg: config.Config | None, scratch_dir: Path, opts: RunOptions, eff_db_name: str) -> None:
    if opts.keep_scratch:
        _log(f"Preserved scratch dir={scratch_dir} and DB={eff_db_name}")
        return
    if cfg is not None:
        try:
            drop_database(cfg)
        except (db.Error, OSError, ValueError) as drop_exc:
            _log(f"Warning: failed to drop scratch DB {eff_db_name!r}: {drop_exc}")
    shutil.rmtree(scratch_dir, ignore_errors=True)


@dataclass(frozen=True)
class _PreparedRun:
    """Loaded pack inputs and SHA-256 digests for 1 E2E run."""

    manifest: dict[str, Any]
    oracle_data: dict[str, Any]
    selected: list[dict[str, Any]]
    eff_ml_model: str
    eff_db_name: str
    manifest_sha256: str
    oracle_sha256: str


def _prepare_run(regression_dir: Path, opts: RunOptions) -> _PreparedRun:
    manifest_path = regression_dir / archiver.MANIFEST_FILE
    oracle_path = regression_dir / "knowledge" / archiver.ORACLE_FILE
    manifest = _load_json(manifest_path)
    oracle_data = _load_json(oracle_path)
    selected = select_series(manifest, pack=opts.pack, series_tokens=opts.series_tokens)
    if not selected:
        msg = "0 series selected"
        raise ValueError(msg)
    eff_ml_model = str(manifest.get("ml_model_id", "")) if opts.ml_model is None else opts.ml_model
    eff_db_name = opts.db_name or f"mp_test_e2e_{os.getpid()}"
    if opts.use_claude and not opts.claude_token:
        msg = "--claude requires a Claude token (config junk.claude_token or --claude-token-env)"
        raise ValueError(msg)
    return _PreparedRun(
        manifest=manifest,
        oracle_data=oracle_data,
        selected=selected,
        eff_ml_model=eff_ml_model,
        eff_db_name=eff_db_name,
        manifest_sha256=archiver.sha256_file(manifest_path),
        oracle_sha256=archiver.sha256_file(oracle_path),
    )


def run_e2e(
    regression_dir: Path,
    machine_cfg: config.Config,
    opts: RunOptions | None = None,
) -> dict[str, Any]:
    """Run the full isolated E2E pipeline on selected series; return structured report."""
    opts = opts or RunOptions()
    t0 = time.monotonic()
    started_at = datetime.now(UTC).isoformat(timespec="seconds")
    selection = _selection_label(opts)
    prep = _prepare_run(regression_dir, opts)
    total_chapters = sum(len(s["chapters"]) for s in prep.selected)
    review_mode = "claude" if opts.use_claude else "oracle"
    _log(
        f"Starting E2E: {len(prep.selected)} series, {total_chapters} chapters, "
        f"db={prep.eff_db_name}, ml_model={prep.eff_ml_model or 'off'}, "
        f"convert={'fast-fake' if opts.fast_convert else 'real'}, mode={review_mode}"
    )

    scratch_dir = Path(tempfile.mkdtemp(prefix="mp-e2e-"))
    cfg: config.Config | None = None
    timings, spy = _StageTimings(), _CandidateSpy()
    scratch_to_prod: dict[str, int] = {}
    prod_to_scratch_sid: dict[int, int] = {}
    suw_ch_to_pf: Mapping[int, int] = {}
    process_rounds, clip_sha = 0, ""
    try:
        cfg, cfg_path = e2e_scratch_config(
            machine_cfg, scratch_dir, db_name=prep.eff_db_name, ml_model=prep.eff_ml_model
        )
        clip_sha = verify_clip_sha(cfg, prep.manifest, prep.eff_ml_model)
        _init_scratch_db(cfg, regression_dir / "knowledge", prep.selected, t0)
        fakes = _populate_fakes(cfg, prep.selected, regression_dir)
        suw_ch_to_pf = fakes.suw_ch_to_pf
        timings.seed = time.monotonic() - t0

        net_ctx = _network_guard() if opts.enforce_network_guard else nullcontext()
        conv_ctx = _fast_convert_patch() if opts.fast_convert else nullcontext()
        with net_ctx, conv_ctx, _spy_candidates(spy), _workflow_progress_logging():
            scratch_to_prod, prod_to_scratch_sid = _run_intake_phase(cfg, fakes, prep.selected, timings)
            ostate = _OracleState(prep.oracle_data, scratch_to_prod, set(), opts.record_oracle_path)
            process_rounds = _run_process_phase(
                _ProcessCtx(cfg, cfg_path, fakes, prep.selected, prod_to_scratch_sid, ostate, opts, timings)
            )
            _run_export_phase(cfg, fakes, timings)

        t_ver = time.monotonic()
        scratch_to_prod_sid = {v: k for k, v in prod_to_scratch_sid.items()}
        with closing(db.connect(cfg)) as conn:
            per_series, published_files, chapter_outcomes = verify_published_outputs(
                cfg, conn, total_chapters, scratch_to_prod_sid, suw_ch_to_pf
            )
            _check_must_catch(conn, prep.selected, suw_ch_to_pf)
            check_semantic_only_safety(conn, spy.semantic_only)
            junk_stats = _collect_junk_stats(conn, cfg, set(scratch_to_prod), review_mode, spy)
        timings.verify = time.monotonic() - t_ver
        timings.total = time.monotonic() - t0
    except E2EAssertionError as exc:
        timings.total = time.monotonic() - t0
        rinputs = _ReportInputs(
            started_at,
            selection,
            prep.eff_db_name,
            prep.eff_ml_model,
            clip_sha,
            bool(cfg["junk"]["ml_auto_junk"]) if cfg is not None else False,
            opts,
            timings,
            process_rounds,
            spy,
            manifest_sha256=prep.manifest_sha256,
            oracle_sha256=prep.oracle_sha256,
        )
        _attach_failure_report(exc, cfg, rinputs, _IdMaps(scratch_to_prod, prod_to_scratch_sid, suw_ch_to_pf))
        raise
    else:
        rinputs = _ReportInputs(
            started_at,
            selection,
            prep.eff_db_name,
            prep.eff_ml_model,
            clip_sha,
            bool(cfg["junk"]["ml_auto_junk"]),
            opts,
            timings,
            process_rounds,
            spy,
            manifest_sha256=prep.manifest_sha256,
            oracle_sha256=prep.oracle_sha256,
        )
        _log(
            f"PASSED in {timings.total:.1f}s: {len(per_series)} series, "
            f"{sum(s['chapters'] for s in per_series)} confirmed chapters, "
            f"ml_model={prep.eff_ml_model or 'off'}, semantic_only_captured={len(spy.semantic_only)}"
        )
        return _build_report(
            rinputs, _ReportData(per_series, junk_stats, published_files, chapter_outcomes), passed=True
        )
    finally:
        _cleanup_scratch(cfg, scratch_dir, opts, prep.eff_db_name)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for `python -m tests.e2e_regression`."""
    parser = argparse.ArgumentParser(description="Run isolated E2E regression packs through intake/process/export.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--pack", choices=("diverse", "targets", "all"), default="all", help="regression pack to run")
    group.add_argument("--series", nargs="+", default=(), help="specific series IDs (e.g. s105 s469)")
    parser.add_argument("--regression-dir", type=Path, default=archiver.DEFAULT_OUT, help="regression archive folder")
    parser.add_argument("--config", type=Path, default=config.ROOT / "config.yaml", help="machine config.yaml")
    parser.add_argument("--ml-model", default=None, help="override junk.ml_model (empty string disables ML)")
    parser.add_argument("--fast-convert", action="store_true", help="use fake image tools instead of real binaries")
    parser.add_argument("--claude", action="store_true", help="run real `junk review` instead of oracle.json")
    parser.add_argument(
        "--claude-token-env",
        default="CLAUDE_REVIEW_OAUTH_TOKEN",
        help="env var fallback for Claude token when --claude is set",
    )
    parser.add_argument("--record-oracle", type=Path, default=None, help="write unmatched candidates JSON on failure")
    parser.add_argument("--keep-scratch", action="store_true", help="keep scratch folder and PostgreSQL DB after run")
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="write Markdown + JSON report to PATH (default: state/e2e-reports/e2e-<timestamp>-<label>.md/.json)",
    )
    parser.add_argument("--no-report", action="store_true", help="do not write Markdown/JSON report files")
    args = parser.parse_args(argv)

    machine_cfg = real_load(args.config, env={})
    token = machine_cfg["junk"]["claude_token"] or os.environ.get(args.claude_token_env)
    opts = RunOptions(
        pack=None if args.series else args.pack,
        series_tokens=tuple(args.series),
        ml_model=args.ml_model,
        fast_convert=args.fast_convert,
        use_claude=args.claude,
        claude_token=token,
        record_oracle_path=args.record_oracle,
        keep_scratch=args.keep_scratch,
    )
    label = _selection_label(opts)
    try:
        report = run_e2e(args.regression_dir, machine_cfg, opts)
    except E2EAssertionError as exc:
        if not args.no_report and exc.report is not None:
            md_path, json_path = write_report_files(exc.report, args.report, label)
            _log(f"Wrote failure report to {md_path} and {json_path}")
        sys.stderr.write(f"E2E FAILED: {exc}\n")
        return 1
    except (ValueError, FileNotFoundError, db.Error, OSError, RuntimeError) as exc:
        if not args.no_report:
            minimal = _build_report(
                _ReportInputs(
                    started_at=datetime.now(UTC).isoformat(timespec="seconds"),
                    selection=label,
                    db_name=opts.db_name or f"mp_test_e2e_{os.getpid()}",
                    ml_model=opts.ml_model or "",
                    clip_sha256="",
                    ml_auto_junk=False,
                    opts=opts,
                    timings=_StageTimings(),
                    process_rounds=0,
                    spy=_CandidateSpy(),
                ),
                _ReportData([], _empty_junk_stats(_CandidateSpy())),
                passed=False,
                error=str(exc),
            )
            md_path, json_path = write_report_files(minimal, args.report, label)
            _log(f"Wrote failure report to {md_path} and {json_path}")
        sys.stderr.write(f"E2E FAILED: {exc}\n")
        return 1

    if not args.no_report:
        md_path, json_path = write_report_files(report, args.report, label)
        _log(f"Wrote report to {md_path} and {json_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
