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
from collections.abc import Mapping
from contextlib import closing, contextmanager, nullcontext
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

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
    images,
    intake,
    lock,
    names,
    process,
    settings,
    state,
    workflow,
)
from manga_pipeline.clients import suwayomi as suwayomi_client
from manga_pipeline.convert import image as convert_image
from manga_pipeline.convert import tools as convert_tools
from manga_pipeline.convert import vship as convert_vship
from manga_pipeline.db import sql
from manga_pipeline.junk import (
    decision_store,
    dossier_store,
    marks,
    ml_scorer,
    propose,
    question_store,
    review,
)
from manga_pipeline.metadata import human as metadata_human
from manga_pipeline.metadata import ids as metadata_ids
from scripts import archive_regression_packs as archiver
from scripts import convert_decisions, junk_journal

from tests import real_load_machine
from tests.builders import settle as settle_mtime
from tests.builders import shared_values
from tests.conftest import block_network
from tests.fakes import convert as fake_convert
from tests.fakes.discord import FakeDiscord
from tests.fakes.kavita import FakeKavita
from tests.fakes.sources import FakeSources, fake_sources
from tests.fakes.suwayomi import FakeSuwayomi

if TYPE_CHECKING:
    from collections.abc import Generator, Sequence

LIBRARY_ID = 4
LOGIN = {"host": "localhost", "port": 5432, "user": "mp_test", "password": "mp_test"}
TOOLS = ("avifenc", "jpegtran", "oxipng", "vship")
TOKEN_ENV = f"{config.ENV_PREFIX}_JUNK_CLAUDE_TOKEN"
MAX_PROCESS_ROUNDS = 8
MAX_EXPORT_ROUNDS = 3
MIN_STRIP_HEIGHT_PX = 1500
DEFAULT_REPORT_DIR = config.ROOT / "state" / "e2e-reports"
STATE_FILE = "e2e_state.json"

_LEGACY_KEY_KIND: dict[str, str] = {
    "page": "signature",
    "block": "signature",
    "band": "signature",
    "piece": "signature",
    "probe": "signature",
    "logo": "template",
    "badge": "template",
}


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
    ml_auto_junk: bool = True
    fast_convert: bool = False
    use_claude: bool = False
    claude_model: str = ""
    claude_token: str | None = None
    record_oracle_path: Path | None = None
    keep_scratch: bool = False
    keep_series_decisions: bool = False
    stop_for_human: bool = False
    resume_dir: Path | None = None
    journal_path: Path | None = None
    export_journal_path: Path | None = None
    decided_dir: Path | None = None
    db_name: str | None = None
    enforce_network_guard: bool = True
    max_process_rounds: int = MAX_PROCESS_ROUNDS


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
class OracleState:
    """Mutable state carried across process rounds when resolving candidates from oracle.json."""

    oracle_data: Mapping[str, Any]
    scratch_to_prod: Mapping[str, int]
    applied_cuts: set[str]
    record_oracle_path: Path | None


@dataclass
class CandidateSpy:
    """Captured `propose.run` picks across a run (both `semantic_only` and trigger stats)."""

    semantic_only: set[tuple[str, str, str]] = field(default_factory=set)
    picked: dict[tuple[str, str, str], dict[str, Any]] = field(default_factory=dict)


@dataclass
class StageTimings:
    """Wall-clock seconds spent in each stage of an E2E run."""

    seed: float = 0.0
    intake: float = 0.0
    process: float = 0.0
    export: float = 0.0
    verify: float = 0.0
    total: float = 0.0
    process_rounds: list[dict[str, Any]] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        """Return stage timings as a JSON-serializable report dict."""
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
    machine_cfg: config.MachineConfig,
    scratch_dir: Path,
    *,
    db_name: str,
    ml_model: str,
    ml_auto_junk: bool = True,
) -> tuple[config.Config, Path]:
    """Write an isolated scratch config.yaml under `scratch_dir`; return `(cfg, cfg_path)`.

    The scratch database takes cfg's shared settings once it exists (`_init_scratch_db`).
    """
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
    (paths_map["candidates"] / question_store.DECIDED).mkdir(parents=True, exist_ok=True)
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
    raw["preflight"]["min_free_mb"] = 0
    raw["convert"]["min_scratch_free_mb"] = 0
    raw["junk"]["ocr_device"] = machine_cfg["junk"]["ocr_device"]
    raw["junk"]["ocr_workers"] = machine_cfg["junk"]["ocr_workers"]
    raw["junk"]["claude_path"] = machine_cfg["junk"]["claude_path"]
    tools_cfg = machine_cfg["tools"]
    for name in TOOLS:
        raw["tools"][name] = Path(config.abs_path(tools_cfg[name])).as_posix()

    cfg_path = scratch_dir / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    shared = {
        **config.shared_schema(),
        "kavita.library_id": LIBRARY_ID,
        "preflight.min_share_free_mb": 0,
        "junk.ml_model": ml_model,
        "junk.ml_auto_junk": ml_auto_junk,
    }
    return config.with_shared(real_load_machine(cfg_path, env={}), shared), cfg_path


def drop_database(cfg: config.MachineConfig) -> None:
    """Drop an isolated `mp_test_*` scratch database; refuses any non-test database name."""
    db_name = cfg["database"]["name"]
    if not db_name.startswith("mp_test_"):
        msg = f"refusing to drop non-test database {db_name!r}"
        raise ValueError(msg)
    with closing(db.open_connection(cfg, db.MAINTENANCE_DATABASE)) as conn:
        conn.execute(sql.SQL("DROP DATABASE IF EXISTS {}").format(sql.Identifier(db_name)))


def restore_legacy(conn: db.Connection, folder: Path) -> dict[str, int]:
    """Copy a pack's legacy junk_* tables into the empty tables; return each table's row count."""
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


def restore_and_convert(
    conn: db.Connection,
    knowledge_dir: Path,
    decided_read_root: Path,
    strip_rules_keys: Sequence[str],
    *,
    keep_series_decisions: bool = False,
) -> dict[str, int]:
    """Restore legacy tables + embeddings, run `convert_decisions.convert` reading `decided_read_root`, and strip."""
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

    conv_report = convert_decisions.convert(conn, decided_read_root)

    keys = list(strip_rules_keys)
    with db.transaction(conn):
        if keys and not keep_series_decisions:
            conn.execute("SET CONSTRAINTS ALL DEFERRED")
            conn.execute(
                """UPDATE decision SET resolves = NULL
                WHERE resolves IN (SELECT id FROM decision WHERE series_key = ANY(%s))""",
                (keys,),
            )
            conn.execute(
                """DELETE FROM embedding
                WHERE images IN (SELECT images FROM decision WHERE series_key = ANY(%s) AND images IS NOT NULL)
                  AND images NOT IN (
                      SELECT images FROM decision WHERE NOT (series_key = ANY(%s)) AND images IS NOT NULL
                  )""",
                (keys, keys),
            )
            conn.execute(
                "DELETE FROM act_row WHERE decision IN (SELECT id FROM decision WHERE series_key = ANY(%s))",
                (keys,),
            )
            conn.execute("DELETE FROM decision WHERE series_key = ANY(%s)", (keys,))
            conn.execute("DELETE FROM sighting WHERE series_key = ANY(%s)", (keys,))
            conn.execute("DELETE FROM repeating_key WHERE series_key = ANY(%s)", (keys,))

        counts["converted_decisions"] = conv_report.converted_decisions
        counts["embedding"] = int(db.one_row(conn, "SELECT count(*) FROM embedding", ())[0])
        counts["decision"] = int(db.one_row(conn, "SELECT count(*) FROM decision", ())[0])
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


def populate_fakes(
    cfg: config.Config,
    selected_series: Sequence[Mapping[str, Any]],
    regression_dir: Path,
    *,
    stage_overrides: bool = True,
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

        if stage_overrides and entry.get("has_override"):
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
def spy_candidates(spy: CandidateSpy) -> Generator[None]:
    """Wrap `propose.run` to capture every proposal's `(key_kind, key_value)`, reasons, and `semantic_only` flag."""
    real_run = propose.run

    def _wrapped(cv, units, decisions, opts):
        res = real_run(cv, units, decisions, opts)
        by_id = {u["id"]: u for u in units}
        spots_by_id = {s["id"]: s for s in res.lookup.extras.spots}
        place_by_id = {p["id"]: p for p in res.lookup.extras.placements}
        for prop in res.proposals.values():
            key_pair: tuple[str, str] | None = None
            ukind = "unknown"
            u = by_id.get(prop.unit_id)
            if u is not None and u.get("signature"):
                key_pair = ("signature", str(u["signature"]))
                ukind = str(u["kind"])
            elif prop.unit_id in spots_by_id:
                sp = spots_by_id[prop.unit_id]
                reps = sp["reps"] or (sp["template"],)
                key_pair = ("template", str(reps[0]))
                ukind = "spot"
            elif prop.unit_id in place_by_id:
                pl = place_by_id[prop.unit_id]
                # decision_key.key_value (sightings key placements by template_id)
                key_pair = ("template", str(pl["key_value"]))
                ukind = "placement"
            if key_pair is None:
                continue
            ident = (decisions.series_key, key_pair[0], key_pair[1])
            reason_set = set(prop.reasons)
            is_sem_only = reason_set == {propose.REASON_SEMANTIC}
            if is_sem_only:
                spy.semantic_only.add(ident)
            rec = spy.picked.setdefault(
                ident,
                {"kind": ukind, "reasons": set(), "semantic_only": False},
            )
            rec["reasons"].update(reason_set)
            if is_sem_only:
                rec["semantic_only"] = True
        return res

    propose.run = _wrapped
    try:
        yield
    finally:
        propose.run = real_run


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
    with closing(db.connect(cfg)) as conn, lock.held(conn, [workflow.owner(part)], lock.SHARED):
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


def _oracle_key_kind(dec: Mapping[str, Any]) -> str:
    if isinstance(dec.get("key_kind"), str):
        return str(dec["key_kind"])
    raw = str(dec.get("kind", ""))
    return _LEGACY_KEY_KIND.get(raw, raw)


def _oracle_nature(dec: Mapping[str, Any]) -> str:
    if isinstance(dec.get("nature"), str):
        return str(dec["nature"])
    raw = str(dec.get("verdict", ""))
    if raw == "keep":
        return "content"
    return raw


def keys_match(key_kind: str, a: str, b: str) -> bool:
    """Return True if oracle key `a` matches open question / dossier key `b` under `key_kind`."""
    try:
        if key_kind == "signature":
            return images.matches(images.sig_from_str(a), images.sig_from_str(b))
        if key_kind == "template":
            if a == b:
                return True
            if "|" not in a and "|" not in b:
                return bool(marks.same_variant(marks.Template.from_key(a), marks.Template.from_key(b)))
            return False
    except (ValueError, OSError):
        return False
    return a == b


def _question_keys(row: question_store.QuestionRow) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = [(row.key_kind, row.key_value)]
    out.extend((ek.key_kind, ek.key_value) for ek in row.meta.extra_keys if ek.key_kind != "wording")
    if row.key_kind == "template" and row.meta.found_by == "spot":
        out.extend(("template", rep) for rep in row.meta.spot_reps)
    return out


def _dossier_ops(document: Mapping[str, Any]) -> list[dict[str, Any]]:
    edit = document.get("edit")
    if not isinstance(edit, Mapping):
        return []
    ops = edit.get("ops")
    if not isinstance(ops, list):
        return []
    return [op for op in ops if isinstance(op, dict)]


def match_oracle_question(
    row: question_store.QuestionRow,
    ser_oracle: Mapping[str, Any],
) -> dict[str, Any] | None:
    """Find the first matching oracle verdict in `expected_new` -> `series_decisions` -> `series_ml_decisions`."""
    qkeys = _question_keys(row)
    for bucket in ("expected_new", "series_decisions", "series_ml_decisions"):
        for dec in ser_oracle.get(bucket, []):
            d_kk = _oracle_key_kind(dec)
            d_kv = str(dec.get("resigned_key") or dec.get("key", ""))
            if any(kk == d_kk and keys_match(kk, d_kv, kv) for kk, kv in qkeys):
                return dict(dec)
    return None


def _resolve_candidates_oracle(conn: db.Connection, _cfg: config.Config, ostate: OracleState) -> None:
    """Resolve open questions from `oracle.json` atomically, or fail fast naming unmatched questions."""
    open_rows = question_store.open_rows(conn)
    if not open_rows:
        return

    at = db.now(conn)
    batch_items: list[review.BatchItem] = []
    unmatched: list[dict[str, Any]] = []

    for row in open_rows:
        sk = row.series_key
        prod_sid = ostate.scratch_to_prod.get(sk)
        ser_oracle = ostate.oracle_data.get("series", {}).get(str(prod_sid), {}) if prod_sid is not None else {}
        hit = match_oracle_question(row, ser_oracle)
        if hit is None:
            unmatched.append(
                {
                    "prod_series_id": prod_sid,
                    "scratch_rules_key": sk,
                    "question_id": row.id,
                    "key_kind": row.key_kind,
                    "key_value": row.key_value,
                    "unit_kind": row.meta.unit_kind,
                    "reasons": list(row.reasons),
                    "folder": row.folder,
                }
            )
            continue
        batch_items.append(review.BatchItem(row.id, _oracle_nature(hit)))

    if batch_items:
        review.decide_batch(conn, batch_items, None, at)
        return

    if unmatched:
        if ostate.record_oracle_path is not None:
            archiver.write_json_atomic(ostate.record_oracle_path, {"unmatched": unmatched})
            _log(f"Wrote {len(unmatched)} unmatched question(s) to {ostate.record_oracle_path}")
        first = unmatched[0]
        msg = (
            f"{len(unmatched)} unmatched question(s); first: series s{first['prod_series_id']} "
            f"({first['scratch_rules_key']!r}) qid={first['question_id']} key_kind={first['key_kind']} "
            f"unit_kind={first['unit_kind']} reasons={first['reasons']!r} folder={first['folder']}"
        )
        raise UnmatchedCandidateError(msg)


def run_claude_review(
    cfg: config.Config,
    cfg_path: Path,
    token: str,
    *,
    allow_unsure: bool = False,
) -> None:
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
            """SELECT id, series_key, key_kind, unsure, reviews
            FROM question
            WHERE closed_at IS NULL AND (unsure OR reviews >= %s)""",
            (limit,),
        ).fetchall()
    if stuck:
        if allow_unsure:
            _log(f"junk review left {len(stuck)} unsure/stuck question(s) for human review")
            return
        sample = [dict(r) for r in stuck[:5]]
        msg = f"junk review left {len(stuck)} unsure/stuck question(s): {sample}"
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


def _removed_canvas_spans(conn: db.Connection, ch_id: int, ops: Sequence[Mapping[str, Any]]) -> list[dict[str, int]]:
    pages = conn.execute(
        "SELECT page_index, width, height FROM page WHERE chapter_id = %s ORDER BY page_index",
        (ch_id,),
    ).fetchall()
    if not pages:
        return []
    widths = Counter(int(r["width"]) for r in pages)
    modal_w = widths.most_common(1)[0][0]
    offsets: dict[int, tuple[int, int, int]] = {}
    y = 0
    for r in pages:
        pidx = int(r["page_index"])
        w = int(r["width"])
        h = int(r["height"])
        scaled_h = round(h * modal_w / w) if w > 0 else h
        offsets[pidx] = (y, h, scaled_h)
        y += scaled_h
    spans: list[dict[str, int]] = []
    for op in ops:
        kind = op.get("op")
        if kind == "remove_page" and int(op["page"]) in offsets:
            top, _, sh = offsets[int(op["page"])]
            spans.append({"start": top, "end": top + sh})
        elif kind == "remove_rows" and int(op["page"]) in offsets:
            top, h, sh = offsets[int(op["page"])]
            r0, r1 = int(op["rows"][0]), int(op["rows"][1])
            s0 = top + (round(r0 * sh / h) if h > 0 else r0)
            s1 = top + (round(r1 * sh / h) if h > 0 else r1)
            spans.append({"start": s0, "end": s1})
    return spans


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
    dossier = dossier_store.latest_for_chapter(conn, ch_id)
    if dossier is None:
        return f"s{sid} pf={orig_pf_id} (ch={ch_id}): no dossier row"
    ops = _dossier_ops(dossier.document)
    if mc["kind"] == "page":
        page_idx = int(mc["page"])
        dropped = {int(op["page"]) for op in ops if op.get("op") == "remove_page"}
        if page_idx not in dropped:
            return (
                f"s{sid} pf={orig_pf_id} (ch={ch_id}): target page {page_idx} passed clean (dropped={sorted(dropped)})"
            )
        return None

    judged = _load_judged_units(conn, dossier.id)
    sig_val = mc.get("sig")
    matched = False
    if isinstance(sig_val, str) and sig_val:
        matched = any(
            ju.nature == "junk"
            and ju.resolution == "removed"
            and ju.key_kind == "signature"
            and keys_match("signature", sig_val, ju.key_value)
            for ju in judged
        )
    removed_spans = _removed_canvas_spans(conn, ch_id, ops)
    if not matched and isinstance(mc.get("row_span"), list) and len(mc["row_span"]) == 2:
        matched = strip_span_covered(removed_spans, mc["row_span"])
    if not matched:
        return (
            f"s{sid} pf={orig_pf_id} (ch={ch_id}): target strip block {sig_val} "
            f"({mc.get('where')}, {mc.get('note')}) not removed (removed_spans={len(removed_spans)})"
        )
    return None


def _check_must_catch(
    conn: db.Connection,
    selected_series: Sequence[Mapping[str, Any]],
    suw_ch_to_pf: Mapping[int, int],
) -> None:
    """Verify every `must_catch` unit in selected series was removed in `dossier`/`judged_unit`."""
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
    """Assert 0 `semantic_only` units entered `decision (determiner='ml')` and all ML predictions are `held`."""
    if not captured:
        return
    ml_rows = conn.execute(
        """SELECT d.series_key, dk.key_kind, dk.key_value
        FROM decision d
        JOIN decision_key dk ON dk.decision_id = d.id AND dk.active
        WHERE d.active AND d.determiner = 'ml'"""
    ).fetchall()
    ml_set = {(str(r["series_key"]), str(r["key_kind"]), str(r["key_value"])) for r in ml_rows}
    bad_ml = sorted(captured & ml_set)
    if bad_ml:
        msg = f"semantic_only unit(s) Auto-JUNKed by ML: {bad_ml}"
        raise E2EAssertionError(msg)

    pred_rows = conn.execute(
        "SELECT series_key, key_kind, key_value, outcome FROM ml_prediction WHERE nature = 'junk' AND outcome <> 'held'"
    ).fetchall()
    bad_pred = [
        (str(r["series_key"]), str(r["key_kind"]), str(r["key_value"]), str(r["outcome"]))
        for r in pred_rows
        if (str(r["series_key"]), str(r["key_kind"]), str(r["key_value"])) in captured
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
        LEFT JOIN dossier d ON d.id = f.junk_dossier
        LEFT JOIN chapter c ON c.id = d.chapter_id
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
    propose.REASON_NEAR: "near_decision",
    propose.REASON_RECURRING: "recurrence",
    propose.REASON_AFTER_CREDIT: "tail_piece",
    propose.REASON_BESIDE_TAKEN: "beside_junk",
    propose.REASON_MEMBER_OF_PROPOSED: "rest_of_block",
    propose.REASON_SHAPE_OUTLIER: "page_size",
    propose.REASON_LAST_PLAIN_COLOUR: "page_text",
    propose.REASON_SPOT: "logo_rule",
    propose.REASON_KEYWORD: "ocr_keyword",
    propose.REASON_DOMAIN: "ocr_keyword",
    propose.REASON_QR: "ocr_keyword",
    propose.REASON_SEMANTIC: "clip_similarity",
    propose.REASON_WORDING_SIZE: "other",
    propose.REASON_PAGE_END_TEXT: "page_text",
    propose.REASON_OFFERED: "offered",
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
    """Categorize 1 `; `-delimited reason from `propose` or `question.reasons`."""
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
    if isinstance(row, Mapping):
        determiner = str(row["determiner"]) if "determiner" in row else str(row.get("decider", ""))
    else:
        cols = set(row.keys())
        determiner = str(row["determiner"]) if "determiner" in cols else str(row["decider"])
    sk = str(row["series_key"])
    if determiner == "rule":
        return "heuristic_rule"
    if determiner == decision_store.AGREEMENT or sk not in ("", chapter_series_key):
        return "cross_series_agreement"
    mapped = {
        decision_store.ML: "ml_auto_junk",
        "claude": "claude",
        "import": "import",
        "human": "oracle" if review_mode == "oracle" else "human",
    }
    return mapped.get(determiner, determiner)


@dataclass
class EditTally:
    """Running counters accumulated while scanning `dossier` / `judged_unit` rows for a report."""

    review_mode: str
    removed_counts: Counter[tuple[str, str]] = field(default_factory=Counter)
    removed_px: Counter[tuple[str, str]] = field(default_factory=Counter)
    strip_by_why: dict[str, dict[str, int]] = field(default_factory=dict)
    pages_dropped: int = 0
    bands_cropped: int = 0
    logos_blanked: int = 0
    strip_ranges: int = 0
    strip_px_total: int = 0


class JudgedUnitRow(NamedTuple):
    """1 decoded row from `judged_unit` joined with its dossier's `series_key`."""

    dossier_id: int
    unit_no: int
    series_key: str
    key_kind: str
    key_value: str
    nature: str
    determiner: str
    decision_id: int | None
    rule: str | None
    resolution: str | None
    note: str | None


def _load_dossier(conn: db.Connection, dossier_id: int) -> dossier_store.DossierRow | None:
    row = conn.execute(
        """SELECT id, series_key, chapter_id, published_file_id, content_digest, decided_at, rounds, units,
            proposals, natures, resolutions, segment_version, ocr_version, document
        FROM dossier WHERE id = %s""",
        (dossier_id,),
    ).fetchone()
    if row is None:
        return None
    return dossier_store.DossierRow(
        int(row["id"]),
        str(row["series_key"]),
        None if row["chapter_id"] is None else int(row["chapter_id"]),
        None if row["published_file_id"] is None else int(row["published_file_id"]),
        str(row["content_digest"]),
        str(row["decided_at"]),
        int(row["rounds"]),
        int(row["units"]),
        int(row["proposals"]),
        json.loads(str(row["natures"])),
        json.loads(str(row["resolutions"])),
        int(row["segment_version"]),
        None if row["ocr_version"] is None else str(row["ocr_version"]),
        json.loads(str(row["document"])),
    )


def _load_judged_units(conn: db.Connection, dossier_id: int) -> list[JudgedUnitRow]:
    rows = conn.execute(
        """SELECT j.dossier_id, j.unit_no, d.series_key, j.key_kind, j.key_value, j.nature,
            j.determiner, j.decision_id, j.rule, j.resolution, j.note
        FROM judged_unit j
        JOIN dossier d ON d.id = j.dossier_id
        WHERE j.dossier_id = %s
        ORDER BY j.unit_no""",
        (dossier_id,),
    ).fetchall()
    return [
        JudgedUnitRow(
            int(r["dossier_id"]),
            int(r["unit_no"]),
            str(r["series_key"]),
            str(r["key_kind"]),
            str(r["key_value"]),
            str(r["nature"]),
            str(r["determiner"]),
            None if r["decision_id"] is None else int(r["decision_id"]),
            None if r["rule"] is None else str(r["rule"]),
            None if r["resolution"] is None else str(r["resolution"]),
            None if r["note"] is None else str(r["note"]),
        )
        for r in rows
    ]


def tally_dossier(
    dossier: dossier_store.DossierRow,
    judged: Sequence[JudgedUnitRow],
    layout: str,
    tally: EditTally,
) -> None:
    """Tally 1 chapter's `dossier` edit ops and `judged_unit` rows into `tally`."""
    chapter_sk = dossier.series_key
    by_unit = {ju.unit_no: ju for ju in judged}
    ops = _dossier_ops(dossier.document)
    for ju in judged:
        method = method_from_row(
            {"determiner": ju.determiner, "series_key": ju.series_key},
            chapter_sk,
            tally.review_mode,
        )
        if ju.resolution in ("removed", "blanked", "infilled"):
            prefix = "strip:" if layout == "strip" else ""
            tally.removed_counts[(f"{prefix}{ju.key_kind}", method)] += 1
        if ju.resolution in {"blanked", "infilled"}:
            tally.logos_blanked += 1

    for op in ops:
        kind = op.get("op")
        if kind == "remove_page":
            tally.pages_dropped += 1
        elif kind == "remove_rows":
            r0, r1 = int(op["rows"][0]), int(op["rows"][1])
            px = max(0, r1 - r0)
            if layout == "strip":
                tally.strip_ranges += 1
                tally.strip_px_total += px
                cause = op.get("cause", {})
                why = str(cause.get("reason") or cause.get("rule") or cause.get("kind") or "unknown")
                rec = tally.strip_by_why.setdefault(why, {"count": 0, "strip_px": 0})
                rec["count"] += 1
                rec["strip_px"] += px
                uid = cause.get("unit")
                ju = by_unit.get(int(uid)) if isinstance(uid, int) else None
                if ju is not None:
                    method = method_from_row(
                        {"determiner": ju.determiner, "series_key": ju.series_key},
                        chapter_sk,
                        tally.review_mode,
                    )
                    tally.removed_px[(f"strip:{ju.key_kind}", method)] += px
            else:
                tally.bands_cropped += 1


def _empty_junk_stats(spy: CandidateSpy) -> dict[str, Any]:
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
    _cfg: config.Config,
    target_keys: set[str],
    review_mode: str,
    spy: CandidateSpy,
) -> dict[str, Any]:
    """Collect junk detection & decision-method breakdown from `dossier`, `judged_unit`, `ml_prediction`, `decision`."""
    if not target_keys:
        target_keys = {
            str(r["rules_key"])
            for r in conn.execute("SELECT rules_key FROM series WHERE rules_key IS NOT NULL AND rules_key <> ''")
        }
    tally = EditTally(review_mode=review_mode)

    d_rows = conn.execute(
        """SELECT d.id, COALESCE(sc.layout, 'pages') AS layout
        FROM dossier d
        LEFT JOIN chapter c ON c.id = d.chapter_id
        LEFT JOIN series_conversion sc ON sc.series_id = c.series_id
        WHERE d.id IN (
            SELECT junk_dossier FROM published_file WHERE junk_dossier IS NOT NULL
        ) OR d.chapter_id IN (
            SELECT id FROM chapter WHERE status <> 'done'
        )
        ORDER BY d.id"""
    ).fetchall()
    for dr in d_rows:
        did = int(dr["id"])
        dossier = _load_dossier(conn, did)
        if dossier is None:
            continue
        judged = _load_judged_units(conn, did)
        tally_dossier(dossier, judged, str(dr["layout"]), tally)

    base = _empty_junk_stats(spy)
    ml_preds = [
        {
            "kind": str(r["key_kind"]),
            "verdict": str(r["nature"]),
            "outcome": str(r["outcome"]),
            "count": int(r["n"]),
        }
        for r in conn.execute(
            """SELECT key_kind, nature, outcome, count(*) AS n
            FROM ml_prediction
            GROUP BY key_kind, nature, outcome
            ORDER BY key_kind, nature, outcome"""
        )
    ]

    target_dec_counts: Counter[tuple[str, str, str]] = Counter()
    if target_keys:
        for r in conn.execute(
            """SELECT d.series_key, COALESCE(pk.key_kind, 'decision') AS key_kind, d.nature, d.determiner
            FROM decision d
            LEFT JOIN LATERAL (
                SELECT dk.key_kind FROM decision_key dk
                WHERE dk.decision_id = d.id AND dk.active
                ORDER BY CASE dk.key_kind WHEN 'signature' THEN 0 WHEN 'template' THEN 1 ELSE 2 END, dk.key_value
                LIMIT 1
            ) pk ON TRUE
            WHERE d.active AND d.series_key = ANY(%s)""",
            (sorted(target_keys),),
        ):
            method = method_from_row(r, str(r["series_key"]), review_mode)
            target_dec_counts[(str(r["key_kind"]), method, str(r["nature"]))] += 1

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
                "### Local ML Scorer Predictions (`ml_prediction`)",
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
                "### New Target-Series Decisions Written (`decision`)",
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


def replay_human_source_ids(
    cfg: config.Config,
    selected: Sequence[Mapping[str, Any]],
    manga_to_prod: Mapping[int, int],
) -> int:
    """Replay archived `origin='human'` `series_source_id` rows onto unadmitted scratch series."""
    human_by_prod: dict[int, list[tuple[str, str]]] = {}
    for entry in selected:
        pairs = [
            (str(row["source"]), str(row["source_id"]))
            for row in entry.get("source_ids", [])
            if row.get("origin") == "human"
        ]
        if pairs:
            human_by_prod[int(entry["prod_series_id"])] = pairs
    if not human_by_prod:
        return 0

    replayed = 0
    with closing(db.connect(cfg)) as conn:
        rows = conn.execute(
            """SELECT s.id, s.admitted_at, s.status, sm.manga_id
            FROM series s
            JOIN suwayomi_manga sm ON sm.series_id = s.id
            ORDER BY s.id"""
        ).fetchall()
        for r in rows:
            mid = int(r["manga_id"])
            if mid not in manga_to_prod:
                continue
            prod_sid = manga_to_prod[mid]
            if prod_sid not in human_by_prod or r["admitted_at"] is not None:
                continue
            sc_sid = int(r["id"])
            for src, sid_val in human_by_prod[prod_sid]:
                metadata_human.set_id(conn, sc_sid, src, None if sid_val == metadata_ids.NONE else sid_val)
            if str(r["status"]) == "needs_human":
                metadata_human.new_series(conn, sc_sid)
            replayed += 1
    if replayed > 0:
        _log(f"Replayed origin='human' source_ids for {replayed} series")
    return replayed


def seed_series_conversion(
    cfg: config.Config,
    selected: Sequence[Mapping[str, Any]],
    prod_to_scratch_sid: Mapping[int, int],
) -> int:
    """Seed archived `layout` and `page_aspect` (`origin='record'`) into `series_conversion`."""
    seeded = 0
    with closing(db.connect(cfg)) as conn, db.transaction(conn):
        for entry in selected:
            sc_sid = prod_to_scratch_sid[int(entry["prod_series_id"])]
            layout = str(entry["layout"])
            raw_pa = entry.get("page_aspect")
            pa: str | None = None
            if layout == "pages" and isinstance(raw_pa, str) and raw_pa.strip():
                parsed = json.loads(raw_pa)
                if isinstance(parsed, list) and parsed:
                    if not all(isinstance(a, (int, float)) and not isinstance(a, bool) for a in parsed):
                        msg = f"s{entry['prod_series_id']} page_aspect must be a list of numbers, got {raw_pa!r}"
                        raise E2EAssertionError(msg)
                    pa = raw_pa
            aspect_origin = "record" if pa is not None else None
            cur = conn.execute(
                """INSERT INTO series_conversion (series_id, layout, page_aspect, aspect_origin, origin)
                VALUES (%s, %s, %s, %s, 'record')
                ON CONFLICT (series_id) DO NOTHING""",
                (sc_sid, layout, pa, aspect_origin),
            )
            seeded += cur.rowcount
    _log(f"Seeded series_conversion for {seeded}/{len(selected)} series")
    return seeded


def _run_intake_passes(
    cfg: config.Config,
    fakes: _Fakes,
    selected: Sequence[Mapping[str, Any]],
) -> None:
    """Run intake pass 1, replay human source_ids, run pass 2, and run pass 3 if any were replayed."""
    # Pass 1 discovers downloads and checks new series; replay human source_ids before pass 2 admits them;
    # pass 3 validates chapters of series unblocked by the replay.
    _run_part(cfg, intake, fakes)
    replayed = replay_human_source_ids(cfg, selected, fakes.manga_to_prod)
    _run_part(cfg, intake, fakes)
    if replayed > 0:
        _run_part(cfg, intake, fakes)


def run_intake_phase(
    cfg: config.Config,
    fakes: _Fakes,
    selected: Sequence[Mapping[str, Any]],
    timings: StageTimings,
    *,
    keep_series_decisions: bool = False,
) -> tuple[dict[str, int], dict[int, int]]:
    """Run `intake`, assert all series admitted + overrides pre-staged + chapters at junk/ready."""
    t_stage = time.monotonic()
    try:
        _run_intake_passes(cfg, fakes, selected)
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

    if keep_series_decisions:
        aligned = align_prod_rules_keys(cfg, selected, scratch_to_prod, prod_to_scratch_sid)
        seed_series_conversion(cfg, selected, prod_to_scratch_sid)
        return aligned, prod_to_scratch_sid
    return scratch_to_prod, prod_to_scratch_sid


def _rules_key_targets(
    selected: Sequence[Mapping[str, Any]],
    scratch_to_prod: Mapping[str, int],
    prod_to_scratch_sid: Mapping[int, int],
) -> list[tuple[int, int, str, str, bool]]:
    prod_to_scratch_rk = {prod_sid: rk for rk, prod_sid in scratch_to_prod.items()}
    targets: list[tuple[int, int, str, str, bool]] = []
    seen_prod_rks: dict[str, int] = {}
    for entry in selected:
        prod_sid = int(entry["prod_series_id"])
        prod_rk = str(entry["prod_rules_key"])
        if prod_rk in seen_prod_rks:
            msg = f"prod_rules_key collision between s{seen_prod_rks[prod_rk]} and s{prod_sid}: {prod_rk!r}"
            raise E2EAssertionError(msg)
        seen_prod_rks[prod_rk] = prod_sid
        targets.append(
            (
                prod_sid,
                prod_to_scratch_sid[prod_sid],
                prod_to_scratch_rk[prod_sid],
                prod_rk,
                bool(entry.get("has_override")),
            )
        )
    return targets


def _realign_override_files(
    overrides_dir: Path,
    to_change: Sequence[tuple[int, int, str, str, bool]],
) -> None:
    """Snapshot, unlink old names, and write aligned override YAMLs so swaps/chains cannot clobber each other."""
    staged: list[tuple[str, bytes]] = []
    to_unlink: list[Path] = []
    for _ps, _ss, srk, prk, has_ov in to_change:
        src_ov = overrides_dir / f"{srk}.yaml"
        if has_ov and src_ov.is_file():
            staged.append((prk, src_ov.read_bytes()))
            to_unlink.append(src_ov)
    for old_path in to_unlink:
        old_path.unlink()
    for prk, data in staged:
        (overrides_dir / f"{prk}.yaml").write_bytes(data)


def align_prod_rules_keys(
    cfg: config.Config,
    selected: Sequence[Mapping[str, Any]],
    scratch_to_prod: Mapping[str, int],
    prod_to_scratch_sid: Mapping[int, int],
) -> dict[str, int]:
    """Align admitted `series.rules_key` values to archived `prod_rules_key` so kept decisions match."""
    targets = _rules_key_targets(selected, scratch_to_prod, prod_to_scratch_sid)
    to_change = [(ps, ss, srk, prk, ov) for ps, ss, srk, prk, ov in targets if srk != prk]
    if to_change:
        all_prod_rks = [prk for _ps, _ss, _srk, prk, _ov in targets]
        selected_sids = [ss for _ps, ss, _srk, _prk, _ov in targets]
        with closing(db.connect(cfg)) as conn:
            clash = conn.execute(
                "SELECT id, rules_key FROM series WHERE rules_key = ANY(%s) AND NOT (id = ANY(%s))",
                (all_prod_rks, selected_sids),
            ).fetchall()
            if clash:
                msg = f"prod_rules_key collides with unselected series: {[dict(r) for r in clash]}"
                raise E2EAssertionError(msg)
            with db.transaction(conn):
                for _ps, ss, _srk, _prk, _ov in to_change:
                    conn.execute("UPDATE series SET rules_key = %s WHERE id = %s", (f"__e2e_align_{ss}", ss))
                for _ps, ss, _srk, prk, _ov in to_change:
                    conn.execute("UPDATE series SET rules_key = %s WHERE id = %s", (prk, ss))

        _realign_override_files(config.abs_path(cfg["paths"]["naming_overrides"]), to_change)

    removed_rks = {srk for _ps, _ss, srk, _prk, _ov in to_change}
    aligned_s2p = {rk: ps for rk, ps in scratch_to_prod.items() if rk not in removed_rks} | {
        prk: ps for ps, _ss, _srk, prk, _ov in targets
    }
    _log(f"Aligned rules_key for {len(to_change)}/{len(targets)} series to prod_rules_key")
    return aligned_s2p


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
class ProcessCtx:
    """Bundled inputs for `run_process_phase`."""

    cfg: config.Config
    cfg_path: Path
    fakes: _Fakes
    selected: Sequence[Mapping[str, Any]]
    prod_to_scratch_sid: Mapping[int, int]
    ostate: OracleState
    opts: RunOptions
    timings: StageTimings


def run_process_phase(pctx: ProcessCtx) -> tuple[int, bool]:
    """Run `process` + question resolution (oracle, `--claude`, or `--stop-for-human`).

    Returns `(rounds_run, paused)`.
    """
    t_stage = time.monotonic()
    layout_checked = False
    prev_reviewable_sig: tuple[tuple[int, int], ...] | None = None
    try:
        for round_num in range(1, pctx.opts.max_process_rounds + 1):
            r_t0 = time.monotonic()
            _run_part(pctx.cfg, process, pctx.fakes)
            with closing(db.connect(pctx.cfg)) as conn:
                if not layout_checked:
                    _verify_layouts(conn, pctx.selected, pctx.prod_to_scratch_sid)
                    layout_checked = True

                stuck = conn.execute(
                    "SELECT id, stage, status, last_error FROM chapter WHERE status = 'needs_human'"
                ).fetchall()
                open_cands = question_store.open_rows(conn)
                still_proc = conn.execute(
                    "SELECT count(*) FROM chapter WHERE stage IN ('junk', 'convert') AND status <> 'done'"
                ).fetchone()
                remaining_proc = int(still_proc[0]) if still_proc else 0
                review_limit = int(pctx.cfg["junk"]["review_limit"])
                reviewable = [q for q in open_cands if not q.unsure and q.reviews < review_limit]
                reviewable_sig = tuple((q.id, q.reviews) for q in reviewable)
                should_pause = (
                    pctx.opts.stop_for_human
                    and (open_cands or stuck)
                    and (not pctx.opts.use_claude or not reviewable or reviewable_sig == prev_reviewable_sig)
                )

                if should_pause:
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
                        f"Paused for human review after round {round_num}: "
                        f"open_questions={len(open_cands)}, needs_human={len(stuck)}"
                    )
                    return round_num, True

                if stuck and not (pctx.opts.stop_for_human and pctx.opts.use_claude and reviewable):
                    sample = [dict(r) for r in stuck[:5]]
                    msg = f"chapter(s) failed/needs_human in process round {round_num}: {sample}"
                    raise E2EAssertionError(msg)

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
                        return round_num, False
                    continue

                if pctx.opts.use_claude:
                    assert pctx.opts.claude_token is not None
                    prev_reviewable_sig = reviewable_sig
                    run_claude_review(
                        pctx.cfg,
                        pctx.cfg_path,
                        pctx.opts.claude_token,
                        allow_unsure=pctx.opts.stop_for_human,
                    )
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
        msg = f"process did not settle within {pctx.opts.max_process_rounds} rounds"
        raise E2EAssertionError(msg)
    finally:
        pctx.timings.process = time.monotonic() - t_stage
        _log(f"Stage process ended in {pctx.timings.process:.1f}s ({len(pctx.timings.process_rounds)} round(s))")


def _run_export_phase(cfg: config.Config, fakes: _Fakes, timings: StageTimings) -> None:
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


def resolve_decided_read_root(
    regression_dir: Path,
    manifest: Mapping[str, Any],
    machine_cfg: config.MachineConfig,
    opts: RunOptions,
) -> Path:
    """Resolve the `decided/` directory to read from (explicit option, archived pack, or machine config)."""
    if opts.decided_dir is not None:
        root = opts.decided_dir
    elif manifest.get("decided_archived") is True:
        root = regression_dir / "knowledge" / archiver.DECIDED_DIR
    else:
        root = config.abs_path(machine_cfg["paths"]["candidates"]) / archiver.DECIDED_DIR
    if not root.is_dir():
        msg = f"decided folder missing: {root}"
        raise FileNotFoundError(msg)
    return root


def _init_scratch_db(
    cfg: config.Config,
    knowledge_dir: Path,
    decided_read_root: Path,
    meta: _RunMeta,
) -> None:
    opts = meta.opts
    decided_dst = config.abs_path(cfg["paths"]["candidates"]) / question_store.DECIDED
    decided_dst.mkdir(parents=True, exist_ok=True)
    drop_database(cfg)
    with closing(db.connect(cfg)) as conn:
        settings.change(conn, cfg, shared_values(cfg))
        state.adopt(cfg, conn)
        with db.transaction(conn):
            fleet.store(conn, cfg)  # before any fast-convert patch so real FLEET_VERSION is stored
        strip_keys = [str(s["prod_rules_key"]) for s in meta.prep.selected]
        restored = restore_and_convert(
            conn,
            knowledge_dir,
            decided_read_root,
            strip_keys,
            keep_series_decisions=opts.keep_series_decisions,
        )
        if opts.journal_path is not None:
            jdata = junk_journal.read_journal(opts.journal_path)
            jrep = junk_journal.replay_journal(
                conn,
                jdata,
                decided_src=opts.journal_path.parent / archiver.DECIDED_DIR,
                decided_dst=decided_dst,
            )
            _log(
                f"Replayed journal {opts.journal_path}: applied={jrep.applied} updated={jrep.updated} "
                f"retired={jrep.retired} skipped={jrep.skipped} superseded={len(jrep.superseded)} "
                f"unresolved_resolves={len(jrep.unresolved_resolves)} "
                f"unmatched_imports={len(jrep.unmatched_imports)}"
            )
            for sup in jrep.superseded[:20]:
                _log(
                    f"  superseded {sup.series_key} {sup.key_kind}={sup.key_value}: {sup.old_nature}->{sup.new_nature}"
                )
            for unres in jrep.unresolved_resolves[:20]:
                _log(f"  unresolved resolves_key: {unres}")
            for imp in jrep.unmatched_imports[:20]:
                _log(f"  unmatched import: {imp}")
    _log(
        f"Seeded scratch DB in {time.monotonic() - meta.t0:.1f}s: "
        f"decisions={restored.get('decision', 0)}, "
        f"converted={restored.get('converted_decisions', 0)}, "
        f"embeddings={restored.get('embedding', 0)} "
        f"(stripped {0 if opts.keep_series_decisions else len(strip_keys)} target series)"
    )


def _save_resume_state(
    scratch_dir: Path,
    regression_dir: Path,
    prep: _PreparedRun,
    fakes: _Fakes,
    id_maps: _IdMaps,
) -> None:
    payload = {
        "regression_dir": str(regression_dir),
        "db_name": prep.eff_db_name,
        "ml_model": prep.eff_ml_model,
        "manifest_sha256": prep.manifest_sha256,
        "oracle_sha256": prep.oracle_sha256,
        "selected": prep.selected,
        "manga_to_prod": {str(k): v for k, v in fakes.manga_to_prod.items()},
        "suw_ch_to_pf": {str(k): v for k, v in fakes.suw_ch_to_pf.items()},
        "scratch_to_prod": dict(id_maps.scratch_to_prod),
        "prod_to_scratch_sid": {str(k): v for k, v in id_maps.prod_to_scratch_sid.items()},
    }
    archiver.write_json_atomic(scratch_dir / STATE_FILE, payload)


def _export_run_journal(cfg: config.Config, export_path: Path, series_keys: Sequence[str]) -> None:
    decided_src = config.abs_path(cfg["paths"]["candidates"]) / question_store.DECIDED
    with db.read_only_snapshot(cfg) as conn:
        jdata = junk_journal.export_journal(
            conn,
            junk_journal.ExportOptions(
                series_keys=list(series_keys),
                decided_src=decided_src,
                decided_dst=export_path.parent / archiver.DECIDED_DIR,
            ),
        )
    junk_journal.write_journal(export_path, jdata)
    entries = jdata["entries"]
    count = len(entries) if isinstance(entries, list) else 0
    _log(f"Exported journal ({count} entries) -> {export_path}")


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
    timings: StageTimings
    process_rounds: int
    spy: CandidateSpy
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
    if opts.keep_scratch or opts.stop_for_human or opts.resume_dir is not None:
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
    return _PreparedRun(
        manifest=manifest,
        oracle_data=oracle_data,
        selected=selected,
        eff_ml_model=eff_ml_model,
        eff_db_name=eff_db_name,
        manifest_sha256=archiver.sha256_file(manifest_path),
        oracle_sha256=archiver.sha256_file(oracle_path),
    )


def _load_resume_prep(scratch_dir: Path) -> tuple[Path, _PreparedRun, dict[str, Any]]:
    saved = _load_json(scratch_dir / STATE_FILE)
    regression_dir = Path(str(saved["regression_dir"]))
    oracle_path = regression_dir / "knowledge" / archiver.ORACLE_FILE
    live_oracle_sha = archiver.sha256_file(oracle_path)
    saved_oracle_sha = str(saved["oracle_sha256"])
    if live_oracle_sha != saved_oracle_sha:
        msg = f"oracle.json changed since --stop-for-human (saved={saved_oracle_sha}, live={live_oracle_sha})"
        raise ValueError(msg)
    oracle_data = _load_json(oracle_path)
    manifest = _load_json(regression_dir / archiver.MANIFEST_FILE)
    prep = _PreparedRun(
        manifest=manifest,
        oracle_data=oracle_data,
        selected=list(saved["selected"]),
        eff_ml_model=str(saved["ml_model"]),
        eff_db_name=str(saved["db_name"]),
        manifest_sha256=str(saved["manifest_sha256"]),
        oracle_sha256=live_oracle_sha,
    )
    return regression_dir, prep, saved


@dataclass(frozen=True)
class _RunMeta:
    started_at: str
    selection: str
    prep: _PreparedRun
    opts: RunOptions
    timings: StageTimings
    spy: CandidateSpy
    t0: float


def _make_rinputs(meta: _RunMeta, cfg: config.Config | None, clip_sha: str, process_rounds: int) -> _ReportInputs:
    ml_auto = bool(cfg["junk"]["ml_auto_junk"]) if cfg is not None else False
    return _ReportInputs(
        meta.started_at,
        meta.selection,
        meta.prep.eff_db_name,
        meta.prep.eff_ml_model,
        clip_sha,
        ml_auto,
        meta.opts,
        meta.timings,
        process_rounds,
        meta.spy,
        manifest_sha256=meta.prep.manifest_sha256,
        oracle_sha256=meta.prep.oracle_sha256,
    )


def _setup_e2e_env(
    meta: _RunMeta,
    machine_cfg: config.MachineConfig,
    scratch_dir: Path,
    regression_dir: Path,
    saved: dict[str, Any] | None,
) -> tuple[config.Config, Path, str, _Fakes, dict[str, int], dict[int, int]]:
    prep = meta.prep
    if saved is not None:
        cfg_path = scratch_dir / "config.yaml"
        machine = real_load_machine(cfg_path, env={})
        if meta.opts.use_claude:
            with closing(db.connect(machine)) as conn:
                settings.change(conn, machine, {"junk.claude_model": meta.opts.claude_model})
        cfg = settings.load(machine)
        clip_sha = verify_clip_sha(cfg, prep.manifest, prep.eff_ml_model)
        fakes = populate_fakes(cfg, prep.selected, regression_dir, stage_overrides=False)
        s2p = {str(k): int(v) for k, v in saved["scratch_to_prod"].items()}
        p2s = {int(k): int(v) for k, v in saved["prod_to_scratch_sid"].items()}
        return cfg, cfg_path, clip_sha, fakes, s2p, p2s
    decided_read_root = resolve_decided_read_root(regression_dir, prep.manifest, machine_cfg, meta.opts)
    cfg, cfg_path = e2e_scratch_config(
        machine_cfg,
        scratch_dir,
        db_name=prep.eff_db_name,
        ml_model=prep.eff_ml_model,
        ml_auto_junk=meta.opts.ml_auto_junk,
    )
    cfg["junk"]["claude_model"] = meta.opts.claude_model
    clip_sha = verify_clip_sha(cfg, prep.manifest, prep.eff_ml_model)
    _init_scratch_db(cfg, regression_dir / "knowledge", decided_read_root, meta)
    fakes = populate_fakes(cfg, prep.selected, regression_dir)
    return cfg, cfg_path, clip_sha, fakes, {}, {}


def _verify_run(
    meta: _RunMeta,
    cfg: config.Config,
    total_chapters: int,
    id_maps: _IdMaps,
    review_mode: str,
) -> _ReportData:
    t_ver = time.monotonic()
    with closing(db.connect(cfg)) as conn:
        s2p_sid = {v: k for k, v in id_maps.prod_to_scratch_sid.items()}
        per_series, published_files, chapter_outcomes = verify_published_outputs(
            cfg, conn, total_chapters, s2p_sid, id_maps.suw_ch_to_pf
        )
        _check_must_catch(conn, meta.prep.selected, id_maps.suw_ch_to_pf)
        check_semantic_only_safety(conn, meta.spy.semantic_only)
        junk_stats = _collect_junk_stats(conn, cfg, set(id_maps.scratch_to_prod), review_mode, meta.spy)
    if meta.opts.export_journal_path is not None:
        _export_run_journal(cfg, meta.opts.export_journal_path, sorted(id_maps.scratch_to_prod))
    meta.timings.verify = time.monotonic() - t_ver
    meta.timings.total = time.monotonic() - meta.t0
    return _ReportData(per_series, junk_stats, published_files, chapter_outcomes)


def _paused_report(
    rinputs: _ReportInputs,
    cfg: config.Config,
    scratch_dir: Path,
    scratch_to_prod: Mapping[str, int],
) -> dict[str, Any]:
    if rinputs.opts.export_journal_path is not None:
        _export_run_journal(cfg, rinputs.opts.export_journal_path, sorted(scratch_to_prod))
    _log(
        f"Human review scratch ready: config={scratch_dir / 'config.yaml'} db={rinputs.db_name} "
        f"(resume with --resume {scratch_dir})"
    )
    rep = _build_report(rinputs, _ReportData([], _empty_junk_stats(rinputs.spy)), passed=True)
    rep["paused"] = True
    rep["scratch_dir"] = str(scratch_dir)
    return rep


def _validate_run_opts(opts: RunOptions) -> None:
    if opts.use_claude and not opts.claude_token:
        msg = "--claude requires a Claude token (config junk.claude_token or --claude-token-env)"
        raise ValueError(msg)
    if opts.resume_dir is not None and (
        opts.journal_path is not None or opts.keep_series_decisions or opts.decided_dir is not None
    ):
        msg = "--resume cannot be combined with --journal, --keep-series-decisions, or --decided-dir"
        raise ValueError(msg)


def run_e2e(
    regression_dir: Path,
    machine_cfg: config.MachineConfig,
    opts: RunOptions | None = None,
) -> dict[str, Any]:
    """Run the full isolated E2E pipeline (or `--resume` a paused scratch dir); return structured report."""
    opts = opts or RunOptions()
    _validate_run_opts(opts)
    t0 = time.monotonic()
    started_at = datetime.now(UTC).isoformat(timespec="seconds")
    selection = _selection_label(opts)
    saved: dict[str, Any] | None = None
    if opts.resume_dir is not None:
        scratch_dir = opts.resume_dir
        regression_dir, prep, saved = _load_resume_prep(scratch_dir)
    else:
        prep = _prepare_run(regression_dir, opts)
        scratch_dir = Path(tempfile.mkdtemp(prefix="mp-e2e-"))

    total_chapters = sum(len(s["chapters"]) for s in prep.selected)
    review_mode = "claude" if opts.use_claude else "oracle"
    _log(
        f"Starting E2E ({'resume' if saved is not None else 'fresh'}): {len(prep.selected)} series, "
        f"{total_chapters} chapters, db={prep.eff_db_name}, ml_model={prep.eff_ml_model or 'off'}, "
        f"convert={'fast-fake' if opts.fast_convert else 'real'}, mode={review_mode}"
    )

    cfg: config.Config | None = None
    timings, spy = StageTimings(), CandidateSpy()
    meta = _RunMeta(started_at, selection, prep, opts, timings, spy, t0)
    id_maps = _IdMaps({}, {}, {})
    process_rounds, clip_sha = 0, ""
    try:
        cfg, cfg_path, clip_sha, fakes, s2p, p2s = _setup_e2e_env(meta, machine_cfg, scratch_dir, regression_dir, saved)
        id_maps = _IdMaps(s2p, p2s, fakes.suw_ch_to_pf)
        timings.seed = time.monotonic() - t0
        net_ctx = _network_guard() if opts.enforce_network_guard else nullcontext()
        conv_ctx = _fast_convert_patch() if opts.fast_convert else nullcontext()
        with net_ctx, conv_ctx, spy_candidates(spy), _workflow_progress_logging():
            if saved is None:
                s2p, p2s = run_intake_phase(
                    cfg, fakes, prep.selected, timings, keep_series_decisions=opts.keep_series_decisions
                )
                id_maps = _IdMaps(s2p, p2s, fakes.suw_ch_to_pf)
                _save_resume_state(scratch_dir, regression_dir, prep, fakes, id_maps)
            ostate = OracleState(prep.oracle_data, id_maps.scratch_to_prod, set(), opts.record_oracle_path)
            process_rounds, paused = run_process_phase(
                ProcessCtx(cfg, cfg_path, fakes, prep.selected, id_maps.prod_to_scratch_sid, ostate, opts, timings)
            )
            if paused:
                timings.total = time.monotonic() - t0
                rinputs = _make_rinputs(meta, cfg, clip_sha, process_rounds)
                return _paused_report(rinputs, cfg, scratch_dir, id_maps.scratch_to_prod)
            _run_export_phase(cfg, fakes, timings)
        data = _verify_run(meta, cfg, total_chapters, id_maps, review_mode)
    except E2EAssertionError as exc:
        timings.total = time.monotonic() - t0
        _attach_failure_report(exc, cfg, _make_rinputs(meta, cfg, clip_sha, process_rounds), id_maps)
        raise
    else:
        rinputs = _make_rinputs(meta, cfg, clip_sha, process_rounds)
        _log(
            f"PASSED in {timings.total:.1f}s: {len(data.series)} series, "
            f"{sum(s['chapters'] for s in data.series)} confirmed chapters, "
            f"ml_model={prep.eff_ml_model or 'off'}, semantic_only_captured={len(spy.semantic_only)}"
        )
        return _build_report(rinputs, data, passed=True)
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
    parser.add_argument(
        "--no-ml-auto-junk",
        dest="ml_auto_junk",
        action="store_false",
        default=True,
        help="run ML Auto-JUNK in shadow mode (junk.ml_auto_junk=false)",
    )
    parser.add_argument("--fast-convert", action="store_true", help="use fake image tools instead of real binaries")
    parser.add_argument("--claude", action="store_true", help="run real `junk review` instead of oracle.json")
    parser.add_argument("--model", default="", help="the Claude model reviewing (required with --claude)")
    parser.add_argument(
        "--claude-token-env",
        default="CLAUDE_REVIEW_OAUTH_TOKEN",
        help="env var fallback for Claude token when --claude is set",
    )
    parser.add_argument("--record-oracle", type=Path, default=None, help="write unmatched questions JSON on failure")
    parser.add_argument("--keep-scratch", action="store_true", help="keep scratch folder and PostgreSQL DB after run")
    parser.add_argument(
        "--keep-series-decisions",
        action="store_true",
        help="do not strip target series' converted decisions after restore_and_convert",
    )
    parser.add_argument(
        "--stop-for-human",
        action="store_true",
        help="pause with scratch DB preserved when open questions or needs_human chapters appear",
    )
    parser.add_argument("--resume", type=Path, default=None, help="resume a paused scratch directory")
    parser.add_argument("--journal", type=Path, default=None, help="replay a junk_journal JSON after restore")
    parser.add_argument("--export-journal", type=Path, default=None, help="export target-series decisions journal")
    parser.add_argument(
        "--decided-dir",
        type=Path,
        default=None,
        help="read-only decided/ folder for legacy conversion (overrides manifest/config)",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="write Markdown + JSON report to PATH (default: state/e2e-reports/e2e-<timestamp>-<label>.md/.json)",
    )
    parser.add_argument(
        "--max-process-rounds",
        type=int,
        default=MAX_PROCESS_ROUNDS,
        help=f"maximum process rounds before failing (default: {MAX_PROCESS_ROUNDS})",
    )
    parser.add_argument("--no-report", action="store_true", help="do not write Markdown/JSON report files")
    args = parser.parse_args(argv)
    if args.max_process_rounds < 1:
        parser.error("--max-process-rounds must be >= 1")
    if args.claude != bool(args.model):
        parser.error("--claude and --model MODEL go together")

    machine_cfg = real_load_machine(args.config, env={})
    token = machine_cfg["junk"]["claude_token"] or os.environ.get(args.claude_token_env)
    opts = RunOptions(
        pack=None if args.series else args.pack,
        series_tokens=tuple(args.series),
        ml_model=args.ml_model,
        ml_auto_junk=args.ml_auto_junk,
        fast_convert=args.fast_convert,
        use_claude=args.claude,
        claude_model=args.model,
        claude_token=token,
        record_oracle_path=args.record_oracle,
        keep_scratch=args.keep_scratch or args.stop_for_human,
        keep_series_decisions=args.keep_series_decisions,
        stop_for_human=args.stop_for_human,
        resume_dir=args.resume,
        journal_path=args.journal,
        export_journal_path=args.export_journal,
        decided_dir=args.decided_dir,
        max_process_rounds=args.max_process_rounds,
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
                    timings=StageTimings(),
                    process_rounds=0,
                    spy=CandidateSpy(),
                ),
                _ReportData([], _empty_junk_stats(CandidateSpy())),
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
