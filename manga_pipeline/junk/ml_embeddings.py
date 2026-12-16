"""Incremental CLIP embedding sync for `junk_decision_embedding` (SPEC "Junk decisions").

Called from `review_run.py` after `candidates.cleanup` (never inside `candidates.keep_decided`, so `state reset`
never triggers ONNX inference) and from `scripts/backfill_junk_embeddings.py`.
"""

import logging
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from manga_pipeline import config, db, errors
from manga_pipeline.db import sql
from manga_pipeline.junk import candidates, ml_scorer, store

log = logging.getLogger(__name__)

BATCH_SIZE = 64
DEFAULT_IO_WORKERS = 1


_MISSING_SQL = sql.SQL("""FROM junk_decision d
LEFT JOIN junk_decision_embedding e ON e.images = d.images AND e.clip_sha256 = %s
WHERE d.superseded_by IS NULL AND d.retired_by IS NULL AND d.decider <> %s
  AND d.kind = ANY(%s) AND d.images IS NOT NULL AND e.images IS NULL AND {}""").format(store.trains("d"))


def missing_images(conn: db.Connection, clip_sha256: str) -> list[str]:
    """Return distinct `decided/` image folder names of active non-ML signature decisions lacking an embedding."""
    rows = conn.execute(
        sql.SQL("SELECT DISTINCT d.images {} ORDER BY d.images").format(_MISSING_SQL),
        (clip_sha256, store.ML, list(store.SIGNATURE_KINDS)),
    ).fetchall()
    return [str(r[0]) for r in rows]


def count_missing(conn: db.Connection, clip_sha256: str) -> int:
    """Return count of distinct active non-ML signature `decided/` images lacking an embedding of a CLIP model."""
    return int(
        db.one_row(
            conn,
            sql.SQL("SELECT count(DISTINCT d.images) {}").format(_MISSING_SQL),
            (clip_sha256, store.ML, list(store.SIGNATURE_KINDS)),
        )[0]
    )


def decisions_since(conn: db.Connection, trained_at: str) -> int:
    """Return count of active non-ML signature image decisions recorded strictly after UTC ISO `trained_at`."""
    return int(
        db.one_row(
            conn,
            sql.SQL("""SELECT count(*) FROM junk_decision d
            WHERE d.superseded_by IS NULL AND d.retired_by IS NULL
              AND d.decider <> %s AND d.kind = ANY(%s) AND d.images IS NOT NULL
              AND d.decided_at > %s AND {}""").format(store.trains("d")),
            (store.ML, list(store.SIGNATURE_KINDS), trained_at),
        )[0]
    )


def _load_one(decided_root: Path, folder: str) -> tuple[str, NDArray[np.uint8]] | None:
    unit_path = decided_root / folder / "unit.png"
    if not errors.exists(unit_path):
        return None
    try:
        with Image.open(unit_path) as im:
            return folder, np.asarray(im.convert("RGB"), dtype=np.uint8)
    except OSError as e:
        if errors.is_share_error(e):
            raise
        log.warning("ML embed skip %s: %s", unit_path, e)
        return None


def _load_chunk(
    decided_root: Path, chunk: Sequence[str], pool: ThreadPoolExecutor | None
) -> list[tuple[str, NDArray[np.uint8]]]:
    if pool is None or len(chunk) <= 1:
        items = (_load_one(decided_root, folder) for folder in chunk)
        return [item for item in items if item is not None]

    def _load(folder: str) -> tuple[str, NDArray[np.uint8]] | None:
        return _load_one(decided_root, folder)

    return [item for item in pool.map(_load, chunk) if item is not None]


class SyncOptions(NamedTuple):
    """Execution options for `sync_missing`: ONNX batch size, CPU threads, loader threads, progress callback."""

    batch_size: int = BATCH_SIZE
    threads: int = 1
    io_workers: int = DEFAULT_IO_WORKERS
    on_progress: Callable[[int, int, int], None] | None = None


DEFAULT_OPTIONS = SyncOptions()


def _check_options(options: SyncOptions) -> None:
    if options.batch_size <= 0:
        msg = f"batch_size must be positive, got {options.batch_size}"
        raise ValueError(msg)
    if options.threads < 0:
        msg = f"threads must be >= 0, got {options.threads}"
        raise ValueError(msg)
    if options.io_workers <= 0:
        msg = f"io_workers must be positive, got {options.io_workers}"
        raise ValueError(msg)


def sync_missing(cfg: config.Config, conn: db.Connection, options: SyncOptions = DEFAULT_OPTIONS) -> int:
    """Embed and store the active non-ML `decided/` unit images missing for the model's CLIP; return how many."""
    _check_options(options)
    if not cfg["junk"]["ml_model"].strip():
        return 0
    meta = ml_scorer.read_meta(cfg)  # the manifest alone: the bundle loads (and checks its hashes) only to embed
    if meta.error is not None or meta.clip_sha256 is None:
        raise errors.Unreachable(ml_scorer.SERVICE, meta.error or "no CLIP sha256")
    clip_sha256 = meta.clip_sha256
    todo = missing_images(conn, clip_sha256)
    total = len(todo)
    if not total:
        return 0
    decided_root = config.abs_path(cfg["paths"]["candidates"]) / candidates.DECIDED
    inserted = 0
    done = 0
    with ExitStack() as stack:
        pool = (
            stack.enter_context(ThreadPoolExecutor(max_workers=options.io_workers))
            if options.io_workers > 1 and total > 1
            else None
        )
        for start in range(0, total, options.batch_size):
            chunk = todo[start : start + options.batch_size]
            loaded = _load_chunk(decided_root, chunk, pool)
            if loaded:
                embs = ml_scorer.embed_rgb_batch(cfg, [rgb for _, rgb in loaded], threads=options.threads)
                rows = [(folder, clip_sha256, emb) for (folder, _), emb in zip(loaded, embs, strict=True)]
                inserted += _flush(conn, rows)
            done += len(chunk)
            if options.on_progress is not None:
                options.on_progress(done, total, inserted)
    return inserted


def _flush(conn: db.Connection, rows: list[tuple[str, str, bytes]]) -> int:
    inserted = 0
    with db.transaction(conn):
        for row in rows:
            cur = conn.execute(
                "INSERT INTO junk_decision_embedding (images, clip_sha256, embedding) VALUES (%s, %s, %s) "
                "ON CONFLICT (images, clip_sha256) DO NOTHING",
                row,
            )
            inserted += cur.rowcount
    return inserted
