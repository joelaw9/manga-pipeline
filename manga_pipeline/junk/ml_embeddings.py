"""Incremental CLIP embedding sync for `junk_decision_embedding` (SPEC "Junk decisions").

Called from `review_run.py` after `candidates.cleanup` (never inside `candidates.keep_decided`, so `state reset`
never triggers ONNX inference) and from `scripts/backfill_junk_embeddings.py`.
"""

import logging

import numpy as np
from PIL import Image

from manga_pipeline import config, db
from manga_pipeline.db import sql
from manga_pipeline.junk import candidates, ml_scorer, store

log = logging.getLogger(__name__)

BATCH_SIZE = 64


_MISSING_SQL = sql.SQL("""FROM junk_decision d
LEFT JOIN junk_decision_embedding e ON e.images = d.images AND e.model_id = %s
WHERE d.superseded_by IS NULL AND d.retired_by IS NULL AND d.decider <> %s
  AND d.kind = ANY(%s) AND d.images IS NOT NULL AND e.images IS NULL""")


def missing_images(conn: db.Connection, model_id: str) -> list[str]:
    """Return distinct `decided/` image folder names of active non-ML signature decisions lacking an embedding."""
    rows = conn.execute(
        sql.SQL("SELECT DISTINCT d.images {} ORDER BY d.images").format(_MISSING_SQL),
        (model_id, store.ML, list(store.SIGNATURE_KINDS)),
    ).fetchall()
    return [str(r[0]) for r in rows]


def count_missing(conn: db.Connection, model_id: str) -> int:
    """Return count of distinct active non-ML signature `decided/` images lacking an embedding for `model_id`."""
    return int(
        db.one_row(
            conn,
            sql.SQL("SELECT count(DISTINCT d.images) {}").format(_MISSING_SQL),
            (model_id, store.ML, list(store.SIGNATURE_KINDS)),
        )[0]
    )


def decisions_since(conn: db.Connection, trained_at: str) -> int:
    """Return count of active non-ML signature image decisions recorded strictly after UTC ISO `trained_at`."""
    return int(
        db.one_row(
            conn,
            """SELECT count(*) FROM junk_decision
            WHERE superseded_by IS NULL AND retired_by IS NULL
              AND decider <> %s AND kind = ANY(%s) AND images IS NOT NULL
              AND decided_at > %s""",
            (store.ML, list(store.SIGNATURE_KINDS), trained_at),
        )[0]
    )


def sync_missing(cfg: config.Config, conn: db.Connection, batch_size: int = BATCH_SIZE) -> int:
    """Embed and store all active non-ML `decided/` unit images missing for `junk.ml_model`; return count inserted."""
    model_id = cfg["junk"]["ml_model"].strip()
    if not model_id:
        return 0
    todo = missing_images(conn, model_id)
    if not todo:
        return 0
    decided_root = config.abs_path(cfg["paths"]["candidates"]) / candidates.DECIDED
    inserted = 0
    batch: list[tuple[str, str, bytes]] = []
    for folder in todo:
        unit_path = decided_root / folder / "unit.png"
        if not unit_path.is_file():
            continue
        try:
            with Image.open(unit_path) as im:
                rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        except OSError as e:
            log.warning("ML embed skip %s: %s", unit_path, e)
            continue
        batch.append((folder, model_id, ml_scorer.embed_rgb(cfg, rgb)))
        if len(batch) >= batch_size:
            inserted += _flush(conn, batch)
            batch.clear()
    if batch:
        inserted += _flush(conn, batch)
    return inserted


def _flush(conn: db.Connection, rows: list[tuple[str, str, bytes]]) -> int:
    inserted = 0
    with db.transaction(conn):
        for row in rows:
            cur = conn.execute(
                "INSERT INTO junk_decision_embedding (images, model_id, embedding) VALUES (%s, %s, %s) "
                "ON CONFLICT (images, model_id) DO NOTHING",
                row,
            )
            inserted += cur.rowcount
    return inserted
