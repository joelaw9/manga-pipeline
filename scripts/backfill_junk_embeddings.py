"""Backfill `junk_decision_embedding` for all active non-ML `decided/` unit images (SPEC "Junk decisions").

Fill-only and idempotent (`ON CONFLICT DO NOTHING`): safe to run alongside workers or resume after interruption.
"""

import argparse
import sys
from contextlib import closing

from manga_pipeline import config, db, preflight, workflow
from manga_pipeline.junk import ml_embeddings


def main(argv: list[str] | None = None) -> int:
    """Embed and store all missing active non-ML decision images for `junk.ml_model`."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None, help="Path to config.yaml")
    parser.add_argument("--set", dest="sets", action="append", default=[], help="Config override KEY=VALUE")
    parser.add_argument("--batch-size", type=int, default=ml_embeddings.BATCH_SIZE, help="Rows per DB commit")
    args = parser.parse_args(argv)
    if args.batch_size <= 0:
        sys.stderr.write(f"--batch-size must be positive, got {args.batch_size}\n")
        return 2
    try:
        cfg = config.init(args.config, sets=args.sets)
    except config.ConfigError as e:
        sys.stderr.write(f"{e}\n")
        return 2
    model_id = cfg["junk"]["ml_model"].strip()
    if not model_id:
        sys.stderr.write("junk.ml_model is empty: set it to the target model_id (or pass --set junk.ml_model=ID)\n")
        return 2
    try:
        preflight.run(cfg, (preflight.SHARE_FOLDERS_PRESENT, preflight.ML_MODEL))
    except preflight.PreflightError as e:
        sys.stderr.write(f"{e}\n")
        return 4
    try:
        with closing(db.open_database(cfg, builds=False)) as conn:
            todo = len(ml_embeddings.missing_images(conn, model_id))
            sys.stdout.write(f"missing embeddings for {model_id}: {todo}\n")
            with workflow.share_errors():
                inserted = ml_embeddings.sync_missing(cfg, conn, batch_size=args.batch_size)
    except (db.NoDatabaseError, db.CannotConnectError, workflow.Unreachable, ValueError) as e:
        sys.stderr.write(f"{e}\n")
        return 1
    sys.stdout.write(f"inserted {inserted} embedding(s)\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
