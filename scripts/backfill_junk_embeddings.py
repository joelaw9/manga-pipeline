"""Backfill `embedding` for all active non-ML `decided/` unit images (SPEC "Junk decisions").

Fill-only and idempotent (`ON CONFLICT DO NOTHING`): safe to run alongside workers or resume after interruption.
"""

import argparse
import sys
import time
from contextlib import closing

from manga_pipeline import config, db, preflight, settings, workflow
from manga_pipeline.junk import ml_embeddings, ml_scorer

PROGRESS_EVERY = 1024
BACKFILL_IO_WORKERS = 12


def _validate_args(args: argparse.Namespace) -> str | None:
    if args.batch_size <= 0:
        return f"--batch-size must be positive, got {args.batch_size}"
    if args.threads < 0:
        return f"--threads must be >= 0, got {args.threads}"
    if args.workers <= 0:
        return f"--workers must be positive, got {args.workers}"
    return None


def main(argv: list[str] | None = None) -> int:
    """Embed and store all missing active non-ML decision images for `junk.ml_model`."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None, help="Path to config.yaml")
    parser.add_argument("--set", dest="sets", action="append", default=[], help="Config override KEY=VALUE")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=ml_embeddings.BATCH_SIZE,
        help="Images per read and commit (each embedded alone)",
    )
    parser.add_argument("--threads", type=int, default=0, help="ONNX CPU threads (0 = all cores)")
    parser.add_argument("--workers", type=int, default=BACKFILL_IO_WORKERS, help="Parallel image loader threads")
    args = parser.parse_args(argv)
    if bad := _validate_args(args):
        sys.stderr.write(f"{bad}\n")
        return 2
    try:
        return _backfill(args)
    except config.ConfigError as e:
        sys.stderr.write(f"{e}\n")
        return 2
    except preflight.PreflightError as e:
        sys.stderr.write(f"{e}\n")
        return 4
    except (db.SchemaError, db.NoDatabaseError, db.CannotConnectError, workflow.Unreachable, ValueError) as e:
        sys.stderr.write(f"{e}\n")
        return 1


def _backfill(args: argparse.Namespace) -> int:
    cfg = settings.load(config.load_machine(args.config, sets=args.sets), args.sets)
    model_id = cfg["junk"]["ml_model"].strip()
    if not model_id:
        sys.stderr.write("junk.ml_model is empty: set it to the target model_id (or pass --set junk.ml_model=ID)\n")
        return 2
    preflight.run(cfg, (preflight.SHARE_FOLDERS_PRESENT, preflight.ML_MODEL))
    t0 = time.perf_counter()
    last_printed = 0

    def _progress(done: int, total: int, inserted_so_far: int) -> None:
        nonlocal last_printed
        if done < total and done - last_printed < PROGRESS_EVERY:
            return
        last_printed = done
        dt = time.perf_counter() - t0
        ms = dt / max(done, 1) * 1000.0
        eta_min = (total - done) * ms / 1000.0 / 60.0
        sys.stdout.write(f"  {done}/{total} ({inserted_so_far} inserted, {ms:.1f} ms/img, ETA {eta_min:.1f}m)\n")
        sys.stdout.flush()

    opts = ml_embeddings.SyncOptions(
        batch_size=args.batch_size,
        threads=args.threads,
        io_workers=args.workers,
        on_progress=_progress,
    )
    with closing(db.open_database(cfg, builds=False)) as conn:
        todo = len(ml_embeddings.missing_images(conn, ml_scorer.clip_sha256(cfg)))
        sys.stdout.write(f"missing embeddings for {model_id}: {todo}\n")
        sys.stdout.flush()
        with workflow.share_errors():
            inserted = ml_embeddings.sync_missing(cfg, conn, opts)
    sys.stdout.write(f"inserted {inserted} embedding(s) in {time.perf_counter() - t0:.1f}s\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
