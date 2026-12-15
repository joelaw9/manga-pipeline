"""Backfill `decided/*/info.json` OCR text with current `ocr.texts` for 1:1 train/serve parity (SPEC "Junk decisions").

Re-OCRs every active non-ML scored `decided/` folder (`ml_features.KINDS`, `verdict IN ('junk', 'keep')`) using the
exact same `ocr.texts` function live `process` calls, updating `info.json["text"]` atomically via `info.json.part`.
Supports `--dry-run`, `--limit`, write-ahead JSONL `--checkpoint` for resume, and standalone `--rollback`.
"""

import argparse
import json
import logging
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import IO, NamedTuple, TypeIs

from PIL import Image

from manga_pipeline import config, db, errors, preflight, workflow
from manga_pipeline.junk import candidates, ml_features, ocr

log = logging.getLogger(__name__)

DEFAULT_BATCH_SIZE = 64
ACTIVE_FOLDERS = """
SELECT DISTINCT images
FROM junk_decision
WHERE superseded_by IS NULL AND retired_by IS NULL
  AND decider <> 'ml'
  AND kind = ANY(%s)
  AND verdict IN ('junk', 'keep')
  AND images IS NOT NULL
ORDER BY images
"""


class LoadedFolder(NamedTuple):
    """One readable `decided/` folder ready for batched OCR."""

    folder: str
    img_dir: Path
    info: candidates.CandidateInfo
    old_text: str
    image: Image.Image


class JournalEntry(NamedTuple):
    """One write-ahead journal entry recording pre- and post-backfill OCR text and commit state."""

    folder: str
    old: str
    new: str
    done: bool


class BackfillOptions(NamedTuple):
    """Execution options for `run_backfill`: OCR device/workers, batch size, and optional write-ahead checkpoint."""

    device: str
    workers: int
    batch_size: int = DEFAULT_BATCH_SIZE
    checkpoint: Path | None = None


class BackfillStats(NamedTuple):
    """Counts produced by one backfill run."""

    processed: int
    changed: int
    gained_hangul: int
    skipped: int


def _out(line: str) -> None:
    sys.stdout.write(f"{line}\n")
    sys.stdout.flush()


def _is_obj_dict(val: object) -> TypeIs[dict[object, object]]:
    return isinstance(val, dict)


def _is_candidate_info(val: object) -> TypeIs[candidates.CandidateInfo]:
    return isinstance(val, dict)


def _write_info_atomic(img_dir: Path, info: candidates.CandidateInfo) -> None:
    """Atomically replace `img_dir / 'info.json'` via `info.json.part`."""
    target = img_dir / "info.json"
    part = img_dir / "info.json.part"
    part.write_bytes(json.dumps(info, ensure_ascii=False, indent=1).encode("utf-8"))
    part.replace(target)


def read_journal(path: Path) -> list[JournalEntry]:
    """Read a JSONL checkpoint/journal file; ValueError on malformed lines."""
    if not path.exists():
        return []
    entries: list[JournalEntry] = []
    for lineno, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw_line.strip()
        if not line:
            continue
        parsed: object = json.loads(line)
        if not _is_obj_dict(parsed):
            msg = f"{path}:{lineno}: expected JSON object"
            raise ValueError(msg)
        folder, old, new, done = parsed.get("folder"), parsed.get("old"), parsed.get("new"), parsed.get("done")
        if (
            not isinstance(folder, str)
            or not isinstance(old, str)
            or not isinstance(new, str)
            or not isinstance(done, bool)
        ):
            msg = f"{path}:{lineno}: entry must hold string fields folder, old, new and bool done"
            raise ValueError(msg)
        entries.append(JournalEntry(folder, old, new, done))
    return entries


def _append_journal(fh: IO[str] | None, entry: JournalEntry) -> None:
    if fh is None:
        return
    payload = {"folder": entry.folder, "old": entry.old, "new": entry.new, "done": entry.done}
    fh.write(json.dumps(payload, ensure_ascii=False) + "\n")
    fh.flush()


def _read_info_safe(img_dir: Path, folder: str) -> candidates.CandidateInfo | None:
    """Read and type-check `info.json`; None on missing/corrupt local file, re-raising share errors."""
    if not errors.exists(img_dir / "info.json"):
        log.warning("backfill skip %s: missing info.json", folder)
        return None
    try:
        raw_info: object = candidates.read_info(img_dir)
    except OSError as e:
        if errors.is_share_error(e):
            raise
        log.warning("backfill skip %s: unreadable info.json: %s", folder, e)
        return None
    except ValueError as e:
        log.warning("backfill skip %s: malformed info.json: %s", folder, e)
        return None
    if not _is_candidate_info(raw_info):
        log.warning("backfill skip %s: info.json is not a JSON object", folder)
        return None
    return raw_info


def _load_one(decided_root: Path, folder: str) -> LoadedFolder | None:
    """Read `info.json` and eagerly decode `unit.png` as RGB; None on missing/corrupt local files."""
    img_dir = decided_root / folder
    info = _read_info_safe(img_dir, folder)
    if info is None:
        return None
    png_path = img_dir / "unit.png"
    if not errors.exists(png_path):
        log.warning("backfill skip %s: missing unit.png", folder)
        return None
    old_text = str(info.get("text") or "")
    try:
        with Image.open(png_path) as raw_im:
            rgb_im = raw_im.convert("RGB")
    except OSError as e:
        if errors.is_share_error(e):
            raise
        log.warning("backfill skip %s: unreadable unit.png: %s", folder, e)
        return None
    except ValueError as e:
        log.warning("backfill skip %s: invalid unit.png: %s", folder, e)
        return None
    return LoadedFolder(folder, img_dir, info, old_text, rgb_im)


def active_folders(cfg: config.Config) -> list[str]:
    """Return distinct `images` folders of active non-ML scored decisions in 1 read-only snapshot."""
    with db.read_only_snapshot(cfg) as conn:
        rows = conn.execute(ACTIVE_FOLDERS, (list(ml_features.KINDS),)).fetchall()
    return [str(r[0]) for r in rows]


def _run_batch(
    items: Sequence[LoadedFolder],
    device: str,
    workers: int,
    journal_fh: IO[str] | None,
) -> tuple[int, int]:
    """OCR one batch, write-ahead journal before replace + commit after, and return `(changed, gained_hangul)`."""
    if not items:
        return 0, 0
    try:
        new_texts = ocr.texts([item.image for item in items], device, workers)
    except ocr.OcrError as e:
        folder = items[e.index].folder
        msg = f"OCR of {folder} failed: {type(e.cause).__name__}: {e.cause}"
        raise RuntimeError(msg) from e
    changed = 0
    gained_hangul = 0
    for item, new_text in zip(items, new_texts, strict=True):
        if new_text != item.old_text:
            _append_journal(journal_fh, JournalEntry(item.folder, item.old_text, new_text, done=False))
            item.info["text"] = new_text
            _write_info_atomic(item.img_dir, item.info)
            _append_journal(journal_fh, JournalEntry(item.folder, item.old_text, new_text, done=True))
            changed += 1
            if ocr.HANGUL_RE.search(new_text) and not ocr.HANGUL_RE.search(item.old_text):
                gained_hangul += 1
        else:
            _append_journal(journal_fh, JournalEntry(item.folder, item.old_text, new_text, done=True))
    return changed, gained_hangul


def run_backfill(decided_root: Path, folders: Sequence[str], opts: BackfillOptions) -> BackfillStats:
    """Backfill `folders` in batches using `ocr.texts`, writing ahead to `opts.checkpoint` when set."""
    if opts.checkpoint is not None:
        opts.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    processed = changed = gained_hangul = skipped = 0
    total = len(folders)
    t0 = time.perf_counter()
    fh: IO[str] | None = opts.checkpoint.open("a", encoding="utf-8") if opts.checkpoint is not None else None
    try:
        for start in range(0, total, opts.batch_size):
            chunk = folders[start : start + opts.batch_size]
            loaded: list[LoadedFolder] = []
            for folder in chunk:
                item = _load_one(decided_root, folder)
                if item is None:
                    skipped += 1
                else:
                    loaded.append(item)
            b_changed, b_hangul = _run_batch(loaded, opts.device, opts.workers, fh)
            processed += len(loaded)
            changed += b_changed
            gained_hangul += b_hangul
            done = min(start + opts.batch_size, total)
            dt = time.perf_counter() - t0
            ms = dt / max(done, 1) * 1000.0
            eta_min = (total - done) * ms / 1000.0 / 60.0
            _out(
                f"  {done}/{total} (changed={changed}, +hangul={gained_hangul}, "
                f"skipped={skipped}, {ms:.1f} ms/img, ETA {eta_min:.1f}m)"
            )
    finally:
        if fh is not None:
            fh.close()
    return BackfillStats(processed, changed, gained_hangul, skipped)


def run_rollback(decided_root: Path, journal_path: Path) -> tuple[int, int]:
    """Restore each modified folder's `info.json['text']` to its first recorded `old` value."""
    entries = read_journal(journal_path)
    first_by_folder: dict[str, JournalEntry] = {}
    for entry in entries:
        if entry.folder not in first_by_folder:
            first_by_folder[entry.folder] = entry
    restored = skipped = 0
    for entry in first_by_folder.values():
        if entry.old == entry.new:
            continue
        img_dir = decided_root / entry.folder
        info = _read_info_safe(img_dir, entry.folder)
        if info is None:
            skipped += 1
            continue
        info["text"] = entry.old
        _write_info_atomic(img_dir, info)
        restored += 1
    return restored, skipped


def _validate_args(args: argparse.Namespace) -> str | None:
    if args.batch_size <= 0:
        return f"--batch-size must be positive, got {args.batch_size}"
    if args.limit < 0:
        return f"--limit must be >= 0, got {args.limit}"
    if args.rollback is not None and (args.dry_run or args.checkpoint is not None or args.limit > 0):
        return "--rollback cannot be combined with --dry-run, --checkpoint, or --limit"
    return None


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None, help="Path to config.yaml")
    parser.add_argument("--set", dest="sets", action="append", default=[], help="Config override KEY=VALUE")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="Folders per OCR batch")
    parser.add_argument("--limit", type=int, default=0, help="Max remaining un-checkpointed folders (0 = all)")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Write-ahead JSONL checkpoint/journal file")
    parser.add_argument("--rollback", type=Path, default=None, help="Restore info.json texts from a journal JSONL")
    parser.add_argument("--dry-run", action="store_true", help="Report target counts without running OCR or writing")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Backfill active `decided/` OCR text, or roll back from a journal.

    Exit 0: done; 1: runtime/share/DB/OCR error; 2: bad CLI arguments or config; 4: preflight failed.
    """
    args = _build_parser().parse_args(argv)
    if bad := _validate_args(args):
        sys.stderr.write(f"{bad}\n")
        return 2
    try:
        cfg = config.load(args.config, sets=args.sets)
    except config.ConfigError as e:
        sys.stderr.write(f"{e}\n")
        return 2
    decided_root = config.abs_path(cfg["paths"]["candidates"]) / candidates.DECIDED
    if args.rollback is not None:
        return _main_rollback(cfg, decided_root, args.rollback)
    return _main_backfill(cfg, decided_root, args)


def _main_rollback(cfg: config.Config, decided_root: Path, journal_path: Path) -> int:
    try:
        preflight.run(cfg, (preflight.SHARE_FOLDERS_PRESENT,))
    except preflight.PreflightError as e:
        sys.stderr.write(f"{e}\n")
        return 4
    if not journal_path.is_file():
        sys.stderr.write(f"rollback journal not found: {journal_path}\n")
        return 2
    try:
        with workflow.share_errors():
            restored, skipped = run_rollback(decided_root, journal_path)
    except (workflow.Unreachable, OSError, ValueError) as e:
        sys.stderr.write(f"{e}\n")
        return 1
    _out(f"rollback complete: restored={restored}, skipped={skipped}")
    return 0


def _main_backfill(cfg: config.Config, decided_root: Path, args: argparse.Namespace) -> int:
    try:
        preflight.run(cfg, (preflight.SHARE_FOLDERS_PRESENT, preflight.OCR_DEVICE))
    except preflight.PreflightError as e:
        sys.stderr.write(f"{e}\n")
        return 4
    try:
        seen: set[str] = (
            {e.folder for e in read_journal(args.checkpoint) if e.done} if args.checkpoint is not None else set()
        )
        all_folders = active_folders(cfg)
    except (db.NoDatabaseError, db.CannotConnectError, db.SchemaError, OSError, ValueError) as e:
        sys.stderr.write(f"{e}\n")
        return 1
    remaining = [f for f in all_folders if f not in seen]
    already = len(all_folders) - len(remaining)
    target = remaining[: args.limit] if args.limit > 0 else remaining
    _out(f"total_db={len(all_folders)}, already_checkpointed={already}, remaining={len(remaining)}, run={len(target)}")
    if args.dry_run:
        return 0
    t0 = time.perf_counter()
    opts = BackfillOptions(
        device=cfg["junk"]["ocr_device"],
        workers=cfg["junk"]["ocr_workers"],
        batch_size=args.batch_size,
        checkpoint=args.checkpoint,
    )
    try:
        with workflow.share_errors():
            stats = run_backfill(decided_root, target, opts)
    except (workflow.Unreachable, ocr.OcrError, RuntimeError, OSError, ValueError) as e:
        sys.stderr.write(f"{e}\n")
        return 1
    _out(
        f"backfill complete in {time.perf_counter() - t0:.1f}s: "
        f"processed={stats.processed}, changed={stats.changed}, "
        f"+hangul={stats.gained_hangul}, skipped={stats.skipped}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
