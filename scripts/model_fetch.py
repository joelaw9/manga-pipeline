"""Shared SHA256 check, offline copy, HTTP download, and CLI plumbing for model fetcher scripts.

Callers (`scripts/fetch_ocr_models.py`, `scripts/fetch_inpaint_model.py`) own their pinned `ModelSpec` constants and
target-directory resolution; this module runs the mechanics with no network fallback on `--from`.
"""

import argparse
import hashlib
import os
import shutil
import sys
from collections.abc import Callable, Sequence
from http import HTTPStatus
from pathlib import Path
from typing import NamedTuple

import urllib3

CHUNK_BYTES = 1024 * 1024
CONNECT_TIMEOUT_S = 15.0
READ_TIMEOUT_S = 60.0
RETRY_TOTAL = 4
RETRY_BACKOFF = 1.0
RETRY_STATUSES = (429, 500, 502, 503, 504)


class ModelSpec(NamedTuple):
    """A downloadable ONNX weight, its expected SHA256, and its pinned upstream URL."""

    filename: str
    sha256: str
    url: str


def sha256(path: Path) -> str:
    """Return the lowercase hex SHA256 digest of `path`."""
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check_file(path: Path, expected: str, label: str) -> str | None:
    """Return a problem description when `path` is missing, unreadable, or fails SHA256, else None."""
    if not path.is_file():
        return f"missing {label}: {path}"
    try:
        actual = sha256(path)
    except OSError as e:
        return f"unreadable {label} ({path}): {e}"
    if actual != expected:
        return f"SHA256 mismatch for {label} ({path}): expected {expected}, got {actual}"
    return None


def install_from_dir(spec: ModelSpec, source_dir: Path, dest: Path) -> str | None:
    """Copy `spec.filename` from `source_dir` into `dest` via a `.part` file after SHA256 verification."""
    src = source_dir / spec.filename
    if not src.is_file():
        return f"source model missing: {src}"
    part = dest.with_name(f"{dest.name}.{os.getpid()}.part")
    try:
        shutil.copyfile(src, part)
        actual = sha256(part)
        if actual != spec.sha256:
            return f"SHA256 mismatch for {src}: expected {spec.sha256}, got {actual}"
        part.replace(dest)
    except OSError as e:
        return f"copy failed for {src} -> {dest}: {e}"
    finally:
        if part.exists():
            part.unlink()
    return None


def download(spec: ModelSpec, dest: Path, http: urllib3.PoolManager) -> str | None:
    """Stream `spec.url` into `dest` via a `.part` file after SHA256 verification."""
    part = dest.with_name(f"{dest.name}.{os.getpid()}.part")
    try:
        resp = http.request("GET", spec.url, preload_content=False)
        try:
            if resp.status != HTTPStatus.OK:
                return f"download failed for {spec.filename}: HTTP {resp.status} from {spec.url}"
            with part.open("wb") as out:
                for chunk in resp.stream(CHUNK_BYTES):
                    out.write(chunk)
        finally:
            resp.release_conn()
        actual = sha256(part)
        if actual != spec.sha256:
            return f"SHA256 mismatch for downloaded {spec.filename}: expected {spec.sha256}, got {actual}"
        part.replace(dest)
    except (OSError, urllib3.exceptions.HTTPError) as e:
        return f"download failed for {spec.filename}: {type(e).__name__}: {e}"
    finally:
        if part.exists():
            part.unlink()
    return None


def parse_args(
    argv: Sequence[str] | None,
    *,
    description: str,
    dir_help: str,
    check_help: str,
    from_help: str,
) -> argparse.Namespace:
    """Parse standard `--config | --dir` and `--check | --from` flags for model fetchers."""
    parser = argparse.ArgumentParser(description=description)
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--config", type=Path, help="config.yaml path (default: live config.yaml)")
    target.add_argument("--dir", type=Path, help=dir_help)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help=check_help)
    mode.add_argument("--from", dest="from_dir", type=Path, help=from_help)
    return parser.parse_args(argv)


def _sync_one(
    spec: ModelSpec,
    target_dir: Path,
    from_dir: Path | None,
    http: urllib3.PoolManager | None,
) -> str | None:
    dest = target_dir / spec.filename
    if check_file(dest, spec.sha256, spec.filename) is None:
        sys.stdout.write(f"ok: {dest} already verified\n")
        return None
    if from_dir is not None:
        sys.stdout.write(f"copying {spec.filename} from {from_dir} -> {dest}\n")
        err = install_from_dir(spec, from_dir, dest)
    else:
        if http is None:
            msg = "HTTP pool missing without --from"
            raise RuntimeError(msg)
        sys.stdout.write(f"downloading {spec.filename} -> {dest}\n")
        err = download(spec, dest, http)
    if err is None:
        sys.stdout.write(f"ok: {dest} verified\n")
    return err


class FetchOptions(NamedTuple):
    """Execution options for `run_fetch`."""

    from_dir: Path | None = None
    check: bool = False
    extra_check: Callable[[], str | None] | None = None
    check_ok_message: str | None = None


def _run_check(specs: Sequence[ModelSpec], target_dir: Path, options: FetchOptions) -> int:
    problems: list[str] = []
    if options.extra_check is not None and (extra_err := options.extra_check()) is not None:
        problems.append(extra_err)
    for spec in specs:
        err = check_file(target_dir / spec.filename, spec.sha256, spec.filename)
        if err is not None:
            problems.append(err)
    if problems:
        for line in problems:
            sys.stderr.write(f"{line}\n")
        return 1
    if options.check_ok_message is not None:
        sys.stdout.write(f"{options.check_ok_message}\n")
    else:
        for spec in specs:
            sys.stdout.write(f"ok: {target_dir / spec.filename} verified\n")
    return 0


def run_fetch(specs: Sequence[ModelSpec], target_dir: Path, options: FetchOptions) -> int:
    """Check or install all `specs` into `target_dir` (and run optional `extra_check`); return exit code."""
    if options.check:
        return _run_check(specs, target_dir, options)

    if options.extra_check is not None and (extra_err := options.extra_check()) is not None:
        sys.stderr.write(f"{extra_err}\n")
        return 1

    try:
        target_dir.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        sys.stderr.write(f"cannot create target dir {target_dir}: {e}\n")
        return 1

    http = (
        None
        if options.from_dir is not None
        else urllib3.PoolManager(
            retries=urllib3.Retry(total=RETRY_TOTAL, backoff_factor=RETRY_BACKOFF, status_forcelist=RETRY_STATUSES),
            timeout=urllib3.Timeout(connect=CONNECT_TIMEOUT_S, read=READ_TIMEOUT_S),
        )
    )
    for spec in specs:
        err = _sync_one(spec, target_dir, options.from_dir, http)
        if err is not None:
            sys.stderr.write(f"{err}\n")
            return 1
    return 0
