"""Fetch and SHA256-verify PP-OCRv6 medium ONNX models (and verify the vendored Korean model).

Production loads the 2 medium ONNX files from `<paths.ml_models>/ocr/` on the shared NAS; CI and local worktrees
fetch them into gitignored `models/` via `--dir models`.

    python -m scripts.fetch_ocr_models [--config PATH | --dir DIR] [--check | --from DIR]

Exit codes: 0 valid/fetched, 1 missing/corrupt/download error, 2 usage error.
"""

import argparse
import hashlib
import os
import shutil
import sys
from collections.abc import Sequence
from http import HTTPStatus
from pathlib import Path
from typing import NamedTuple

import urllib3

from manga_pipeline import config
from manga_pipeline.junk import ocr

CHUNK_BYTES = 1024 * 1024
CONNECT_TIMEOUT_S = 15.0
READ_TIMEOUT_S = 60.0
RETRY_TOTAL = 4
RETRY_BACKOFF = 1.0
RETRY_STATUSES = (429, 500, 502, 503, 504)
KOREAN_MODEL_SHA256 = "cd6e2ea50f6943ca7271eb8c56a877a5a90720b7047fe9c41a2e541a25773c9b"


class ModelSpec(NamedTuple):
    """A downloadable OCR ONNX weight, its expected SHA256, and its pinned upstream URL."""

    filename: str
    sha256: str
    url: str


MEDIUM_MODELS: tuple[ModelSpec, ...] = (
    ModelSpec(
        filename=ocr.DET_MEDIUM_NAME,
        sha256="92078b7355007ccfffcd4c8cd441a3afd4538904d06881b29a155e1e679907c2",
        url=(
            "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0"
            "/onnx/PP-OCRv6/det/PP-OCRv6_det_medium.onnx"
        ),
    ),
    ModelSpec(
        filename=ocr.REC_MEDIUM_NAME,
        sha256="eef444829dbbe18d7fea59a3f6eb75647518d2b3a9568d27c92e42940204894b",
        url=(
            "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0"
            "/onnx/PP-OCRv6/rec/PP-OCRv6_rec_medium.onnx"
        ),
    ),
)


def _sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _check_file(path: Path, expected: str, label: str) -> str | None:
    if not path.is_file():
        return f"missing {label}: {path}"
    try:
        actual = _sha256(path)
    except OSError as e:
        return f"unreadable {label} ({path}): {e}"
    if actual != expected:
        return f"SHA256 mismatch for {label} ({path}): expected {expected}, got {actual}"
    return None


def _check_all(target_dir: Path) -> list[str]:
    problems: list[str] = []
    ko_err = _check_file(ocr.KOREAN_MODEL, KOREAN_MODEL_SHA256, ocr.KOREAN_MODEL.name)
    if ko_err is not None:
        problems.append(ko_err)
    for spec in MEDIUM_MODELS:
        err = _check_file(target_dir / spec.filename, spec.sha256, spec.filename)
        if err is not None:
            problems.append(err)
    return problems


def _install_from_dir(spec: ModelSpec, source_dir: Path, dest: Path) -> str | None:
    src = source_dir / spec.filename
    if not src.is_file():
        return f"source model missing: {src}"
    part = dest.with_name(f"{dest.name}.{os.getpid()}.part")
    try:
        shutil.copyfile(src, part)
        actual = _sha256(part)
        if actual != spec.sha256:
            return f"SHA256 mismatch for {src}: expected {spec.sha256}, got {actual}"
        part.replace(dest)
    except OSError as e:
        return f"copy failed for {src} -> {dest}: {e}"
    finally:
        if part.exists():
            part.unlink()
    return None


def _download(spec: ModelSpec, dest: Path, http: urllib3.PoolManager) -> str | None:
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
        actual = _sha256(part)
        if actual != spec.sha256:
            return f"SHA256 mismatch for downloaded {spec.filename}: expected {spec.sha256}, got {actual}"
        part.replace(dest)
    except (OSError, urllib3.exceptions.HTTPError) as e:
        return f"download failed for {spec.filename}: {type(e).__name__}: {e}"
    finally:
        if part.exists():
            part.unlink()
    return None


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fetch and SHA256-verify PP-OCRv6 medium ONNX models.")
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--config", type=Path, help="config.yaml path (default: live config.yaml)")
    target.add_argument("--dir", type=Path, help="target directory instead of <paths.ml_models>/ocr")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="verify all 3 OCR models without writing or downloading")
    mode.add_argument("--from", dest="from_dir", type=Path, help="copy medium models from DIR (no network fallback)")
    return parser.parse_args(argv)


def _target_dir(args: argparse.Namespace) -> Path:
    dir_arg: Path | None = args.dir
    if dir_arg is not None:
        return dir_arg
    cfg_arg: Path | None = args.config
    return ocr.models_dir(config.load_machine(cfg_arg))


def _sync_medium(
    spec: ModelSpec,
    target_dir: Path,
    from_dir: Path | None,
    http: urllib3.PoolManager | None,
) -> str | None:
    dest = target_dir / spec.filename
    if _check_file(dest, spec.sha256, spec.filename) is None:
        sys.stdout.write(f"ok: {dest} already verified\n")
        return None
    if from_dir is not None:
        sys.stdout.write(f"copying {spec.filename} from {from_dir} -> {dest}\n")
        err = _install_from_dir(spec, from_dir, dest)
    else:
        if http is None:
            msg = "HTTP pool missing without --from"
            raise RuntimeError(msg)
        sys.stdout.write(f"downloading {spec.filename} -> {dest}\n")
        err = _download(spec, dest, http)
    if err is None:
        sys.stdout.write(f"ok: {dest} verified\n")
    return err


def main(argv: Sequence[str] | None = None) -> int:
    """Run CLI and return exit code (0 ok, 1 error, 2 usage)."""
    args = _parse_args(argv)
    target_dir = _target_dir(args)
    if args.check:
        problems = _check_all(target_dir)
        if problems:
            for line in problems:
                sys.stderr.write(f"{line}\n")
            return 1
        sys.stdout.write(f"ok: all 3 OCR models verified in {target_dir} (korean: {ocr.KOREAN_MODEL})\n")
        return 0

    ko_err = _check_file(ocr.KOREAN_MODEL, KOREAN_MODEL_SHA256, ocr.KOREAN_MODEL.name)
    if ko_err is not None:
        sys.stderr.write(f"{ko_err}\n")
        return 1

    try:
        target_dir.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        sys.stderr.write(f"cannot create target dir {target_dir}: {e}\n")
        return 1
    from_dir: Path | None = args.from_dir
    http = (
        None
        if from_dir is not None
        else urllib3.PoolManager(
            retries=urllib3.Retry(total=RETRY_TOTAL, backoff_factor=RETRY_BACKOFF, status_forcelist=RETRY_STATUSES),
            timeout=urllib3.Timeout(connect=CONNECT_TIMEOUT_S, read=READ_TIMEOUT_S),
        )
    )
    for spec in MEDIUM_MODELS:
        err = _sync_medium(spec, target_dir, from_dir, http)
        if err is not None:
            sys.stderr.write(f"{err}\n")
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
