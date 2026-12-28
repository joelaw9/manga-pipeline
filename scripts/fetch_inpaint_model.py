"""Fetch and SHA256-verify the local LaMa ONNX inpainting model.

Production loads `inpainting_lama_2025jan.onnx` from `<paths.ml_models>/inpaint/` on the shared NAS; CI and local
worktrees fetch it into gitignored `models/` via `--dir models`.

    python -m scripts.fetch_inpaint_model [--config PATH | --dir DIR] [--check | --from DIR]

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

import urllib3

from manga_pipeline import config, inpaint

CHUNK_BYTES = 1024 * 1024
CONNECT_TIMEOUT_S = 15.0
READ_TIMEOUT_S = 60.0
RETRY_TOTAL = 4
RETRY_BACKOFF = 1.0
RETRY_STATUSES = (429, 500, 502, 503, 504)
MODEL_SHA256 = "7df918ac3921d3daf0aae1d219776cf0dc4e4935f035af81841b40adcf74fdf2"
MODEL_URL = "https://huggingface.co/opencv/inpainting_lama/resolve/main/inpainting_lama_2025jan.onnx"


def _sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _check_file(path: Path) -> str | None:
    if not path.is_file():
        return f"missing {inpaint.MODEL_NAME}: {path}"
    try:
        actual = _sha256(path)
    except OSError as e:
        return f"unreadable {inpaint.MODEL_NAME} ({path}): {e}"
    if actual != MODEL_SHA256:
        return f"SHA256 mismatch for {inpaint.MODEL_NAME} ({path}): expected {MODEL_SHA256}, got {actual}"
    return None


def _install_from_dir(source_dir: Path, dest: Path) -> str | None:
    src = source_dir / inpaint.MODEL_NAME
    if not src.is_file():
        return f"source model missing: {src}"
    part = dest.with_name(f"{dest.name}.{os.getpid()}.part")
    try:
        shutil.copyfile(src, part)
        actual = _sha256(part)
        if actual != MODEL_SHA256:
            return f"SHA256 mismatch for {src}: expected {MODEL_SHA256}, got {actual}"
        part.replace(dest)
    except OSError as e:
        return f"copy failed for {src} -> {dest}: {e}"
    finally:
        if part.exists():
            part.unlink()
    return None


def _download(dest: Path, http: urllib3.PoolManager) -> str | None:
    part = dest.with_name(f"{dest.name}.{os.getpid()}.part")
    try:
        resp = http.request("GET", MODEL_URL, preload_content=False)
        try:
            if resp.status != HTTPStatus.OK:
                return f"download failed for {inpaint.MODEL_NAME}: HTTP {resp.status} from {MODEL_URL}"
            with part.open("wb") as out:
                for chunk in resp.stream(CHUNK_BYTES):
                    out.write(chunk)
        finally:
            resp.release_conn()
        actual = _sha256(part)
        if actual != MODEL_SHA256:
            return f"SHA256 mismatch for downloaded {inpaint.MODEL_NAME}: expected {MODEL_SHA256}, got {actual}"
        part.replace(dest)
    except (OSError, urllib3.exceptions.HTTPError) as e:
        return f"download failed for {inpaint.MODEL_NAME}: {type(e).__name__}: {e}"
    finally:
        if part.exists():
            part.unlink()
    return None


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fetch and SHA256-verify the LaMa ONNX inpainting model.")
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--config", type=Path, help="config.yaml path (default: live config.yaml)")
    target.add_argument("--dir", type=Path, help="target directory instead of <paths.ml_models>/inpaint")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="verify model without writing or downloading")
    mode.add_argument("--from", dest="from_dir", type=Path, help="copy model from DIR (no network fallback)")
    return parser.parse_args(argv)


def _target_dir(args: argparse.Namespace) -> Path:
    dir_arg: Path | None = args.dir
    if dir_arg is not None:
        return dir_arg
    cfg_arg: Path | None = args.config
    return inpaint.model_path(config.load_machine(cfg_arg)).parent


def main(argv: Sequence[str] | None = None) -> int:
    """Run CLI and return exit code (0 ok, 1 error, 2 usage)."""
    args = _parse_args(argv)
    target_dir = _target_dir(args)
    dest = target_dir / inpaint.MODEL_NAME
    if args.check:
        err = _check_file(dest)
        if err is not None:
            sys.stderr.write(f"{err}\n")
            return 1
        sys.stdout.write(f"ok: {dest} verified\n")
        return 0
    if _check_file(dest) is None:
        sys.stdout.write(f"ok: {dest} already verified\n")
        return 0
    try:
        target_dir.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        sys.stderr.write(f"cannot create target dir {target_dir}: {e}\n")
        return 1
    from_dir: Path | None = args.from_dir
    if from_dir is not None:
        sys.stdout.write(f"copying {inpaint.MODEL_NAME} from {from_dir} -> {dest}\n")
        err = _install_from_dir(from_dir, dest)
    else:
        http = urllib3.PoolManager(
            retries=urllib3.Retry(total=RETRY_TOTAL, backoff_factor=RETRY_BACKOFF, status_forcelist=RETRY_STATUSES),
            timeout=urllib3.Timeout(connect=CONNECT_TIMEOUT_S, read=READ_TIMEOUT_S),
        )
        sys.stdout.write(f"downloading {inpaint.MODEL_NAME} -> {dest}\n")
        err = _download(dest, http)
    if err is not None:
        sys.stderr.write(f"{err}\n")
        return 1
    sys.stdout.write(f"ok: {dest} verified\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
