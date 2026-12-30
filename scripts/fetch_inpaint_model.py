"""Fetch and SHA256-verify the local LaMa ONNX inpainting model.

Production loads `inpainting_lama_2025jan.onnx` from `<paths.ml_models>/inpaint/` on the shared NAS; CI and local
worktrees fetch it into gitignored `models/` via `--dir models`.

    python -m scripts.fetch_inpaint_model [--config PATH | --dir DIR] [--check | --from DIR]

Exit codes: 0 valid/fetched, 1 missing/corrupt/download error, 2 usage error.
"""

from collections.abc import Sequence
from typing import TYPE_CHECKING

from manga_pipeline import config, inpaint
from scripts import model_fetch
from scripts.model_fetch import ModelSpec

if TYPE_CHECKING:
    from pathlib import Path

MODEL_SHA256 = "7df918ac3921d3daf0aae1d219776cf0dc4e4935f035af81841b40adcf74fdf2"
MODEL_URL = "https://huggingface.co/opencv/inpainting_lama/resolve/main/inpainting_lama_2025jan.onnx"


def main(argv: Sequence[str] | None = None) -> int:
    """Run CLI and return exit code (0 ok, 1 error, 2 usage)."""
    args = model_fetch.parse_args(
        argv,
        description="Fetch and SHA256-verify the LaMa ONNX inpainting model.",
        dir_help="target directory instead of <paths.ml_models>/inpaint",
        check_help="verify model without writing or downloading",
        from_help="copy model from DIR (no network fallback)",
    )
    dir_arg: Path | None = args.dir
    target_dir = dir_arg if dir_arg is not None else inpaint.model_path(config.load_machine(args.config)).parent
    spec = ModelSpec(inpaint.MODEL_NAME, MODEL_SHA256, MODEL_URL)
    return model_fetch.run_fetch(
        (spec,), target_dir, model_fetch.FetchOptions(from_dir=args.from_dir, check=args.check)
    )


if __name__ == "__main__":
    raise SystemExit(main())
