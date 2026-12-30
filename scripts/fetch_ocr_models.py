"""Fetch and SHA256-verify PP-OCRv6 medium ONNX models (and verify the vendored Korean model).

Production loads the 2 medium ONNX files from `<paths.ml_models>/ocr/` on the shared NAS; CI and local worktrees
fetch them into gitignored `models/` via `--dir models`.

    python -m scripts.fetch_ocr_models [--config PATH | --dir DIR] [--check | --from DIR]

Exit codes: 0 valid/fetched, 1 missing/corrupt/download error, 2 usage error.
"""

from collections.abc import Sequence
from typing import TYPE_CHECKING

from manga_pipeline import config
from manga_pipeline.junk import ocr
from scripts import model_fetch
from scripts.model_fetch import ModelSpec

if TYPE_CHECKING:
    from pathlib import Path

KOREAN_MODEL_SHA256 = "cd6e2ea50f6943ca7271eb8c56a877a5a90720b7047fe9c41a2e541a25773c9b"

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


def main(argv: Sequence[str] | None = None) -> int:
    """Run CLI and return exit code (0 ok, 1 error, 2 usage)."""
    args = model_fetch.parse_args(
        argv,
        description="Fetch and SHA256-verify PP-OCRv6 medium ONNX models.",
        dir_help="target directory instead of <paths.ml_models>/ocr",
        check_help="verify all 3 OCR models without writing or downloading",
        from_help="copy medium models from DIR (no network fallback)",
    )
    dir_arg: Path | None = args.dir
    target_dir = dir_arg if dir_arg is not None else ocr.models_dir(config.load_machine(args.config))
    return model_fetch.run_fetch(
        MEDIUM_MODELS,
        target_dir,
        model_fetch.FetchOptions(
            from_dir=args.from_dir,
            check=args.check,
            extra_check=lambda: model_fetch.check_file(ocr.KOREAN_MODEL, KOREAN_MODEL_SHA256, ocr.KOREAN_MODEL.name),
            check_ok_message=f"ok: all 3 OCR models verified in {target_dir} (korean: {ocr.KOREAN_MODEL})",
        ),
    )


if __name__ == "__main__":
    raise SystemExit(main())
