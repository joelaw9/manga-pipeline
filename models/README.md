# Vendored and fetched OCR models

`korean_PP-OCRv5_rec_mobile.onnx` (committed in git): RapidOCR's Korean text recognizer (PaddleOCR PP-OCRv5 mobile, Apache License 2.0),
read by `manga_pipeline/junk/ocr.py` (`text`'s Korean fallback and `lines`, `junk cut`'s official staff-credit rows). The `rapidocr` wheel ships
without it and downloads it on first use, so it is kept here instead (plan junk-cut-credit-rows, D1).

- Source: https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv5/rec/korean_PP-OCRv5_rec_mobile.onnx
- SHA256: cd6e2ea50f6943ca7271eb8c56a877a5a90720b7047fe9c41a2e541a25773c9b (as `rapidocr` 3.10.0's
  `default_models.yaml` lists it)
- License: Apache License 2.0 (PaddleOCR, https://github.com/PaddlePaddle/PaddleOCR)

## Primary PP-OCRv6 medium models (gitignored)

Production loads these 2 files from `<paths.ml_models>/ocr/` on the shared NAS; CI and local worktrees fetch them into
gitignored `models/` via `python -m scripts.fetch_ocr_models --dir models` (Apache License 2.0, `rapidocr` 3.10.0):

- `PP-OCRv6_det_medium.onnx`
  - Source: https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv6/det/PP-OCRv6_det_medium.onnx
  - SHA256: 92078b7355007ccfffcd4c8cd441a3afd4538904d06881b29a155e1e679907c2
- `PP-OCRv6_rec_medium.onnx`
  - Source: https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv6/rec/PP-OCRv6_rec_medium.onnx
  - SHA256: eef444829dbbe18d7fea59a3f6eb75647518d2b3a9568d27c92e42940204894b
