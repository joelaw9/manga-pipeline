# Vendored models

`korean_PP-OCRv5_rec_mobile.onnx`: RapidOCR's Korean text recognizer (PaddleOCR PP-OCRv5 mobile, Apache License 2.0),
read by `manga_pipeline/junk/ocr.py` (`text`'s Korean fallback and `lines`, `junk cut`'s official staff-credit rows). The `rapidocr` wheel ships
without it and downloads it on first use, so it is kept here instead (plan junk-cut-credit-rows, D1).

- Source: https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv5/rec/korean_PP-OCRv5_rec_mobile.onnx
- SHA256: cd6e2ea50f6943ca7271eb8c56a877a5a90720b7047fe9c41a2e541a25773c9b (as `rapidocr` 3.10.0's
  `default_models.yaml` lists it)
- License: Apache License 2.0 (PaddleOCR, https://github.com/PaddlePaddle/PaddleOCR)
