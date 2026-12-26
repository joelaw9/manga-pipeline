"""Tests for scripts/fetch_ocr_models.py (offline, synthetic model bytes)."""

import hashlib
from pathlib import Path

import pytest

from manga_pipeline.junk import ocr
from scripts import fetch_ocr_models

from tests.timing import budget


def _patch_specs(monkeypatch, tmp_path: Path):
    ko = tmp_path / "korean.onnx"
    ko_bytes = b"korean-model"
    ko.write_bytes(ko_bytes)
    det_bytes = b"det-medium-model"
    rec_bytes = b"rec-medium-model"
    monkeypatch.setattr(ocr, "KOREAN_MODEL", ko)
    monkeypatch.setattr(fetch_ocr_models, "KOREAN_MODEL_SHA256", hashlib.sha256(ko_bytes).hexdigest())
    specs = (
        fetch_ocr_models.ModelSpec(
            ocr.DET_MEDIUM_NAME, hashlib.sha256(det_bytes).hexdigest(), "https://example.invalid/det.onnx"
        ),
        fetch_ocr_models.ModelSpec(
            ocr.REC_MEDIUM_NAME, hashlib.sha256(rec_bytes).hexdigest(), "https://example.invalid/rec.onnx"
        ),
    )
    monkeypatch.setattr(fetch_ocr_models, "MEDIUM_MODELS", specs)
    return det_bytes, rec_bytes, ko


@budget(load="fs")
def test_check_passes_when_all_three_models_match_sha256(monkeypatch, tmp_path, capsys):
    det_bytes, rec_bytes, _ = _patch_specs(monkeypatch, tmp_path)
    target = tmp_path / "ocr"
    target.mkdir()
    (target / ocr.DET_MEDIUM_NAME).write_bytes(det_bytes)
    (target / ocr.REC_MEDIUM_NAME).write_bytes(rec_bytes)
    assert fetch_ocr_models.main(["--dir", str(target), "--check"]) == 0
    assert "ok: all 3 OCR models verified" in capsys.readouterr().out


@budget(load="fs")
def test_check_fails_on_missing_or_corrupt_model(monkeypatch, tmp_path, capsys):
    det_bytes, _rec_bytes, _ = _patch_specs(monkeypatch, tmp_path)
    target = tmp_path / "ocr"
    target.mkdir()
    (target / ocr.DET_MEDIUM_NAME).write_bytes(det_bytes)
    assert fetch_ocr_models.main(["--dir", str(target), "--check"]) == 1
    assert ocr.REC_MEDIUM_NAME in capsys.readouterr().err

    (target / ocr.REC_MEDIUM_NAME).write_bytes(b"corrupt")
    assert fetch_ocr_models.main(["--dir", str(target), "--check"]) == 1
    assert "SHA256 mismatch" in capsys.readouterr().err


@budget(load="fs")
def test_from_dir_copies_atomically_and_skips_valid_on_rerun(monkeypatch, tmp_path, capsys):
    det_bytes, rec_bytes, _ = _patch_specs(monkeypatch, tmp_path)
    src = tmp_path / "src"
    src.mkdir()
    (src / ocr.DET_MEDIUM_NAME).write_bytes(det_bytes)
    (src / ocr.REC_MEDIUM_NAME).write_bytes(rec_bytes)
    target = tmp_path / "dst"

    assert fetch_ocr_models.main(["--dir", str(target), "--from", str(src)]) == 0
    assert (target / ocr.DET_MEDIUM_NAME).read_bytes() == det_bytes
    assert (target / ocr.REC_MEDIUM_NAME).read_bytes() == rec_bytes
    assert list(target.glob("*.part")) == []

    capsys.readouterr()
    assert fetch_ocr_models.main(["--dir", str(target), "--from", str(src)]) == 0
    assert "already verified" in capsys.readouterr().out


@budget(load="fs")
def test_from_dir_fails_fast_on_corrupt_or_missing_without_network(monkeypatch, tmp_path, capsys):
    det_bytes, _rec_bytes, _ = _patch_specs(monkeypatch, tmp_path)
    src = tmp_path / "src"
    src.mkdir()
    (src / ocr.DET_MEDIUM_NAME).write_bytes(b"bad-bytes")
    target = tmp_path / "dst"

    assert fetch_ocr_models.main(["--dir", str(target), "--from", str(src)]) == 1
    assert "SHA256 mismatch" in capsys.readouterr().err
    assert not (target / ocr.DET_MEDIUM_NAME).exists()
    assert list(target.glob("*.part")) == []

    (src / ocr.DET_MEDIUM_NAME).write_bytes(det_bytes)
    assert fetch_ocr_models.main(["--dir", str(target), "--from", str(src)]) == 1
    assert "source model missing" in capsys.readouterr().err
    assert not (target / ocr.REC_MEDIUM_NAME).exists()


@budget(load="pure")
@pytest.mark.parametrize(
    "argv",
    [
        ["--config", "a.yaml", "--dir", "models"],
        ["--check", "--from", "src"],
    ],
)
def test_mutually_exclusive_flags_exit_2(argv):
    with pytest.raises(SystemExit) as exc:
        fetch_ocr_models.main(argv)
    assert exc.value.code == 2
