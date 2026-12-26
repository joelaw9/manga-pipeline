"""Tests for scripts/fetch_ocr_models.py (offline, synthetic model bytes)."""

import hashlib
from http import HTTPStatus
from pathlib import Path

import pytest
import urllib3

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


class _FakeResponse:
    def __init__(self, status: int, data: bytes = b"") -> None:
        self.status = status
        self._data = data
        self.released = False

    def stream(self, _chunk_bytes: int):
        yield self._data

    def release_conn(self) -> None:
        self.released = True


class _FakePool:
    def __init__(self, responses: dict[str, _FakeResponse | Exception]) -> None:
        self._responses = responses
        self.seen: list[_FakeResponse] = []

    def request(self, _method: str, url: str, *, preload_content: bool):
        assert preload_content is False
        val = self._responses[url]
        if isinstance(val, Exception):
            raise val
        self.seen.append(val)
        return val


@budget(load="fs")
def test_download_streams_atomically_and_cleans_part_on_errors(monkeypatch, tmp_path, capsys):
    det_bytes, rec_bytes, _ = _patch_specs(monkeypatch, tmp_path)
    det_url = fetch_ocr_models.MEDIUM_MODELS[0].url
    rec_url = fetch_ocr_models.MEDIUM_MODELS[1].url
    target = tmp_path / "dl"

    # 200 OK for both models
    ok_pool = _FakePool(
        {
            det_url: _FakeResponse(HTTPStatus.OK, det_bytes),
            rec_url: _FakeResponse(HTTPStatus.OK, rec_bytes),
        }
    )
    monkeypatch.setattr(urllib3, "PoolManager", lambda **_kw: ok_pool)
    assert fetch_ocr_models.main(["--dir", str(target)]) == 0
    assert (target / ocr.DET_MEDIUM_NAME).read_bytes() == det_bytes
    assert (target / ocr.REC_MEDIUM_NAME).read_bytes() == rec_bytes
    assert list(target.glob("*.part")) == []
    assert all(r.released for r in ok_pool.seen)

    # Non-200 HTTP status
    t2 = tmp_path / "dl_404"
    bad_status_pool = _FakePool({det_url: _FakeResponse(HTTPStatus.NOT_FOUND)})
    monkeypatch.setattr(urllib3, "PoolManager", lambda **_kw: bad_status_pool)
    assert fetch_ocr_models.main(["--dir", str(t2)]) == 1
    assert "HTTP 404" in capsys.readouterr().err
    assert not (t2 / ocr.DET_MEDIUM_NAME).exists()
    assert list(t2.glob("*.part")) == []

    # SHA256 mismatch
    t3 = tmp_path / "dl_sha"
    bad_sha_pool = _FakePool({det_url: _FakeResponse(HTTPStatus.OK, b"wrong")})
    monkeypatch.setattr(urllib3, "PoolManager", lambda **_kw: bad_sha_pool)
    assert fetch_ocr_models.main(["--dir", str(t3)]) == 1
    assert "SHA256 mismatch" in capsys.readouterr().err
    assert not (t3 / ocr.DET_MEDIUM_NAME).exists()
    assert list(t3.glob("*.part")) == []

    # HTTPError
    t4 = tmp_path / "dl_err"
    err_pool = _FakePool(
        {
            det_url: urllib3.exceptions.ReadTimeoutError(
                urllib3.HTTPConnectionPool("example.invalid"), det_url, "timeout"
            )
        }
    )
    monkeypatch.setattr(urllib3, "PoolManager", lambda **_kw: err_pool)
    assert fetch_ocr_models.main(["--dir", str(t4)]) == 1
    assert "ReadTimeoutError" in capsys.readouterr().err
    assert list(t4.glob("*.part")) == []


@budget(load="fs")
def test_unreadable_model_and_target_mkdir_error_return_1(monkeypatch, tmp_path, capsys):
    _patch_specs(monkeypatch, tmp_path)
    blocker = tmp_path / "not_a_dir"
    blocker.write_bytes(b"file")
    assert fetch_ocr_models.main(["--dir", str(blocker / "sub")]) == 1
    assert "cannot create target dir" in capsys.readouterr().err
