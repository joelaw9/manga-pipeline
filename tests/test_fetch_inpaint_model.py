"""Tests for `scripts/fetch_inpaint_model.py` (--check, --from, SHA256 mismatch refusal)."""

import hashlib
from pathlib import Path

from manga_pipeline import inpaint
from scripts import fetch_inpaint_model

from tests.timing import budget


@budget(load="fs")
def test_fetch_inpaint_model_from_dir_and_check_and_mismatch(tmp_path: Path, monkeypatch, capsys):
    """Copies and verifies matching SHA256, rejects corrupt source without leaving .part files, and checks status."""
    payload = b"fake-lama-onnx-bytes"
    digest = hashlib.sha256(payload).hexdigest()
    monkeypatch.setattr(fetch_inpaint_model, "MODEL_SHA256", digest)

    src = tmp_path / "src"
    dst = tmp_path / "dst"
    src.mkdir()
    assert fetch_inpaint_model.main(["--dir", str(dst), "--check"]) == 1
    capsys.readouterr()

    (src / inpaint.MODEL_NAME).write_bytes(b"corrupt")
    assert fetch_inpaint_model.main(["--dir", str(dst), "--from", str(src)]) == 1
    assert not (dst / inpaint.MODEL_NAME).exists()
    assert not list(dst.glob("*.part"))
    capsys.readouterr()

    (src / inpaint.MODEL_NAME).write_bytes(payload)
    assert fetch_inpaint_model.main(["--dir", str(dst), "--from", str(src)]) == 0
    assert (dst / inpaint.MODEL_NAME).read_bytes() == payload
    assert fetch_inpaint_model.main(["--dir", str(dst), "--check"]) == 0
    assert "verified" in capsys.readouterr().out
