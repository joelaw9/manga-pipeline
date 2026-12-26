"""The review tool's translations (plan human-review, Plan B, step 1b): the reply, the text sent, the kept file."""

import json

import pytest
from PIL import Image

from manga_pipeline.junk import ocr
from scripts.human_review import translate

from tests.timing import budget


@budget(load="pure")
def test_a_reply_gives_its_english_and_language():
    body = json.dumps([[["Hello ", "안녕", None], ["world", "세계"], [None, None, "x"]], None, "ko"]).encode()
    assert translate.parse_reply(body) == ("Hello world", "ko"), "the segments joined, the detected language"
    assert translate.parse_reply(b"[null]") == ("", ""), "no segments: no text"
    for bad in (b"{}", b"[]", b'[["x"]]', b"[[[1]]]"):
        with pytest.raises(ValueError, match="translate reply"):
            translate.parse_reply(bad)


@pytest.fixture
def no_ocr(monkeypatch):
    """OCR that reads the given text and Korean lines; return the dict to set them in."""
    read = {"text": "", "lines": []}
    monkeypatch.setattr(ocr, "text", lambda _im, _device, _model_dir: read["text"])
    monkeypatch.setattr(ocr, "lines", lambda _im, _device: [(0, 0, line) for line in read["lines"]])
    return read


@budget(load="fs")
def test_the_text_sent_follows_the_old_tools_order(tmp_path, no_ocr):
    image = tmp_path / "unit.png"
    Image.new("RGB", (8, 8), "white").save(image)
    assert translate.source_text(" 스캔 ", image, tmp_path) == ("스캔", "ocr_notes"), "stored CJK text first"
    no_ocr["text"] = "ここ"
    assert translate.source_text("", image, tmp_path) == ("ここ", "cjk_ocr"), (
        "no stored text: the image read, when Japanese"
    )
    no_ocr["lines"] = ["안녕", "안녕", "세계"]
    assert translate.source_text("scan by x", image, tmp_path) == ("안녕\n세계", "korean_ocr"), (
        "Korean lines (a repeat dropped) over Latin stored text"
    )
    no_ocr["lines"] = ["abc"]
    assert translate.source_text("scan by x", image, tmp_path) == ("scan by x", "ocr_notes"), (
        "no Hangul read: the stored text"
    )
    assert translate.source_text("", None, tmp_path) == ("", ""), "no text and no image: nothing"


@budget(load="fs")
@pytest.mark.usefixtures("no_ocr")
def test_a_translation_is_kept_until_forced(tmp_path, monkeypatch):
    sent: list[str] = []
    monkeypatch.setattr(translate, "to_english", lambda text: (sent.append(text), (text.upper(), "en"))[1])
    store = translate.Store(tmp_path)
    first = translate.translate_unit(store, "u1", translate.UnitTarget("scan by x", None, tmp_path), force=False)
    assert first["english"] == "SCAN BY X", "translated and kept"
    same = translate.translate_unit(store, "u1", translate.UnitTarget("other", None, tmp_path), force=False)
    assert same == first, "kept: not sent again"
    forced = translate.translate_unit(store, "u1", translate.UnitTarget("other", None, tmp_path), force=True)
    assert forced["english"] == "OTHER", "force: sent again"
    assert sent == ["scan by x", "other"], "2 requests"
    assert translate.read(tmp_path / translate.FILE)["u1"]["korean"] == "other", "the file holds the last"

    (tmp_path / translate.FILE).write_text(json.dumps({"u2": {"v": 2, "x": 1}}), encoding="utf-8")
    assert translate.read(tmp_path / translate.FILE) == {}, "another version's entry is not kept"
    (tmp_path / translate.FILE).write_text(json.dumps({"u2": {"v": translate.VERSION}}), encoding="utf-8")
    with pytest.raises(translate.TranslationsError, match="u2"):
        translate.Store(tmp_path)
