"""OCR of strip units and the keyword test (SPEC "Junk decisions", candidates; "Preflight", OCR device)."""

import os
import queue
import threading
import time
from pathlib import Path

import onnxruntime
import pytest
from PIL import Image, ImageDraw, ImageFont

from manga_pipeline import cli, preflight
from manga_pipeline.junk import ocr

from tests import base_cfg
from tests.builders import problem_text
from tests.timing import budget

JUNK_FIX = Path(__file__).parent / "fixtures_pages" / "junk"


def words() -> ocr.WordLists:
    junk = base_cfg()["junk"]
    return {"keywords": junk["keywords"], "weak": junk["weak"], "paired": junk["paired"], "suppress": junk["suppress"]}


@budget()
@pytest.mark.parametrize(
    ("text", "height", "hits"),
    [
        ("Join our DISCORD server", 300, ["discord", "join our"]),
        ("visit  mysite.COM\nnow", 800, [".com"]),
        ("visit mysite.com now", 801, []),  # a weak term on a tall unit is story art, not a notice
        ("Will you join us tonight?", 300, []),  # a paired term alone is dialogue
        ("Translator: A  Clean: B", 300, ["translat*", "clean*"]),
        ("Translator: A, Head of Localization: B", 300, []),  # an official credit: suppress cancels every hit
    ],
)
def test_keyword_hits_follow_the_weak_paired_and_suppress_rules(text, height, hits):
    assert ocr.text_hits(text, height, words()) == hits, "the keyword rules decide which terms count"


@budget(load="pure")
@pytest.mark.parametrize(
    ("text", "height", "hits"),
    [
        ("discord.gg/abc", 300, ["discord", "gg/"]),
        ("discord.gg/\nabc", 300, ["discord", "gg/"]),
        ("discord.gg/", 300, ["discord", "gg/"]),
        ("egg/milk", 300, []),
        ("discord에서", 300, ["discord"]),
        ("hello a.company there", 300, []),
        ("wait...com now", 300, []),
        ("read at sub.mysite.ink/ch1", 800, [".ink"]),
        ("MANHUAGOLD.TOP", 800, [".top"]),
        ("MANHUAGOLD.TOP", 801, []),
        ("1STKISSMANGA.ME", 800, [".me"]),
        ("mangasite.xyz", 800, [".xyz"]),
        ("NEXT CHAPTER PREVIEW", 1400, ["next chapter preview"]),
        ("AsuraScans", 800, ["*scans"]),
        ("scanstation", 800, []),
        ("Scanlation by Cleaner Bob", 300, ["scanlat*", "clean*"]),
        ("Come join us and support us", 300, []),
        ("Scanlation team, join us", 300, ["scanlat*", "join us"]),
        ("#efastest releases", 300, ["*fastest"]),
        ("We are recruiting", 1400, ["recruit*"]),
        ("Cleaner wanted", 300, ["clean*"]),
        ("Upload schedule", 300, ["upload*"]),
        ("불법 복제를 금합니다", 1400, ["금합니다", "복제"]),
        ("저작권법에 의해 보호를 받는 저작물이므로 무단 전재를 금합니다", 1400, ["저작권", "무단", "금합니다"]),
        ("Support the team on Patreon", 300, ["support the team", "patreon"]),
        ("Published by Yen Press discord.gg/abc", 300, []),
        ("다음 화에 계속 discord.gg/abc", 300, []),
    ],
    ids=[
        "gg-slash-path",
        "gg-slash-newline",
        "gg-slash-trailing",
        "egg-slash-no-hit",
        "ascii-beside-hangul",
        "tld-mid-word-no-hit",
        "bare-dots-tld-no-hit",
        "ink-domain-weak",
        "top-domain-weak",
        "top-domain-tall-no-hit",
        "me-domain-weak",
        "xyz-domain-weak",
        "next-chapter-preview-tall",
        "suffix-scans-compound",
        "suffix-scans-mid-word-no-hit",
        "prefix-stems-match-inflections",
        "paired-only-dialogue-no-hit",
        "paired-beside-unpaired-hits",
        "fastest-ocr-prefix-hits",
        "recruit-counts-alone",
        "clean-counts-alone",
        "upload-prefix-hits",
        "korean-copy-ban-hits",
        "korean-copyright-notice-hits",
        "support-the-team-hits",
        "yen-press-suppress",
        "korean-end-card-suppress",
    ],
)
def test_boundary_matching_handles_stems_domains_gg_and_cjk(text, height, hits):
    """Boundary-aware matching rejects mid-word/bad-TLD false positives and keeps stems, domains, gg/ and CJK."""
    assert ocr.text_hits(text, height, words()) == hits, "boundary-aware matching applies to keywords and suppress"


@budget(load="pure")
def test_text_skips_ultra_thin_sliver_and_pads_thin_strip_for_det(monkeypatch, tmp_path):
    """Slivers under MIN_OCR_PX return '' without calling RapidOCR; thin strips pad vertically to MIN_DET_PX."""
    seen: list[tuple[int, int, tuple[int, int, int]]] = []

    def record(arr):
        seen.append((int(arr.shape[0]), int(arr.shape[1]), (int(arr[0, 0, 0]), int(arr[0, 0, 1]), int(arr[0, 0, 2]))))
        return ["READ ME"]

    fresh_engines(monkeypatch, record)
    assert ocr.text(Image.new("RGB", (1000, 14), (20, 30, 40)), "cpu", tmp_path) == "", (
        "14 px sliver skipped without OCR"
    )
    assert seen == []

    assert ocr.text(Image.new("RGB", (1000, 15), (20, 30, 40)), "cpu", tmp_path) == "READ ME"
    assert seen == [(ocr.MIN_DET_PX, ocr.WIDTH, (20, 30, 40))], "thin strip padded to MIN_DET_PX with border median"


@budget(load="pure")
def test_lines_skips_ultra_thin_sliver_and_subtracts_top_pad(monkeypatch):
    """ocr.lines skips < MIN_OCR_PX slivers, maps padded boxes back to source rows, and drops padding-only boxes."""
    seen: list[tuple[int, int]] = []
    # For a 750x10 image scaled to LINE_WIDTH=1500 -> 1500x20, top_pad = (128 - 20) // 2 = 54, ratio = 0.5.
    top_pad = (ocr.MIN_DET_PX - 20) // 2

    def fake_line_reader(arr):
        seen.append((int(arr.shape[0]), int(arr.shape[1])))
        return [
            (0, 10, "IN_TOP_PAD"),
            (top_pad + 4, top_pad + 16, "REAL_LINE"),
            (ocr.MIN_DET_PX - 5, ocr.MIN_DET_PX, "IN_BOT_PAD"),
        ]

    monkeypatch.setattr(ocr, "_line_engines", {})
    monkeypatch.setattr(ocr, "_new_line_reader", lambda _device: fake_line_reader)
    assert ocr.lines(Image.new("RGB", (1500, 4)), "cpu") == [], "4 px sliver skipped without line OCR"
    assert seen == []

    got = ocr.lines(Image.new("RGB", (750, 10)), "cpu")
    assert seen == [(ocr.MIN_DET_PX, ocr.LINE_WIDTH)]
    assert got == [(2, 8, "REAL_LINE")], "padded coordinates map back to source rows and drop padding-only boxes"


@budget(load="pure")
def test_text_strips_nul_bytes_from_reader_output(monkeypatch, tmp_path):
    """RapidOCR NUL bytes are stripped on read so scans never fail PostgreSQL storage."""
    fresh_engines(monkeypatch, lambda _arr: ["CREDITS\x00", "LINE\x002"])
    assert ocr.text(Image.new("RGB", (10, 10)), "cpu", tmp_path) == "CREDITS\nLINE2", (
        "NUL bytes are removed from OCR text"
    )


@budget(load="pure")
@pytest.mark.parametrize(
    ("field", "bad"),
    [
        ("keywords", [""]),
        ("keywords", ["   "]),
        ("keywords", ["*"]),
        ("keywords", ["**"]),
        ("keywords", ["scan*lat"]),
        ("keywords", ["."]),
        ("keywords", ["..com"]),
        ("keywords", [".com!"]),
        ("weak", [""]),
        ("weak", ["a*b"]),
        ("paired", [""]),
        ("paired", ["a*b"]),
        ("suppress", [""]),
        ("suppress", ["*"]),
        ("suppress", ["a*b"]),
    ],
    ids=[
        "kw-empty",
        "kw-space",
        "kw-star",
        "kw-double-star",
        "kw-interior-star",
        "kw-bare-dot",
        "kw-double-dot",
        "kw-non-alnum-tld",
        "weak-empty",
        "weak-interior-star",
        "paired-empty",
        "paired-interior-star",
        "sup-empty",
        "sup-star",
        "sup-interior-star",
    ],
)
def test_word_list_problem_refuses_malformed_terms_across_all_lists(field, bad):
    """Empty, star-only, interior-star and malformed TLD terms are refused in every word list."""
    cfg_words: ocr.WordLists = {
        "keywords": bad if field in ("keywords", "weak", "paired") else [],
        "weak": bad if field == "weak" else [],
        "paired": bad if field == "paired" else [],
        "suppress": bad if field == "suppress" else [],
    }
    problem = ocr.word_list_problem(cfg_words)
    assert problem is not None, f"{field}={bad!r} must be refused"
    assert f"junk.{field} malformed terms" in problem, problem


@budget(load="pure")
def test_word_list_problem_accepts_empty_lists():
    """Empty word lists stay valid when OCR matching is disabled."""
    assert ocr.word_list_problem({"keywords": [], "weak": [], "paired": [], "suppress": []}) is None, "empty is valid"


@budget()
def test_weak_and_paired_terms_must_be_keywords():
    with pytest.raises(ValueError, match=r"junk\.paired"):
        ocr.text_hits("x", 10, {**words(), "paired": ["nonsense"]})


@budget()
def test_tall_units_are_read_in_overlapping_tiles():
    parts = ocr.tiles(Image.new("RGB", (1000, 4000)))
    tops = [0, ocr.TILE_PX - ocr.TILE_OVERLAP, 2 * (ocr.TILE_PX - ocr.TILE_OVERLAP)]
    assert [p.height for p in parts] == [ocr.TILE_PX, ocr.TILE_PX, 4000 - tops[2]], "tiles overlap and end at the end"


@pytest.mark.real_ocr
@budget(load="db", seconds=20.0)
def test_cpu_ocr_reads_a_rendered_notice():
    # tall enough: the engine enlarges a side under 736 px (the read is 1000 wide): 4 times the pixels for a flat band
    im = Image.new("RGB", (1200, 900), "white")
    ImageDraw.Draw(im).text((40, 60), "JOIN OUR DISCORD", fill="black", font=ImageFont.load_default(size=80))
    assert "discord" in ocr.normalize(ocr.text(im, "cpu", ocr.MODELS_DIR)), "RapidOCR on cpu reads plain printed text"


@budget()
def test_ocr_device_check_names_an_unknown_device(tmp_path):
    assert "not one of" in problem_text(ocr.provider_problem("tpu", tmp_path)), "an unknown device is a problem"


@budget(seconds=5.0)
def test_ocr_device_check_passes_on_cpu():
    assert ocr.provider_problem("cpu", ocr.MODELS_DIR) is None, "the CPU provider always loads"


def _stub_medium_models(model_dir: Path) -> Path:
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / ocr.DET_MEDIUM_NAME).write_bytes(b"det")
    (model_dir / ocr.REC_MEDIUM_NAME).write_bytes(b"rec")
    return model_dir


@budget(seconds=5.0)
def test_ocr_device_check_fails_when_the_session_falls_back(monkeypatch, tmp_path):
    class FellBack:
        def __init__(self, *args, **kwargs):
            pass

        def get_providers(self):
            return ["CPUExecutionProvider"]

    monkeypatch.setattr(onnxruntime, "InferenceSession", FellBack)
    monkeypatch.setattr(onnxruntime, "preload_dlls", lambda: None, raising=False)
    problem = ocr.provider_problem("cuda", _stub_medium_models(tmp_path))
    assert "not CUDAExecutionProvider" in problem_text(problem), "a session that fell back to CPU fails the check"


@budget(seconds=5.0)
def test_ocr_device_check_session_sets_both_thread_counts(monkeypatch, tmp_path):
    seen = []

    class Recorded:
        def __init__(self, _model, sess_options=None, **_kwargs):
            seen.append(sess_options)

        def get_providers(self):
            return ["CPUExecutionProvider"]

    monkeypatch.setattr(onnxruntime, "InferenceSession", Recorded)
    assert ocr.provider_problem("cpu", _stub_medium_models(tmp_path)) is None, (
        "the recorded session ran on the CPU provider"
    )
    (options,) = seen
    threads = (options.intra_op_num_threads, options.inter_op_num_threads)
    assert threads == (1, 1), "explicit thread counts of 1: no affinity error per session in an LXC"


@budget()
def test_process_runs_the_ocr_device_check():
    assert preflight.OCR_DEVICE in cli.COMMANDS["process"].checks, "process checks its OCR device"
    assert preflight.OCR_DEVICE not in cli.COMMANDS["intake"].checks, "intake runs no OCR"


def numbered(n):
    """Return n images whose height is their index + 1, so a patched reader knows which it reads."""
    return [Image.new("RGB", (10, i + 1)) for i in range(n)]


def fresh_engines(monkeypatch, reader, ko_reader=None):
    """Start the process's engines anew; every engine made reads with `reader`. Returns the list of devices made."""
    made = []

    def new_reader(device, _model_dir):
        made.append(device)
        return lambda arr: [((0, 0, 1, 1), line) for line in reader(arr)]

    ko = ko_reader if ko_reader is not None else (lambda _arr: [])
    monkeypatch.setattr(ocr, "_engines", {})
    monkeypatch.setattr(ocr, "_new_reader", new_reader)
    monkeypatch.setattr(ocr, "_line_engines", {})
    monkeypatch.setattr(ocr, "_new_line_reader", lambda _device: ko)
    return made


@budget()
def test_texts_come_back_in_input_order_when_reads_finish_out_of_order(monkeypatch, tmp_path):
    def slow_first(im, _device, _model_dir):
        time.sleep(0.01 * (5 - im.height))  # the first image's read ends last
        return f"unit {im.height}"

    monkeypatch.setattr(ocr, "text", slow_first)
    assert ocr.texts(numbered(5), "cpu", 4, tmp_path) == [f"unit {i}" for i in range(1, 6)], (
        "texts follow the images' order"
    )


@budget()
def test_engines_are_made_once_per_process_up_to_the_most_workers_asked(monkeypatch, tmp_path):
    both = threading.Barrier(2, timeout=5)

    def read(_array):
        both.wait()  # passes only while 2 engines read at once
        return ["x"]

    made = fresh_engines(monkeypatch, read)
    assert ocr.texts(numbered(4), "cpu", 2, tmp_path) == ["x"] * 4
    assert made == ["cpu", "cpu"], "2 workers read on 2 engines at once"
    assert ocr.texts(numbered(4), "cpu", 2, tmp_path) == ["x"] * 4
    assert made == ["cpu", "cpu"], "a later call reuses the process's engines"


@budget()
def test_more_workers_make_more_engines_while_one_is_idle(monkeypatch, tmp_path):
    both = threading.Barrier(2, timeout=5)
    gate = []

    def read(_array):
        if gate:
            both.wait()  # passes only while 2 engines read at once
        return ["x"]

    class SlowQueue(queue.Queue):
        def get(self, *, block=True, timeout=None):
            if block:  # a slow waiting take: the old code checked the queue, left the lock and waited here
                time.sleep(0.1)
            return super().get(block=block, timeout=timeout)

    made = fresh_engines(monkeypatch, read)
    engines = {}
    monkeypatch.setattr(ocr, "_engines", engines)
    assert ocr.texts(numbered(1), "cpu", 1, tmp_path) == ["x"], "1 engine made and left idle"
    key = ("cpu", Path(os.path.normpath(tmp_path.absolute())))
    slow = SlowQueue()
    slow.put(engines[key].idle.get())
    engines[key].idle = slow
    gate.append(1)
    assert ocr.texts(numbered(2), "cpu", 2, tmp_path) == ["x"] * 2
    assert made == ["cpu", "cpu"], "the second engine is made beside the idle one"


@budget()
def test_an_interrupted_wait_cancels_the_reads_not_started(monkeypatch, tmp_path):
    read = []

    def slow(im, _device, _model_dir):
        read.append(im.height)
        time.sleep(0.02)
        return ""

    def interrupted(*_args, **_kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(ocr, "text", slow)
    monkeypatch.setattr(ocr, "wait", interrupted)
    with pytest.raises(KeyboardInterrupt):
        ocr.texts(numbered(20), "cpu", 1, tmp_path)
    assert len(read) < 20, f"reads not started are cancelled: {read}"


@budget()
def test_a_failed_read_returns_its_engine(monkeypatch, tmp_path):
    calls = []

    def read(_array):
        calls.append(1)
        if len(calls) == 1:
            msg = "out of memory"
            raise RuntimeError(msg)
        return ["x"]

    made = fresh_engines(monkeypatch, read)
    with pytest.raises(RuntimeError, match="out of memory"):
        ocr.text(Image.new("RGB", (10, 10)), "cpu", tmp_path)
    assert ocr.text(Image.new("RGB", (10, 10)), "cpu", tmp_path) == "x", "the engine is free again after a failed read"
    assert made == ["cpu"], "no engine is lost to a failed read"


@budget()
def test_a_failed_read_names_its_image_and_cancels_the_reads_not_started(monkeypatch, tmp_path):
    read = []

    def fail_second(im, _device, _model_dir):
        read.append(im.height)
        if im.height == 2:
            msg = "bad tile"
            raise RuntimeError(msg)
        time.sleep(0.05)
        return ""

    monkeypatch.setattr(ocr, "text", fail_second)
    with pytest.raises(ocr.OcrError, match="image 1 failed: RuntimeError: bad tile") as e:
        ocr.texts(numbered(20), "cpu", 2, tmp_path)
    assert e.value.index == 1, "the failed image's index"
    assert len(read) < 20, f"reads not started are cancelled: {read}"


@budget()
@pytest.mark.parametrize(("device", "workers"), [("cpu", 0), ("dml", 2)])
def test_texts_refuse_workers_below_1_and_above_1_on_dml(device, workers, tmp_path):
    with pytest.raises(ValueError, match="at least 1, and 1 on dml"):
        ocr.texts([], device, workers, tmp_path)


@budget(load="pure")
@pytest.mark.parametrize(
    ("primary", "korean", "want"),
    [
        ([], [(0, 10, "다음화에계속")], "다음화에계속"),
        (["()"], [(0, 10, "저작권법의 보호를 받는")], "저작권법의 보호를 받는"),
        (["今"], [(0, 10, "원작봄한방울")], "원작봄한방울"),
        (["PD 召"], [(0, 10, "담당PD김예지")], "담당PD김예지"),
        (["从且到", "ユ舎"], [(0, 10, "그림송범규")], "그림송범규"),
        (["習0|回ヒ"], [(0, 10, "캡쳐 이미지는")], "캡쳐 이미지는"),
        (["あ"], [(0, 10, "원작작화")], "원작작화"),
    ],
    ids=[
        "empty",
        "punctuation",
        "hanzi-only",
        "two-ascii-plus-hanzi",
        "one-katakana-yu",
        "one-katakana-hi",
        "one-hiragana",
    ],
)
def test_text_korean_fallback_triggers_on_empty_symbol_and_hanzi_only(monkeypatch, tmp_path, primary, korean, want):
    fresh_engines(monkeypatch, lambda _arr: list(primary), lambda _arr: list(korean))
    assert ocr.text(Image.new("RGB", (20, 20)), "cpu", tmp_path) == want, (
        "Korean fallback replaces trigger text with >= 2 Hangul"
    )


@budget(load="pure")
@pytest.mark.parametrize(
    "primary",
    [
        ["READ AT MANGASITE.COM"],
        ["abc123"],
        ["ノロマ魔法"],
        ["第3話 こんにちは"],
        ["アア"],
    ],
    ids=["english", "three-ascii-in-token", "katakana", "hiragana", "two-kana"],
)
def test_text_korean_fallback_skips_kana_and_ascii_words(monkeypatch, tmp_path, primary):
    ko_called = []
    fresh_engines(monkeypatch, lambda _arr: list(primary), lambda _arr: ko_called.append(1) or [(0, 10, "원작")])
    assert ocr.text(Image.new("RGB", (20, 20)), "cpu", tmp_path) == "\n".join(primary)
    assert ko_called == [], "Korean fallback must not run when primary has >= 2 Kana or 3 consecutive ASCII letters"


@budget(load="pure")
def test_text_korean_fallback_uses_line_width_only_for_thin_strips(monkeypatch, tmp_path):
    seen_shapes: list[tuple[int, int]] = []

    def ko_read(arr):
        seen_shapes.append((arr.shape[0], arr.shape[1]))
        return [(0, 10, "원작작화")]

    fresh_engines(monkeypatch, lambda _arr: [], ko_read)
    assert ocr.text(Image.new("RGB", (800, 38)), "cpu", tmp_path) == "원작작화"
    assert seen_shapes == [(ocr.MIN_DET_PX, ocr.LINE_WIDTH)], "thin strips re-scale to LINE_WIDTH for Korean OCR"

    seen_shapes.clear()
    assert ocr.text(Image.new("RGB", (800, 300)), "cpu", tmp_path) == "원작작화"
    assert seen_shapes == [(375, ocr.WIDTH)], "taller strips reuse WIDTH tiles for Korean OCR"


@budget(load="pure")
@pytest.mark.parametrize(
    ("primary", "korean", "want"),
    [
        (["原著/史上最帅作者"], [(0, 10, "/")], "原著/史上最帅作者"),
        (["校居"], [(0, 10, "연")], "校居"),
        ([], [(0, 10, "육")], ""),
        ([], [], ""),
    ],
    ids=["chinese-zero-hangul", "hanzi-one-hangul", "empty-one-hangul", "empty-empty"],
)
def test_text_korean_fallback_keeps_primary_below_two_hangul(monkeypatch, tmp_path, primary, korean, want):
    fresh_engines(monkeypatch, lambda _arr: list(primary), lambda _arr: list(korean))
    assert ocr.text(Image.new("RGB", (20, 20)), "cpu", tmp_path) == want, (
        "fallback requires at least KOREAN_MIN_HANGUL syllables"
    )


@budget(load="pure")
def test_text_korean_fallback_strips_nul_and_returns_engine_on_error(monkeypatch, tmp_path):
    calls = []

    def flaky_ko(_arr):
        calls.append(1)
        if len(calls) == 1:
            msg = "ko boom"
            raise RuntimeError(msg)
        return [(0, 10, "원작\x00작화")]

    ko_made = []
    fresh_engines(monkeypatch, lambda _arr: [])
    monkeypatch.setattr(ocr, "_new_line_reader", lambda dev: ko_made.append(dev) or flaky_ko)
    with pytest.raises(RuntimeError, match="ko boom"):
        ocr.text(Image.new("RGB", (20, 20)), "cpu", tmp_path)
    assert ocr.text(Image.new("RGB", (20, 20)), "cpu", tmp_path) == "원작작화", (
        "NUL stripped and Korean engine returned after error"
    )
    assert ko_made == ["cpu"], "no Korean engine leaked on error"


@budget()
def test_texts_scales_korean_engine_pool_to_workers(monkeypatch, tmp_path):
    both = threading.Barrier(2, timeout=5)
    ko_made = []

    def ko_read(_arr):
        both.wait()
        return [(0, 10, "원작작화")]

    fresh_engines(monkeypatch, lambda _arr: [])
    monkeypatch.setattr(ocr, "_new_line_reader", lambda dev: ko_made.append(dev) or ko_read)
    assert ocr.texts(numbered(4), "cpu", 2, tmp_path) == ["원작작화"] * 4
    assert ko_made == ["cpu", "cpu"], "2 workers run Korean fallback on 2 engines concurrently"


@budget(load="pure")
def test_provider_problem_reports_missing_korean_model(monkeypatch, tmp_path):
    missing = tmp_path / "missing_korean.onnx"
    monkeypatch.setattr(ocr, "KOREAN_MODEL", missing)
    assert "OCR Korean model missing" in problem_text(ocr.provider_problem("cpu", _stub_medium_models(tmp_path)))


@budget(load="pure")
def test_provider_problem_reports_missing_medium_models(tmp_path):
    det_only = tmp_path / "det_only"
    det_only.mkdir()
    (det_only / ocr.DET_MEDIUM_NAME).write_bytes(b"det")
    assert "OCR rec model missing" in problem_text(ocr.provider_problem("cpu", det_only))
    empty = tmp_path / "empty"
    empty.mkdir()
    assert "OCR det model missing" in problem_text(ocr.provider_problem("cpu", empty))


@budget(load="pure")
def test_make_reader_fails_fast_when_model_missing(tmp_path):
    with pytest.raises(FileNotFoundError, match="fetch_ocr_models"):
        ocr.make_reader("cpu", det_model=tmp_path / "det.onnx", rec_model=tmp_path / "rec.onnx")


@budget(load="pure")
def test_text_with_reader_shares_fallback_pipeline(monkeypatch):
    fresh_engines(monkeypatch, lambda _arr: ["unused"], lambda _arr: [(0, 10, "원작작화")])
    assert ocr.text_with_reader(Image.new("RGB", (20, 20)), "cpu", lambda _chunks: []) == "원작작화"


@budget(load="pure")
def test_text_releases_primary_engine_before_korean_fallback(monkeypatch, tmp_path):
    key = ("cpu", Path(os.path.normpath(tmp_path.absolute())))
    idle_during_ko: list[int] = []

    engines = {}

    def ko_read(_arr):
        idle_during_ko.append(engines[key].idle.qsize())
        return [(0, 10, "원작작화")]

    fresh_engines(monkeypatch, lambda _arr: [], ko_read)
    monkeypatch.setattr(ocr, "_engines", engines)
    assert ocr.text(Image.new("RGB", (20, 20)), "cpu", tmp_path) == "원작작화"
    assert idle_during_ko == [1], "primary engine returned before Korean fallback acquires its engine"


@budget(load="pure")
def test_primary_lines_skips_slivers(monkeypatch, tmp_path):
    called = []
    fresh_engines(monkeypatch, lambda _arr: called.append(1) or ["ignored"])
    assert ocr.primary_lines(Image.new("RGB", (1000, ocr.MIN_OCR_PX - 1)), "cpu", tmp_path) == []
    assert called == [], "slivers below MIN_OCR_PX must skip OCR"


@budget(load="pure")
def test_primary_lines_projects_padded_and_tiled_rows_and_strips_nul(monkeypatch, tmp_path):
    # Thin image (1000x50): padded to 128 -> top_pad = (128 - 50) // 2 = 39.
    thin_im = Image.new("RGB", (1000, 50))
    engines = {}
    monkeypatch.setattr(ocr, "_engines", engines)
    monkeypatch.setattr(ocr, "_new_reader", lambda _d, _m: lambda _arr: [((0, 49, 1000, 69), "TOP\x00")])
    monkeypatch.setattr(ocr, "_line_engines", {})
    monkeypatch.setattr(ocr, "_new_line_reader", lambda _d: lambda _arr: [])
    got_thin = ocr.primary_lines(thin_im, "cpu", tmp_path)
    assert got_thin == [(10, 30, "TOP")], "padded box rows must subtract top_pad and strip NUL"

    # Tall image scaled 2x (50x100 -> 100x200, ratio = 0.5) with small patched TILE_PX/TILE_OVERLAP.
    orig_scale = ocr.scale
    monkeypatch.setattr(ocr, "scale", lambda im, _width=100: orig_scale(im, 100))
    monkeypatch.setattr(ocr, "TILE_PX", 140)
    monkeypatch.setattr(ocr, "TILE_OVERLAP", 20)
    tall_im = Image.new("RGB", (50, 100))
    seen_tiles = 0

    def tile_reader(_arr):
        nonlocal seen_tiles
        seen_tiles += 1
        return [((0, 10, 100, 30), "T1")] if seen_tiles == 1 else [((0, 20, 100, 40), "T2")]

    monkeypatch.setattr(ocr, "_engines", {})
    monkeypatch.setattr(ocr, "_new_reader", lambda _d, _m: tile_reader)
    got_tall = ocr.primary_lines(tall_im, "cpu", tmp_path)
    stride = 140 - 20
    assert got_tall == [(5, 15, "T1"), (round((stride + 20) * 0.5), round((stride + 40) * 0.5), "T2")]


@budget(load="pure")
def test_primary_lines_reuses_pool_and_releases_before_korean_fallback(monkeypatch, tmp_path):
    key = ("cpu", Path(os.path.normpath(tmp_path.absolute())))
    idle_during_ko: list[int] = []
    made = []

    def new_reader(device, _model_dir):
        made.append(device)
        return lambda _arr: [((0, 0, 1000, 10), "")]

    engines = {}
    monkeypatch.setattr(ocr, "_engines", engines)
    monkeypatch.setattr(ocr, "_new_reader", new_reader)
    monkeypatch.setattr(ocr, "_line_engines", {})

    im = Image.new("RGB", (1000, 200))
    # `ocr.lines` scales 1000x200 up to LINE_WIDTH=1500 (1500x300), so (15, 30) projects back to (10, 20).
    ko_read_rows = []

    def ko_read_scaled(_arr):
        ko_read_rows.append(1)
        idle_during_ko.append(engines[key].idle.qsize())
        return [(15, 30, "원작작화")]

    monkeypatch.setattr(ocr, "_new_line_reader", lambda _d: ko_read_scaled)
    assert ocr.primary_lines(im, "cpu", tmp_path) == [(10, 20, "원작작화")]
    assert ko_read_rows == [1]
    assert idle_during_ko == [1], "primary engine must be released before Korean fallback runs"
    assert ocr.text(im, "cpu", tmp_path) == "원작작화"
    assert made == ["cpu"], "ocr.text and ocr.primary_lines share the same _engines pool"


@pytest.mark.parametrize(
    ("text", "height", "expected"),
    [
        ("All positions are paid!", 1200, "all positions are paid"),
        ("Check out our other amazing series", 1200, "check out our other amazing"),
        ("Please read at our site", 1200, "please read at"),
        ("Please read this series here", 1200, "please read this series"),
        ("Your best library for manga", 1200, "your best library"),
        ("Best place to find new chapters", 1200, "best place to find"),
        ("Always follow us for news", 1200, "always follow us"),
        ("For the latest chapters visit", 1200, "for the latest chapters"),
        ("Visit our website today", 1200, "visit our website"),
        ("Support our work if you enjoy", 1200, "support our work"),
        ("We are hiring editors", 1200, "we are hiring"),
    ],
)
@budget(load="pure")
def test_glued_card_keywords_hit_as_strong_terms(text, height, expected):
    """All 11 glued-card recruitment/promo phrases hit as strong keywords above MAX_WEAK_PX."""
    assert ocr.text_hits(text, height, words()) == [expected], "glued-card phrase must hit above MAX_WEAK_PX"


@pytest.mark.real_ocr
@budget(load="fs", seconds=30.0)
def test_cpu_ocr_reads_korean_credit_card():
    """Real CPU OCR falls back to the vendored Korean model on the pure-Korean top block of DC_CARD."""
    card = JUNK_FIX / "s5_2_real_head_c0003" / "strip.png"
    with Image.open(card) as im:
        crop = im.crop((0, 0, im.width, 320))
        got = ocr.text(crop, "cpu", ocr.MODELS_DIR)
    assert "총괄" in got, f"expected Korean staff credit role 총괄, got {got!r}"
    assert "유통" in got, f"expected Korean staff credit role 유통, got {got!r}"
