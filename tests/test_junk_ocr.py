"""OCR of strip units and the keyword test (SPEC "Junk decisions", candidates; "Preflight", OCR device)."""

import queue
import threading
import time
from pathlib import Path

import onnxruntime
import pytest
from PIL import Image, ImageDraw, ImageFont

from manga_pipeline import cli, images, preflight, strip
from manga_pipeline.junk import ocr
from manga_pipeline.junk import strip_units as su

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
def test_text_skips_ultra_thin_sliver_and_pads_thin_strip_for_det(monkeypatch):
    """Slivers under MIN_OCR_PX return '' without calling RapidOCR; thin strips pad vertically to MIN_DET_PX."""
    seen: list[tuple[int, int, tuple[int, int, int]]] = []

    def record(arr):
        seen.append((int(arr.shape[0]), int(arr.shape[1]), (int(arr[0, 0, 0]), int(arr[0, 0, 1]), int(arr[0, 0, 2]))))
        return ["READ ME"]

    fresh_engines(monkeypatch, record)
    assert ocr.text(Image.new("RGB", (800, 2), (20, 30, 40)), "cpu") == "", "2 px sliver skipped without OCR"
    assert seen == []

    assert ocr.text(Image.new("RGB", (1000, 22), (20, 30, 40)), "cpu") == "READ ME"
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
def test_text_strips_nul_bytes_from_reader_output(monkeypatch):
    """RapidOCR NUL bytes are stripped on read so scans never fail PostgreSQL storage."""
    fresh_engines(monkeypatch, lambda _arr: ["CREDITS\x00", "LINE\x002"])
    assert ocr.text(Image.new("RGB", (10, 10)), "cpu") == "CREDITS\nLINE2", "NUL bytes are removed from OCR text"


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


@budget(load="db", seconds=20.0)
def test_cpu_ocr_reads_a_rendered_notice():
    im = Image.new("RGB", (1200, 220), "white")
    ImageDraw.Draw(im).text((40, 60), "JOIN OUR DISCORD", fill="black", font=ImageFont.load_default(size=80))
    assert "discord" in ocr.normalize(ocr.text(im, "cpu")), "RapidOCR on cpu reads plain printed text"


@budget()
def test_ocr_device_check_names_an_unknown_device():
    assert "not one of" in problem_text(ocr.provider_problem("tpu")), "an unknown device is a problem"


@budget(seconds=5.0)
def test_ocr_device_check_passes_on_cpu():
    assert ocr.provider_problem("cpu") is None, "the CPU provider always loads"


@budget(seconds=5.0)
def test_ocr_device_check_fails_when_the_session_falls_back(monkeypatch):
    class FellBack:
        def __init__(self, *args, **kwargs):
            pass

        def get_providers(self):
            return ["CPUExecutionProvider"]

    monkeypatch.setattr(onnxruntime, "InferenceSession", FellBack)
    monkeypatch.setattr(onnxruntime, "preload_dlls", lambda: None, raising=False)
    problem = ocr.provider_problem("cuda")
    assert "not CUDAExecutionProvider" in problem_text(problem), "a session that fell back to CPU fails the check"


@budget(seconds=5.0)
def test_ocr_device_check_session_sets_both_thread_counts(monkeypatch):
    seen = []

    class Recorded:
        def __init__(self, _model, sess_options=None, **_kwargs):
            seen.append(sess_options)

        def get_providers(self):
            return ["CPUExecutionProvider"]

    monkeypatch.setattr(onnxruntime, "InferenceSession", Recorded)
    assert ocr.provider_problem("cpu") is None, "the recorded session ran on the CPU provider"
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

    def new_reader(device):
        made.append(device)
        return reader

    ko = ko_reader if ko_reader is not None else (lambda _arr: [])
    monkeypatch.setattr(ocr, "_engines", {})
    monkeypatch.setattr(ocr, "_new_reader", new_reader)
    monkeypatch.setattr(ocr, "_line_engines", {})
    monkeypatch.setattr(ocr, "_new_line_reader", lambda _device: ko)
    return made


@budget(load="fs", seconds=30.0)
@pytest.mark.parametrize("chapter", ["s5_5_bring_the_love_c0095", "s5_2_i_stole_c0006"])
def test_pooled_reads_of_a_real_strip_equal_serial_reads(chapter):
    """A guard, not a red test: units read 4 at once get the text 1 engine reads, on the real cpu engine."""
    path = JUNK_FIX / chapter / "strip.png"
    st = strip.make_strip([path], [images.page_size(path)], [strip.page_rows(images.open_image(path)[0])])
    serial = su.scan(st, lambda ims: ocr.texts(ims, "cpu", 1))
    pooled = su.scan(st, lambda ims: ocr.texts(ims, "cpu", 4))
    assert sum("text" in u for b in serial["blocks"] for u in [b, *b["joins"]]) > 1, "several units are read"
    assert pooled == serial, "the pool reads each unit's text as 1 engine does"


@budget()
def test_texts_come_back_in_input_order_when_reads_finish_out_of_order(monkeypatch):
    def slow_first(im, _device):
        time.sleep(0.01 * (5 - im.height))  # the first image's read ends last
        return f"unit {im.height}"

    monkeypatch.setattr(ocr, "text", slow_first)
    assert ocr.texts(numbered(5), "cpu", 4) == [f"unit {i}" for i in range(1, 6)], "texts follow the images' order"


@budget()
def test_engines_are_made_once_per_process_up_to_the_most_workers_asked(monkeypatch):
    both = threading.Barrier(2, timeout=5)

    def read(_array):
        both.wait()  # passes only while 2 engines read at once
        return ["x"]

    made = fresh_engines(monkeypatch, read)
    assert ocr.texts(numbered(4), "cpu", 2) == ["x"] * 4
    assert made == ["cpu", "cpu"], "2 workers read on 2 engines at once"
    assert ocr.texts(numbered(4), "cpu", 2) == ["x"] * 4
    assert made == ["cpu", "cpu"], "a later call reuses the process's engines"


@budget()
def test_more_workers_make_more_engines_while_one_is_idle(monkeypatch):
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
    assert ocr.texts(numbered(1), "cpu", 1) == ["x"], "1 engine made and left idle"
    slow = SlowQueue()
    slow.put(engines["cpu"].idle.get())
    engines["cpu"].idle = slow
    gate.append(1)
    assert ocr.texts(numbered(2), "cpu", 2) == ["x"] * 2
    assert made == ["cpu", "cpu"], "the second engine is made beside the idle one"


@budget()
def test_an_interrupted_wait_cancels_the_reads_not_started(monkeypatch):
    read = []

    def slow(im, _device):
        read.append(im.height)
        time.sleep(0.02)
        return ""

    def interrupted(*_args, **_kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(ocr, "text", slow)
    monkeypatch.setattr(ocr, "wait", interrupted)
    with pytest.raises(KeyboardInterrupt):
        ocr.texts(numbered(20), "cpu", 1)
    assert len(read) < 20, f"reads not started are cancelled: {read}"


@budget()
def test_a_failed_read_returns_its_engine(monkeypatch):
    calls = []

    def read(_array):
        calls.append(1)
        if len(calls) == 1:
            msg = "out of memory"
            raise RuntimeError(msg)
        return ["x"]

    made = fresh_engines(monkeypatch, read)
    with pytest.raises(RuntimeError, match="out of memory"):
        ocr.text(Image.new("RGB", (10, 10)), "cpu")
    assert ocr.text(Image.new("RGB", (10, 10)), "cpu") == "x", "the engine is free again after a failed read"
    assert made == ["cpu"], "no engine is lost to a failed read"


@budget()
def test_a_failed_read_names_its_image_and_cancels_the_reads_not_started(monkeypatch):
    read = []

    def fail_second(im, _device):
        read.append(im.height)
        if im.height == 2:
            msg = "bad tile"
            raise RuntimeError(msg)
        time.sleep(0.05)
        return ""

    monkeypatch.setattr(ocr, "text", fail_second)
    with pytest.raises(ocr.OcrError, match="image 1 failed: RuntimeError: bad tile") as e:
        ocr.texts(numbered(20), "cpu", 2)
    assert e.value.index == 1, "the failed image's index"
    assert len(read) < 20, f"reads not started are cancelled: {read}"


@budget()
@pytest.mark.parametrize(("device", "workers"), [("cpu", 0), ("dml", 2)])
def test_texts_refuse_workers_below_1_and_above_1_on_dml(device, workers):
    with pytest.raises(ValueError, match="at least 1, and 1 on dml"):
        ocr.texts([], device, workers)


@budget(load="fs")
def test_a_failed_read_fails_the_strip_scan_naming_the_units_rows():
    path = JUNK_FIX / "s5_2_i_stole_c0006" / "strip.png"
    st = strip.make_strip([path], [images.page_size(path)], [strip.page_rows(images.open_image(path)[0])])
    last = su.scan(st)["blocks"][-1]  # a block is read after its joins: the last image read is the last block

    def fail_last(ims):
        msg = "bad tile"
        raise ocr.OcrError(len(ims) - 1, RuntimeError(msg))

    with pytest.raises(RuntimeError, match=f"strip rows {last['start']}-{last['end']} failed: RuntimeError: bad tile"):
        su.scan(st, fail_last)


@budget(load="pure")
@pytest.mark.parametrize(
    ("primary", "korean", "want"),
    [
        ([], [(0, 10, "다음화에계속")], "다음화에계속"),
        (["()"], [(0, 10, "저작권법의 보호를 받는")], "저작권법의 보호를 받는"),
        (["今"], [(0, 10, "원작봄한방울")], "원작봄한방울"),
        (["PD 召"], [(0, 10, "담당PD김예지")], "담당PD김예지"),
    ],
    ids=["empty", "punctuation", "hanzi-only", "two-ascii-plus-hanzi"],
)
def test_text_korean_fallback_triggers_on_empty_symbol_and_hanzi_only(monkeypatch, primary, korean, want):
    fresh_engines(monkeypatch, lambda _arr: list(primary), lambda _arr: list(korean))
    assert ocr.text(Image.new("RGB", (20, 20)), "cpu") == want, "Korean fallback replaces trigger text with >= 2 Hangul"


@budget(load="pure")
@pytest.mark.parametrize(
    "primary",
    [
        ["READ AT MANGASITE.COM"],
        ["abc123"],
        ["ノロマ魔法"],
        ["第3話 こんにちは"],
    ],
    ids=["english", "three-ascii-in-token", "katakana", "hiragana"],
)
def test_text_korean_fallback_skips_kana_and_ascii_words(monkeypatch, primary):
    ko_called = []
    fresh_engines(monkeypatch, lambda _arr: list(primary), lambda _arr: ko_called.append(1) or [(0, 10, "원작")])
    assert ocr.text(Image.new("RGB", (20, 20)), "cpu") == "\n".join(primary)
    assert ko_called == [], "Korean fallback must not run when primary has Kana or 3 consecutive ASCII letters"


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
def test_text_korean_fallback_keeps_primary_below_two_hangul(monkeypatch, primary, korean, want):
    fresh_engines(monkeypatch, lambda _arr: list(primary), lambda _arr: list(korean))
    assert ocr.text(Image.new("RGB", (20, 20)), "cpu") == want, "fallback requires at least KOREAN_MIN_HANGUL syllables"


@budget(load="pure")
def test_text_korean_fallback_strips_nul_and_returns_engine_on_error(monkeypatch):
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
        ocr.text(Image.new("RGB", (20, 20)), "cpu")
    assert ocr.text(Image.new("RGB", (20, 20)), "cpu") == "원작작화", (
        "NUL stripped and Korean engine returned after error"
    )
    assert ko_made == ["cpu"], "no Korean engine leaked on error"


@budget()
def test_texts_scales_korean_engine_pool_to_workers(monkeypatch):
    both = threading.Barrier(2, timeout=5)
    ko_made = []

    def ko_read(_arr):
        both.wait()
        return [(0, 10, "원작작화")]

    fresh_engines(monkeypatch, lambda _arr: [])
    monkeypatch.setattr(ocr, "_new_line_reader", lambda dev: ko_made.append(dev) or ko_read)
    assert ocr.texts(numbered(4), "cpu", 2) == ["원작작화"] * 4
    assert ko_made == ["cpu", "cpu"], "2 workers run Korean fallback on 2 engines concurrently"


@budget(load="pure")
def test_provider_problem_reports_missing_korean_model(monkeypatch, tmp_path):
    missing = tmp_path / "missing_korean.onnx"
    monkeypatch.setattr(ocr, "KOREAN_MODEL", missing)
    assert "OCR Korean model missing" in problem_text(ocr.provider_problem("cpu"))


@budget(load="fs", seconds=30.0)
def test_cpu_ocr_reads_korean_credit_card():
    """Real CPU OCR falls back to the vendored Korean model on the pure-Korean top block of DC_CARD."""
    card = JUNK_FIX / "s5_2_real_head_c0003" / "strip.png"
    with Image.open(card) as im:
        crop = im.crop((0, 0, im.width, 320))
        got = ocr.text(crop, "cpu")
    assert "총괄" in got, f"expected Korean staff credit role 총괄, got {got!r}"
    assert "유통" in got, f"expected Korean staff credit role 유통, got {got!r}"
