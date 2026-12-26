"""Official staff-credit lines (SPEC "Junk decisions", decision commands: `junk cut` credit rows)."""

from pathlib import Path

import pytest
from PIL import Image

from manga_pipeline.junk import ocr, staff_credits

from tests.timing import budget

DC_CARD = Path(__file__).parent / "fixtures_pages" / "junk" / "s5_2_real_head_c0003" / "strip.png"


@budget()
@pytest.mark.parametrize(
    ("line", "want"),
    [
        ("연출 도움.ASSAM", ["연출"]),
        ("원작해강", ["원작"]),  # the OCR often drops the separator
        ("작화. 푸른칸나", ["작화"]),
        ("PD.이소연", ["PD"]),
        ("pd. 박수정", ["PD"]),
        ("선화도움밥풀/채색도움트밍", ["선화", "채색"]),
        ("기획·제작·발행 디앤씨미디어", ["기획", "제작", "발행"]),
        ("[작화] 김철수", ["작화"]),
        ("• 채색 도움 A", ["채색"]),
        ("글/그림 홍길동", ["글", "그림"]),
        ("그림. 김철수", ["그림"]),
        ("그림자가 길다", []),  # 그림자 (shadow) is no role
        ("글자", []),
        ("PDF version", []),
        ("발행한 것으로 저작권법의 보호를 받는저작물입니다", []),  # D&C's notice opens with 발행
        ("본서의 내용을 무단전재 및 무단 복제하는 것을금합니다.", []),
        ("이소연", []),  # a name-only continuation line
        ("thank you for watching!", []),
    ],
)
def test_a_line_names_the_staff_roles_it_opens_with(line, want):
    assert staff_credits.roles(line) == want, "a credit line opens with a staff role; notices and other words name none"


@budget()
def test_credit_lines_close_together_merge_into_1_run():
    lines = [
        (300, 320, "채색 도움 A"),
        (100, 120, "연출 도움 B"),
        (130, 150, "선화 도움 C"),
        (125, 140, "연출 D"),  # a 2nd column on the same rows: shorter, the run keeps its end
        (155, 170, "이소연"),  # a name-only line names no role and makes no run
    ]
    assert staff_credits.credit_runs(lines, 1000) == [
        staff_credits.CreditRun(100, 150, ("연출", "선화")),
        staff_credits.CreditRun(300, 320, ("채색",)),
    ], "lines within 60 rows at 1000 px merge, in row order, roles deduplicated; a farther line starts a new run"


@budget()
def test_the_merge_gap_scales_with_the_strip_width():
    lines = [(100, 120, "연출 A"), (170, 190, "선화 B")]  # 50 rows apart
    assert len(staff_credits.credit_runs(lines, 1000)) == 1, "50 rows is within 60 at 1000 px"
    assert len(staff_credits.credit_runs(lines, 720)) == 2, "50 rows is beyond 43 at 720 px"


@pytest.mark.real_ocr
@budget(load="fs", seconds=30.0)
def test_the_korean_recognizer_reads_a_real_end_cards_credit_rows():
    """The real model on cpu, offline: D&C's end card (720 px wide) names its staff lines at their rows."""
    with Image.open(DC_CARD) as im:
        runs = staff_credits.credit_runs(
            staff_credits.read(lambda a, b: im.crop((0, a, im.width, b)), [(0, im.height)], "cpu"), 720
        )
    first = runs[0]
    assert abs(first.start - 60) <= 6, "the first credit line starts at its row"
    assert first.end >= 145, "the run reaches the 유통 line"
    assert {"총괄", "담당", "유통"} <= set(first.roles), "the staff roles are read"
    assert all("발행" not in r.roles or r.start < 200 for r in runs), "the copyright notice below names no role"


@budget(load="fs")
def test_lines_maps_rows_back_through_the_scale_and_tiles(monkeypatch):
    """A tall image is read in tiles at LINE_WIDTH; each line's rows come back in the image's own pixels."""

    def fake(_device):
        return lambda array: [(10, 30, f"h{array.shape[0]}")]

    monkeypatch.setattr(ocr, "_line_engines", {})
    monkeypatch.setattr(ocr, "_new_line_reader", fake)
    im = Image.new("RGB", (750, 1500))  # 3000 rows at 1500 px: 2 tiles, the 2nd at 1650
    got = ocr.lines(im, "cpu")
    assert [(a, b) for a, b, _ in got] == [(5, 15), (830, 840)], "rows are halved back and tile offsets added"


@pytest.mark.real_ocr
@budget(load="fs", seconds=30.0)
def test_a_short_target_is_read_with_its_context_and_finds_its_credit_line():
    """A cut of 1 line (rows 60:84) is read with CONTEXT rows around it: a crop of the line alone reads nothing."""
    with Image.open(DC_CARD) as im:

        def render(a, b):
            return im.crop((0, a, im.width, b))

        size = (im.width, im.height)
        (run,) = staff_credits.runs_over(render, size, [(60, 84)], "cpu")
        notice = staff_credits.runs_over(render, size, [(232, 304)], "cpu")
    assert run.start <= 60 < run.end, "the run over the cut line is found"
    assert "총괄" in run.roles, "its role is read"
    assert notice == [], "the anti-piracy lines name no role"
