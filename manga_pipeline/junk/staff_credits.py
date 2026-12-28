"""Official staff-credit lines on a strip (SPEC "Junk decisions", decision commands: `junk cut` credit rows).

A publisher's Korean staff credits (원작, 작화, 연출 도움, PD, ...) are content the review keeps. `junk cut` reads a
strip's rows with the Korean recognizer (`ocr.lines`) and names the rows whose lines start with a staff role, so a
reviewer sees them before cutting. The read is a hint: a line the OCR misses is not named.
"""

from collections.abc import Callable, Sequence
from typing import NamedTuple

from PIL import Image

from manga_pipeline.junk import ocr

# staff roles a credit line opens with; LOOSE ones count only when no letter of their own script follows
CREDIT_ROLES = (
    "원작",
    "작화",
    "글",
    "그림",
    "스토리",
    "각색",
    "각본",
    "콘티",
    "연출",
    "선화",
    "채색",
    "밑색",
    "펜터치",
    "배경",
    "보정",
    "책임편집",
    "편집",
    "기획",
    "제작",
    "발행",
    "유통",
    "총괄",
    "담당",
    "식자",
    "어시스턴트",
    "프로듀서",
    "PD",
)
LOOSE = ("글", "그림", "PD")  # 그림자, 글자 and PDF are no credits
NOTICE_WORDS = ("저작", "무단", "금합니다")  # a copyright or anti-piracy notice line names no role
LEADERS = " \t[(<·•|※-"  # bullets and brackets before a role
PARTS = ("/", "·")  # several roles on 1 line
MERGE_PX = 60  # strip rows at 1000 px wide: credit lines this close (about 2 line heights) are 1 run
# strip rows read on each side of the rows asked about: a short crop is enlarged by the detector (its short side
# to 736 px) and loses lines; 2 x 300 rows at LINE_WIDTH is taller than that on strips up to 1200 px wide
CONTEXT = 300
HANGUL = ("가", "힣")  # the Hangul syllables


class CreditRun(NamedTuple):
    """Rows [start, end) holding credit lines close together, and the roles they name in row order."""

    start: int
    end: int
    roles: tuple[str, ...]


def _role(part: str) -> str | None:
    text = part.lstrip(LEADERS)
    for role in CREDIT_ROLES:
        if not text.upper().startswith(role.upper()):
            continue
        rest = text[len(role) :]
        if role in LOOSE and rest:
            nxt = rest[0]
            if (role == "PD" and nxt.isascii() and nxt.isalpha()) or (role != "PD" and HANGUL[0] <= nxt <= HANGUL[1]):
                continue
        return role
    return None


def roles(line: str) -> list[str]:
    """Return the staff roles a text line names: each `/`- or `·`-separated part that opens with one."""
    if any(w in line.replace(" ", "") for w in NOTICE_WORDS):
        return []
    parts = [line]
    for sep in PARTS:
        parts = [q for p in parts for q in p.split(sep)]
    return [r for p in parts if (r := _role(p)) is not None]


def credit_runs(lines: Sequence[ocr.Line], width: int) -> list[CreditRun]:
    """Return the runs of credit lines: lines naming a role, merged when at most MERGE_PX (scaled) apart."""
    gap = round(MERGE_PX * width / 1000)
    named = sorted((a, b, r) for a, b, text in lines if (r := roles(text)))
    runs: list[CreditRun] = []
    for a, b, rs in named:
        if runs and a - runs[-1].end <= gap:
            last = runs[-1]
            runs[-1] = CreditRun(last.start, max(last.end, b), tuple(dict.fromkeys([*last.roles, *rs])))
        else:
            runs.append(CreditRun(a, b, tuple(dict.fromkeys(rs))))
    return runs


def runs_over(
    render: Callable[[int, int], Image.Image],
    size: tuple[int, int],
    targets: Sequence[tuple[int, int]],
    device: str,
) -> list[CreditRun]:
    """Return the credit runs overlapping any target [a, b) of strip rows; size: the strip's (width, height).

    Each target is read with CONTEXT rows on each side (clamped to the strip, overlapping reads merged).
    """
    width, height = size
    pieces: list[tuple[int, int]] = []
    for a, b in sorted((max(0, a - CONTEXT), min(height, b + CONTEXT)) for a, b in targets if b > a):
        if pieces and a <= pieces[-1][1]:
            pieces[-1] = (pieces[-1][0], max(pieces[-1][1], b))
        else:
            pieces.append((a, b))
    runs = credit_runs(read(render, pieces, device), width)
    return [r for r in runs if any(a < r.end and r.start < b for a, b in targets)]


def read(render: Callable[[int, int], Image.Image], pieces: Sequence[tuple[int, int]], device: str) -> list[ocr.Line]:
    """Return the text lines of each piece [a, b) of strip rows, rendered and read with `ocr.lines`, in strip rows."""
    return [
        (a + top, a + bottom, text) for a, b in pieces if b > a for top, bottom, text in ocr.lines(render(a, b), device)
    ]
