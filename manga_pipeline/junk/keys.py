"""Wording keys and length-bucketed fuzzy lookup (SPEC "Junk decisions", Units & Proposals; Phase 1.3).

Wraps `ocr.normalize` and `rapidfuzz.distance.Indel.normalized_similarity` (identical to `difflib.SequenceMatcher`
ratio on positive pairs at ~1,400x-3,000x speedup; measured in `phase1/wordings.json`) with exact integer length
bounds for `WORDING_RATIO = 0.8` and width-normalized height gating (`WORDING_HEIGHT_SHARE = 0.15`).
"""

import math
from collections.abc import Sequence
from decimal import Decimal
from typing import NamedTuple

from rapidfuzz.distance import Indel

from manga_pipeline.junk import ocr

WORDING_MIN_CHARS = 12
WORDING_RATIO = 0.8  # exact integer bound: 3 * min(la, lb) >= 2 * max(la, lb)
WORDING_HEIGHT_SHARE = 0.15  # Step 0 (phase1/wordings.json): keeps 115/123 same-card, blocks 14/16 glued mixed
NORMALIZED_WIDTH = 1000


class WordingEntry(NamedTuple):
    """Stored decision wording key and its width-normalized unit height (rows at 1000 px width)."""

    decision_id: int
    wording: str
    unit_height: int


class WordingMatch(NamedTuple):
    """A wording lookup hit tagged with whether the candidate unit passes the height gate."""

    decision_id: int
    ratio: float
    within_height: bool


def _check_positive(name: str, value: int) -> None:
    if value <= 0:
        msg = f"{name} must be positive, got {value}"
        raise ValueError(msg)


def _check_share(share: float) -> None:
    if not math.isfinite(share) or share < 0:
        msg = f"height share must be finite and >= 0, got {share!r}"
        raise ValueError(msg)


def _max_indel_distance(la: int, lb: int) -> int:
    """Exact integer edit-distance ceiling for `WORDING_RATIO = 0.8` (`4/5`): `5 * d <= la + lb`."""
    return (la + lb) // 5


def normalize_wording(text: str) -> str:
    """Normalize OCR text for wording keys via `ocr.normalize` without enforcing minimum length."""
    return ocr.normalize(text)


def wording_key(text: str) -> str | None:
    """Return normalized wording key when at least `WORDING_MIN_CHARS` characters long, else None."""
    norm = normalize_wording(text)
    return norm if len(norm) >= WORDING_MIN_CHARS else None


def normalize_height(rows: int, canvas_width: int) -> int:
    """Scale a unit's row height to `NORMALIZED_WIDTH` px width (minimum 1)."""
    _check_positive("rows", rows)
    _check_positive("canvas_width", canvas_width)
    return max(1, round(rows * NORMALIZED_WIDTH / canvas_width))


def wording_ratio(a: str, b: str) -> float:
    """Indel normalized similarity ratio in `[0.0, 1.0]` (matches `SequenceMatcher.ratio` on ordered LCS)."""
    return float(Indel.normalized_similarity(a, b))


def _length_compatible(la: int, lb: int) -> bool:
    """Exact integer length bound for `WORDING_RATIO = 0.8`: `2 * min / (la + lb) >= 4 / 5`."""
    return 3 * min(la, lb) >= 2 * max(la, lb)


def _indel_match_ratio(a: str, b: str) -> float | None:
    """Return Indel similarity ratio if `5 * Indel.distance(a, b) <= len(a) + len(b)`, else None.

    Uses integer `score_cutoff=(len(a) + len(b)) // 5` instead of `normalized_similarity(..., score_cutoff=0.8)`
    because rapidfuzz truncates `floor((1.0 - 0.8) * 30) = 5`, falsely rejecting exact `(12, 18)` ratio `0.80`.
    """
    total = len(a) + len(b)
    max_dist = _max_indel_distance(len(a), len(b))
    dist = Indel.distance(a, b, score_cutoff=max_dist)
    if dist > max_dist:
        return None
    return 1.0 - dist / total


def height_within_share(
    stored_height: int,
    unit_height: int,
    *,
    share: float = WORDING_HEIGHT_SHARE,
) -> bool:
    """Return True when `unit_height` does not exceed `stored_height * (1 + share)` (shorter units always match)."""
    _check_positive("stored_height", stored_height)
    _check_positive("unit_height", unit_height)
    _check_share(share)
    return Decimal(unit_height) <= Decimal(stored_height) * (1 + Decimal(str(share)))


def wording_matches(
    stored: str,
    unit: str,
    *,
    stored_height: int | None = None,
    unit_height: int | None = None,
    height_share: float = WORDING_HEIGHT_SHARE,
) -> bool:
    """Return True when two wording keys match at `>= WORDING_RATIO` and (if given) pass the height gate."""
    if (stored_height is None) != (unit_height is None):
        msg = "stored_height and unit_height must both be provided or both be None"
        raise ValueError(msg)
    _check_share(height_share)
    if (
        stored_height is not None
        and unit_height is not None
        and not height_within_share(stored_height, unit_height, share=height_share)
    ):
        return False
    la, lb = len(stored), len(unit)
    if la < WORDING_MIN_CHARS or lb < WORDING_MIN_CHARS or not _length_compatible(la, lb):
        return False
    return _indel_match_ratio(stored, unit) is not None


class WordingIndex:
    """Length-bucketed index for fuzzy wording lookups with exact integer length bounds at `WORDING_RATIO`."""

    def __init__(
        self,
        entries: Sequence[WordingEntry] = (),
        *,
        height_share: float = WORDING_HEIGHT_SHARE,
    ) -> None:
        """Build an index over `entries`, validating minimum length, positive heights, and `height_share`."""
        _check_share(height_share)
        self._height_share = height_share
        self._buckets: dict[int, list[WordingEntry]] = {}
        for entry in entries:
            self.add(entry)

    def add(self, entry: WordingEntry) -> None:
        """Validate and insert 1 stored wording entry into its length bucket."""
        if len(entry.wording) < WORDING_MIN_CHARS:
            msg = f"wording must be at least {WORDING_MIN_CHARS} characters, got {len(entry.wording)}"
            raise ValueError(msg)
        _check_positive("unit_height", entry.unit_height)
        self._buckets.setdefault(len(entry.wording), []).append(entry)

    def lookup(self, wording: str, unit_height: int) -> list[WordingMatch]:
        """Return all matching entries sorted by `(-ratio, decision_id)`, tagged with `within_height`."""
        _check_positive("unit_height", unit_height)
        length = len(wording)
        if length < WORDING_MIN_CHARS:
            return []
        min_len = max(WORDING_MIN_CHARS, (2 * length + 2) // 3)
        max_len = (3 * length) // 2
        matches: list[WordingMatch] = []
        for blen in range(min_len, max_len + 1):
            bucket = self._buckets.get(blen)
            if not bucket:
                continue
            for entry in bucket:
                ratio = _indel_match_ratio(wording, entry.wording)
                if ratio is not None:
                    within = height_within_share(entry.unit_height, unit_height, share=self._height_share)
                    matches.append(WordingMatch(entry.decision_id, ratio, within))
        matches.sort(key=lambda m: (-m.ratio, m.decision_id))
        return matches
