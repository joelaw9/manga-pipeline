"""Wording keys and length-bucketed fuzzy lookup (SPEC "Junk decisions", Units & Proposals; Phase 1.3).

Wraps `ocr.normalize` and `rapidfuzz.distance.Indel` (exact LCS edit distance, identical to `difflib.SequenceMatcher`
ratio on positive pairs in `phase1/wordings.json` at ~1,400x-3,000x speedup) with exact integer length bounds for
`WORDING_RATIO = 0.8` and width-normalized height gating (`WORDING_HEIGHT_SHARE = 0.15`).
"""

import math
from collections.abc import Sequence
from decimal import Decimal
from typing import NamedTuple

from rapidfuzz.distance import Indel

from manga_pipeline.junk import ocr

WORDING_MIN_CHARS = 12
_RATIO_NUM, _RATIO_DEN = 4, 5  # single source of truth for WORDING_RATIO = 0.8
WORDING_RATIO = _RATIO_NUM / _RATIO_DEN
WORDING_HEIGHT_SHARE = 0.15  # Step 0 (phase1/wordings.json): keeps 115/123 same-card, blocks 14/16 glued mixed
NORMALIZED_WIDTH = ocr.WIDTH


class WordingEntry(NamedTuple):
    """Stored decision wording key (pre-normalized) and its width-normalized unit height (rows at `ocr.WIDTH`)."""

    decision_id: int
    wording: str
    unit_height: int


class WordingMatch(NamedTuple):
    """A wording lookup hit tagged with whether the candidate unit passes the height gate."""

    decision_id: int
    ratio: float
    within_height: bool


def _check_positive(name: str, value: int) -> None:
    if isinstance(value, bool) or value <= 0:
        msg = f"{name} must be a positive integer, got {value!r}"
        raise ValueError(msg)


def _check_share(share: float) -> None:
    if isinstance(share, bool) or not math.isfinite(share) or share < 0:
        msg = f"height share must be finite and >= 0, got {share!r}"
        raise ValueError(msg)


def _check_normalized(text: str) -> None:
    if text != ocr.normalize(text):
        msg = f"wording must be pre-normalized via ocr.normalize, got {text!r}"
        raise ValueError(msg)


def _length_bounds(length: int) -> tuple[int, int]:
    """Exact inclusive integer length range for `WORDING_RATIO = _RATIO_NUM / _RATIO_DEN`."""
    span = 2 * _RATIO_DEN - _RATIO_NUM
    min_len = max(WORDING_MIN_CHARS, (_RATIO_NUM * length + span - 1) // span)
    max_len = (span * length) // _RATIO_NUM
    return min_len, max_len


def _indel_match_ratio(a: str, b: str) -> float | None:
    """Return Indel similarity ratio when `Indel.distance(a, b) <= max_dist`, else None.

    Uses integer `score_cutoff` instead of `normalized_similarity(..., score_cutoff=0.8)` because rapidfuzz returns
    `0.0` for `score_cutoff=0.8` on exact `(12, 18)` distance `6` (`1.0 - 6/30 == 0.8`).
    """
    total = len(a) + len(b)
    max_dist = (total * (_RATIO_DEN - _RATIO_NUM)) // _RATIO_DEN
    dist = Indel.distance(a, b, score_cutoff=max_dist)
    if dist > max_dist:
        return None
    return 1.0 - dist / total


def normalize_wording(text: str) -> str:
    """Normalize OCR text for wording keys via `ocr.normalize` without enforcing minimum length."""
    return ocr.normalize(text)


def wording_key(text: str) -> str | None:
    """Return normalized wording key when at least `WORDING_MIN_CHARS` characters long, else None."""
    norm = normalize_wording(text)
    return norm if len(norm) >= WORDING_MIN_CHARS else None


def normalize_height(rows: int, canvas_width: int) -> int:
    """Scale a unit's row height to `NORMALIZED_WIDTH` px width (minimum 1, banker's rounding via `round`)."""
    _check_positive("rows", rows)
    _check_positive("canvas_width", canvas_width)
    return max(1, round(rows * NORMALIZED_WIDTH / canvas_width))


def wording_ratio(a: str, b: str) -> float:
    """Exact LCS Indel similarity ratio in `[0.0, 1.0]` for pre-normalized strings."""
    return float(Indel.normalized_similarity(a, b))


def height_within_share(
    stored_height: int,
    unit_height: int,
    *,
    share: float = WORDING_HEIGHT_SHARE,
) -> bool:
    """Return True when both heights are within `share` symmetrically (`max <= min * (1 + share)`)."""
    _check_positive("stored_height", stored_height)
    _check_positive("unit_height", unit_height)
    _check_share(share)
    lo, hi = (stored_height, unit_height) if stored_height <= unit_height else (unit_height, stored_height)
    return Decimal(hi) <= Decimal(lo) * (1 + Decimal(str(share)))


def wording_matches(
    stored: str,
    unit: str,
    *,
    stored_height: int | None = None,
    unit_height: int | None = None,
    height_share: float = WORDING_HEIGHT_SHARE,
) -> bool:
    """Return True when two pre-normalized wording keys match at `>= WORDING_RATIO` and pass any height gate.

    Returns False when either string is shorter than `WORDING_MIN_CHARS`; raises `ValueError` if only 1 height is given.
    """
    if (stored_height is None) != (unit_height is None):
        msg = "stored_height and unit_height must both be provided or both be None"
        raise ValueError(msg)
    if stored_height is not None and unit_height is not None:
        if not height_within_share(stored_height, unit_height, share=height_share):
            return False
    else:
        _check_share(height_share)
    la, lb = len(stored), len(unit)
    if la < WORDING_MIN_CHARS or lb < WORDING_MIN_CHARS:
        return False
    min_len, max_len = _length_bounds(la)
    if not (min_len <= lb <= max_len):
        return False
    return _indel_match_ratio(stored, unit) is not None


class WordingIndex:
    """Length-bucketed index for fuzzy wording lookups with exact integer length bounds at `WORDING_RATIO`.

    `lookup` returns all matches (both `within_height=True` and `within_height=False`) so callers can distinguish
    direct wording lookups (`within_height=True`) from size-mismatch proposal reasons (`within_height=False`) in
    1 scan.
    """

    def __init__(
        self,
        entries: Sequence[WordingEntry] = (),
        *,
        height_share: float = WORDING_HEIGHT_SHARE,
    ) -> None:
        """Build an index over pre-normalized `entries`, validating length, normalization, heights, and share."""
        _check_share(height_share)
        self._height_factor = 1 + Decimal(str(height_share))
        self._buckets: dict[int, list[WordingEntry]] = {}
        for entry in entries:
            self.add(entry)

    def add(self, entry: WordingEntry) -> None:
        """Validate and insert 1 pre-normalized stored wording entry into its length bucket."""
        _check_normalized(entry.wording)
        if len(entry.wording) < WORDING_MIN_CHARS:
            msg = f"wording must be at least {WORDING_MIN_CHARS} characters, got {len(entry.wording)}"
            raise ValueError(msg)
        _check_positive("unit_height", entry.unit_height)
        self._buckets.setdefault(len(entry.wording), []).append(entry)

    def lookup(self, wording: str, unit_height: int) -> list[WordingMatch]:
        """Return all matching entries for pre-normalized `wording`, sorted by `(-ratio, decision_id)`.

        Returns `[]` when `wording` is shorter than `WORDING_MIN_CHARS`.
        """
        _check_positive("unit_height", unit_height)
        _check_normalized(wording)
        length = len(wording)
        if length < WORDING_MIN_CHARS:
            return []
        min_len, max_len = _length_bounds(length)
        matches: list[WordingMatch] = []
        for blen in range(min_len, max_len + 1):
            bucket = self._buckets.get(blen)
            if not bucket:
                continue
            for entry in bucket:
                ratio = _indel_match_ratio(wording, entry.wording)
                if ratio is not None:
                    lo, hi = (
                        (entry.unit_height, unit_height)
                        if entry.unit_height <= unit_height
                        else (unit_height, entry.unit_height)
                    )
                    within = Decimal(hi) <= Decimal(lo) * self._height_factor
                    matches.append(WordingMatch(entry.decision_id, ratio, within))
        matches.sort(key=lambda m: (-m.ratio, m.decision_id))
        return matches
