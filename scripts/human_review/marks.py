"""Review marks (plan human-review, Plan B, "Marks"; plan junk-tags): a person's Later and note per unit.

Kept in <paths.review>/marks.json, keyed by unit id (refresh.unit_id): each mark records the verdict and decider of the
decision it was made on, so a unit whose live decision has another verdict shows "changed since" and counts as
unreviewed. A mark is Later, or none (a note alone). An OK is no mark: it is the decision's reviewed tag (store.TAGS).
1 writer per process (a lock); each write replaces the file through a .part.

An `ok` mark is migrate.py's, written before the reviewed tag: only backfill_reviewed.py reads one (read(old_ok=True)),
turning each into the tag or a Later; any other read refuses a file holding one.
"""

import json
import os
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Literal, NotRequired, TypedDict, TypeIs

type Kind = Literal["ok", "later"]  # as stored; ok: migrate.py's, before the reviewed tag
KINDS: tuple[Kind, ...] = ("later",)  # the marks the tool sets
OK: Kind = "ok"
FILE = "marks.json"


class Mark(TypedDict):
    """1 unit's mark: what a person said, on which verdict and decider, when; and their note."""

    mark: Kind | None  # None: a note alone
    verdict: str
    decider: str
    at: str
    note: str
    decision: NotRequired[int]  # the decision id the mark was made on, for reading only


class MarksError(ValueError):
    """The marks file is not a marks file."""


def _is_obj_dict(value: object) -> TypeIs[dict[object, object]]:
    return isinstance(value, dict)


def _is_kind(value: object) -> TypeIs[Kind | None]:
    return value is None or value in (*KINDS, OK)


def _mark(unit: str, raw: object, *, old_ok: bool) -> Mark:
    """Return 1 stored mark checked, MarksError naming the unit otherwise (an ok mark unless old_ok)."""
    if not _is_obj_dict(raw):
        msg = f"marks: unit {unit}: not an object"
        raise MarksError(msg)
    fields = {str(k): v for k, v in raw.items()}
    kind, verdict, decider, at, note = (fields.get(k) for k in ("mark", "verdict", "decider", "at", "note"))
    decision = fields.get("decision")
    if not (
        _is_kind(kind)
        and isinstance(verdict, str)
        and isinstance(decider, str)
        and isinstance(at, str)
        and isinstance(note, str)
        and (decision is None or type(decision) is int)
    ):
        msg = f"marks: unit {unit}: not a mark: {fields}"
        raise MarksError(msg)
    if kind == OK and not old_ok:
        msg = (
            f"marks: unit {unit}: an ok mark of migrate.py: run python -m scripts.human_review.backfill_reviewed first"
        )
        raise MarksError(msg)
    out = Mark(mark=kind, verdict=verdict, decider=decider, at=at, note=note)
    if type(decision) is int:
        out["decision"] = decision
    return out


def read(path: Path, *, old_ok: bool = False) -> dict[str, Mark]:
    """Return the marks in a marks file ({} when it does not exist); MarksError for one that is not a marks file.

    old_ok: ok marks are read too (backfill_reviewed.py alone); otherwise a file holding one is refused.
    """
    try:
        raw: object = json.loads(path.read_bytes())
    except FileNotFoundError:
        return {}
    except ValueError as e:
        msg = f"marks: {path} is not JSON: {e}"
        raise MarksError(msg) from e
    if not _is_obj_dict(raw):
        msg = f"marks: {path} is not an object"
        raise MarksError(msg)
    return {str(u): _mark(str(u), m, old_ok=old_ok) for u, m in raw.items()}


def write(path: Path, marks: dict[str, Mark]) -> None:
    """Replace the marks file with marks, through a .part in the same folder."""
    part = path.with_name(f"{path.name}.{os.getpid()}.part")
    part.write_text(json.dumps(marks, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
    part.replace(path)


class Store:
    """The marks file of 1 review folder, written by 1 process under 1 lock."""

    def __init__(self, folder: Path) -> None:
        """Use <folder>/marks.json."""
        self.path = folder / FILE
        self._lock = threading.Lock()

    def all(self) -> dict[str, Mark]:
        """Return every mark."""
        with self._lock:
            return read(self.path)

    def apply(self, change: Callable[[dict[str, Mark]], None]) -> dict[str, Mark]:
        """Change the marks in place with change (1 read-modify-write); return every mark."""
        with self._lock:
            now = read(self.path)
            change(now)
            write(self.path, now)
            return now
