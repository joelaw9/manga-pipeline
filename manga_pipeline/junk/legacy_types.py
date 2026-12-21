"""LEGACY (drop in Phase 5/7): legacy `chapter_edit` TypedDicts moved out of `convert/plan.py`.

Kept isolated here so Phase 5/7 modules (`chapter_scan`, `logo_units`, `page_units`, `strip_units`, `sweep`, `check`,
`page_crop`) continue type-checking cleanly until they are ported or deleted. Do not add new uses; new code uses
`manga_pipeline.edit`.
"""

from typing import NotRequired, TypedDict

from manga_pipeline import strip


class RemovedRange(strip.RowRange):
    """LEGACY: a strip_removed entry: strip rows [start, end) taken out, and why (the junk rule that removed them)."""

    why: str
    decision: NotRequired[int]
    hash: NotRequired[str]


class BandCrop(TypedDict):
    """LEGACY: a bands entry: a page (download index) cropped to its box [left, top, right, bottom], end-exclusive."""

    page: int
    box: list[int]


class Blank(TypedDict):
    """LEGACY: a blank entry: a box [left, top, right, bottom] on a page (download index) filled with fill [r, g, b]."""

    page: int
    box: list[int]
    fill: list[int]
    mask: NotRequired[str]
    flat: NotRequired[bool]


class PageLayoutEdit(TypedDict):
    """LEGACY: the page-layout keys of a chapter edit: split, dropped pages, band crops, and [page, sliver] joins."""

    split: bool
    split_pages: int | None
    drop_pages: list[int]
    bands: list[BandCrop]
    join: list[list[int]]


class ChapterEdit(PageLayoutEdit):
    """LEGACY: a chapter_edit (EDIT_KEYS): the page-layout keys, the strip rows taken out, and the blanks."""

    strip_removed: list[RemovedRange]
    blank: list[Blank]
