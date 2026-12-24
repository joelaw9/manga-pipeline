"""Tests for `manga_pipeline.edit` (Phase 4.1)."""

import json

import numpy as np
import pytest

from manga_pipeline import edit, images

from tests.timing import budget

UNIT_CAUSE: edit.UnitCause = {"kind": "unit", "unit": 1, "decision": 42, "rule": None}
RULE_CAUSE: edit.UnitCause = {"kind": "unit", "unit": 2, "decision": None, "rule": "rule:domain-junk"}
GAP_CAUSE: edit.CleanupCause = {"kind": "cleanup", "reason": "gap_trim"}
END_CAUSE: edit.CleanupCause = {"kind": "cleanup", "reason": "blank_end"}
INTER_CAUSE: edit.CleanupCause = {"kind": "cleanup", "reason": "inter_taken"}
SLICE_CAUSE: edit.MergeCause = {"kind": "cleanup", "reason": "slice"}
STITCH_CAUSE: edit.DivideCause = {"kind": "cleanup", "reason": "stitched"}
RESLICE_CAUSE: edit.DivideCause = {"kind": "cleanup", "reason": "resliced"}


def _mask(w: int, h: int) -> str:
    arr = np.zeros((h, w), dtype=bool)
    arr[0, 0] = True
    return images.mask_text(arr)


def _doc_json(*ops: object) -> str:
    return json.dumps({"version": 1, "ops": list(ops)})


@budget(load="pure")
def test_empty_and_all_valid_ops_round_trip():
    empty = edit.empty_edit()
    assert edit.validate_edit(json.loads(json.dumps(empty))) == empty

    doc: edit.Edit = {
        "version": 1,
        "ops": [
            {"op": "remove_page", "page": 0, "cause": UNIT_CAUSE},
            {"op": "remove_rows", "page": 1, "rows": [0, 100], "cause": RULE_CAUSE},
            {"op": "remove_rows", "page": 1, "rows": [100, 150], "cause": GAP_CAUSE},
            {"op": "blank", "page": 2, "box": [10, 20, 30, 40], "fill": [255, 255, 255], "cause": UNIT_CAUSE},
            {
                "op": "blank",
                "page": 2,
                "box": [40, 20, 50, 30],
                "fill": [0, 0, 0],
                "mask": _mask(10, 10),
                "cause": UNIT_CAUSE,
            },
            {"op": "infill", "page": 2, "box": [60, 20, 72, 30], "mask": _mask(12, 10), "cause": UNIT_CAUSE},
            {"op": "merge", "page": 2, "sliver": 3, "cause": SLICE_CAUSE},
        ],
    }
    assert edit.validate_edit(json.loads(json.dumps(doc))) == doc

    stitched: edit.Edit = {"version": 1, "ops": [{"op": "divide", "pages": None, "cause": STITCH_CAUSE}]}
    assert edit.validate_edit(json.loads(json.dumps(stitched))) == stitched

    resliced: edit.Edit = {"version": 1, "ops": [{"op": "divide", "pages": 5, "cause": RESLICE_CAUSE}]}
    assert edit.validate_edit(json.loads(json.dumps(resliced))) == resliced


@budget(load="pure")
@pytest.mark.parametrize(
    "payload",
    [
        "[]",
        '{"version": 2, "ops": []}',
        '{"version": true, "ops": []}',
        '{"version": 1, "ops": [], "extra": 1}',
        '{"version": 1, "ops": "nope"}',
        _doc_json({"op": "unknown"}),
        _doc_json({"op": "remove_page", "page": -1, "cause": END_CAUSE}),
        _doc_json({"op": "remove_page", "page": True, "cause": END_CAUSE}),
        _doc_json({"op": "remove_page", "page": 0, "cause": {"kind": "unit", "unit": 0, "decision": 1, "rule": "r"}}),
        _doc_json({"op": "remove_rows", "page": 0, "rows": [10, 10], "cause": GAP_CAUSE}),
        _doc_json({"op": "remove_rows", "page": 0, "rows": [-1, 10], "cause": GAP_CAUSE}),
        _doc_json({"op": "blank", "page": 0, "box": [0, 0, 5, 5], "fill": [256, 0, 0], "cause": UNIT_CAUSE}),
        _doc_json({"op": "blank", "page": 0, "box": [0, 0, 5, 5], "fill": [0, 0, 0], "cause": END_CAUSE}),
        _doc_json(
            {"op": "blank", "page": 0, "box": [0, 0, 5, 5], "fill": [0, 0, 0], "mask": "bad", "cause": UNIT_CAUSE}
        ),
        _doc_json({"op": "infill", "page": 0, "box": [0, 0, 5, 5], "cause": UNIT_CAUSE}),
        _doc_json({"op": "remove_rows", "page": 0, "rows": [0, 10], "cause": SLICE_CAUSE}),
        _doc_json({"op": "remove_page", "page": 0, "cause": STITCH_CAUSE}),
        _doc_json({"op": "merge", "page": 1, "sliver": 1, "cause": SLICE_CAUSE}),
        _doc_json({"op": "merge", "page": 1, "sliver": 2, "cause": END_CAUSE}),
        _doc_json({"op": "divide", "pages": 2, "cause": STITCH_CAUSE}),
        _doc_json({"op": "divide", "pages": 1, "cause": RESLICE_CAUSE}),
        _doc_json({"op": "divide", "pages": None, "cause": RESLICE_CAUSE}),
    ],
)
def test_validate_edit_rejects_malformed_inputs(payload):
    with pytest.raises(edit.EditError):
        edit.validate_edit(json.loads(payload))


@budget(load="pure")
def test_validate_edit_rejects_cross_op_violations():
    dup_page = {"version": 1, "ops": [{"op": "remove_page", "page": 0, "cause": END_CAUSE}] * 2}
    with pytest.raises(edit.EditError, match="twice"):
        edit.validate_edit(dup_page)

    dup_divide = {"version": 1, "ops": [{"op": "divide", "pages": None, "cause": STITCH_CAUSE}] * 2}
    with pytest.raises(edit.EditError, match="more than 1 divide"):
        edit.validate_edit(dup_divide)

    overlap = {
        "version": 1,
        "ops": [
            {"op": "remove_rows", "page": 1, "rows": [0, 50], "cause": UNIT_CAUSE},
            {"op": "remove_rows", "page": 1, "rows": [40, 80], "cause": GAP_CAUSE},
        ],
    }
    with pytest.raises(edit.EditError, match="overlap"):
        edit.validate_edit(overlap)

    on_removed = {
        "version": 1,
        "ops": [
            {"op": "remove_page", "page": 1, "cause": END_CAUSE},
            {"op": "remove_rows", "page": 1, "rows": [0, 10], "cause": UNIT_CAUSE},
        ],
    }
    with pytest.raises(edit.EditError, match="removed page"):
        edit.validate_edit(on_removed)

    overlay_on_removed = {
        "version": 1,
        "ops": [
            {"op": "remove_page", "page": 1, "cause": END_CAUSE},
            {"op": "blank", "page": 1, "box": [0, 0, 5, 5], "fill": [0, 0, 0], "cause": UNIT_CAUSE},
        ],
    }
    with pytest.raises(edit.EditError, match="removed page"):
        edit.validate_edit(overlay_on_removed)

    cycle = {
        "version": 1,
        "ops": [
            {"op": "merge", "page": 0, "sliver": 1, "cause": SLICE_CAUSE},
            {"op": "merge", "page": 1, "sliver": 0, "cause": SLICE_CAUSE},
        ],
    }
    with pytest.raises(edit.EditError, match="cycle"):
        edit.validate_edit(cycle)

    div_and_merge = {
        "version": 1,
        "ops": [
            {"op": "divide", "pages": None, "cause": STITCH_CAUSE},
            {"op": "merge", "page": 0, "sliver": 1, "cause": SLICE_CAUSE},
        ],
    }
    with pytest.raises(edit.EditError, match="both divide and merge"):
        edit.validate_edit(div_and_merge)


@budget(load="pure")
def test_normalize_ops_dedups_clips_promotes_and_drops_covered_overlays():
    ops: list[edit.EditOp] = [
        {"op": "remove_page", "page": 0, "cause": END_CAUSE},
        {"op": "remove_page", "page": 0, "cause": UNIT_CAUSE},
        {"op": "remove_rows", "page": 0, "rows": [0, 50], "cause": GAP_CAUSE},
        {"op": "blank", "page": 0, "box": [0, 0, 10, 10], "fill": [0, 0, 0], "cause": UNIT_CAUSE},
        {"op": "remove_rows", "page": 1, "rows": [0, 300], "cause": GAP_CAUSE},
        {"op": "remove_rows", "page": 1, "rows": [100, 200], "cause": UNIT_CAUSE},
        {"op": "blank", "page": 1, "box": [0, 10, 10, 50], "fill": [255, 255, 255], "cause": UNIT_CAUSE},
        {"op": "infill", "page": 1, "box": [0, 400, 10, 420], "mask": _mask(10, 20), "cause": UNIT_CAUSE},
        {"op": "remove_rows", "page": 2, "rows": [0, 400], "cause": UNIT_CAUSE},
        {"op": "remove_rows", "page": 2, "rows": [400, 1000], "cause": GAP_CAUSE},
        {"op": "blank", "page": 2, "box": [0, 10, 5, 20], "fill": [0, 0, 0], "cause": UNIT_CAUSE},
        {"op": "merge", "page": 2, "sliver": 3, "cause": SLICE_CAUSE},
        {"op": "merge", "page": 1, "sliver": 3, "cause": SLICE_CAUSE},
    ]
    out = edit.normalize_ops(ops, {0: 1000, 1: 1000, 2: 1000, 3: 100}, layout="pages")
    assert edit.validate_edit(json.loads(json.dumps(out))) == out
    assert [op for op in out["ops"] if op["op"] == "remove_page"] == [
        {"op": "remove_page", "page": 0, "cause": UNIT_CAUSE},
        {"op": "remove_page", "page": 2, "cause": UNIT_CAUSE},
    ]
    assert [op for op in out["ops"] if op["op"] == "remove_rows"] == [
        {"op": "remove_rows", "page": 1, "rows": [0, 100], "cause": GAP_CAUSE},
        {"op": "remove_rows", "page": 1, "rows": [100, 200], "cause": UNIT_CAUSE},
        {"op": "remove_rows", "page": 1, "rows": [200, 300], "cause": GAP_CAUSE},
    ]
    assert [op["op"] for op in out["ops"] if op["op"] in ("blank", "infill")] == ["infill"]
    assert [op for op in out["ops"] if op["op"] == "merge"] == [
        {"op": "merge", "page": 1, "sliver": 3, "cause": SLICE_CAUSE}
    ]


@budget(load="pure")
def test_normalize_ops_strip_preserves_gap_trim_and_fails_fast():
    pages: list[edit.PageMeasure] = [{"width": 1000, "height": 1000}, {"width": 1000, "height": 1000}]
    strip_ops: list[edit.EditOp] = [
        {"op": "remove_rows", "page": 0, "rows": [0, 600], "cause": UNIT_CAUSE},
        {"op": "remove_rows", "page": 0, "rows": [600, 1000], "cause": GAP_CAUSE},
        {"op": "remove_rows", "page": 1, "rows": [0, 1000], "cause": GAP_CAUSE},
    ]
    norm = edit.normalize_ops(strip_ops, {0: 1000, 1: 1000}, layout="strip")
    assert [op["op"] for op in norm["ops"]] == ["remove_rows", "remove_rows", "remove_rows"]
    assert edit.junk_measure(norm, "strip", pages) == pytest.approx(600.0)

    # Out-of-bounds rows, 2nd divide, unknown merge page, and divide+merge all fail fast.
    with pytest.raises(edit.EditError, match="out of bounds"):
        edit.normalize_ops(
            [{"op": "remove_rows", "page": 0, "rows": [0, 1001], "cause": UNIT_CAUSE}], {0: 1000}, layout="pages"
        )
    with pytest.raises(edit.EditError, match="more than 1 divide"):
        edit.normalize_ops(
            [
                {"op": "divide", "pages": None, "cause": STITCH_CAUSE},
                {"op": "divide", "pages": 2, "cause": RESLICE_CAUSE},
            ],
            {0: 1000},
            layout="pages",
        )
    with pytest.raises(edit.EditError, match="unknown page"):
        edit.normalize_ops([{"op": "merge", "page": 0, "sliver": 99, "cause": SLICE_CAUSE}], {0: 1000}, layout="pages")
    with pytest.raises(edit.EditError, match="both divide and merge"):
        edit.normalize_ops(
            [
                {"op": "divide", "pages": None, "cause": STITCH_CAUSE},
                {"op": "merge", "page": 0, "sliver": 1, "cause": SLICE_CAUSE},
            ],
            {0: 1000, 1: 100},
            layout="pages",
        )


@budget(load="pure")
def test_validate_against_pages_and_zero_surviving_rows():
    entries: list[edit.PageEntry] = [
        {"name": "000_cover.png", "index": 0, "size": (1000, 1400), "cover": True},
        {"name": "001.png", "index": 1, "size": (1000, 1000), "cover": False},
        {"name": "002.png", "index": 2, "size": (800, 1000), "cover": False},
    ]
    ok: edit.Edit = {
        "version": 1,
        "ops": [
            {"op": "remove_rows", "page": 1, "rows": [200, 400], "cause": UNIT_CAUSE},
            {"op": "blank", "page": 2, "box": [0, 0, 800, 100], "fill": [0, 0, 0], "cause": UNIT_CAUSE},
        ],
    }
    edit.validate_against_pages(ok, entries, "pages")
    edit.validate_against_pages(ok, entries, "strip")

    with pytest.raises(edit.EditError, match="cover-named"):
        edit.validate_against_pages(
            {"version": 1, "ops": [{"op": "remove_page", "page": 0, "cause": END_CAUSE}]}, entries, "pages"
        )
    with pytest.raises(edit.EditError, match="out of bounds"):
        edit.validate_against_pages(
            {"version": 1, "ops": [{"op": "remove_rows", "page": 1, "rows": [0, 1001], "cause": UNIT_CAUSE}]},
            entries,
            "pages",
        )
    with pytest.raises(edit.EditError, match="out of bounds"):
        edit.validate_against_pages(
            {
                "version": 1,
                "ops": [{"op": "blank", "page": 2, "box": [0, 0, 801, 10], "fill": [0, 0, 0], "cause": UNIT_CAUSE}],
            },
            entries,
            "pages",
        )
    with pytest.raises(edit.EditError, match="strip layout"):
        edit.validate_against_pages(
            {"version": 1, "ops": [{"op": "merge", "page": 1, "sliver": 2, "cause": SLICE_CAUSE}]}, entries, "strip"
        )
    with pytest.raises(edit.EditError, match="strip layout"):
        edit.validate_against_pages(
            {"version": 1, "ops": [{"op": "divide", "pages": None, "cause": STITCH_CAUSE}]}, entries, "strip"
        )
    with pytest.raises(edit.EditError, match="0 surviving rows"):
        edit.validate_against_pages(
            {
                "version": 1,
                "ops": [
                    {"op": "remove_rows", "page": 1, "rows": [0, 400], "cause": UNIT_CAUSE},
                    {"op": "remove_rows", "page": 1, "rows": [400, 1000], "cause": GAP_CAUSE},
                ],
            },
            entries,
            "pages",
        )


@budget(load="pure")
def test_junk_measure_pages_and_strip():
    pages: list[edit.PageMeasure] = [
        {"width": 1000, "height": 1200},
        {"width": 500, "height": 1000},
        {"width": 800, "height": 1600},
    ]
    doc: edit.Edit = {
        "version": 1,
        "ops": [
            {"op": "remove_page", "page": 0, "cause": UNIT_CAUSE},
            {"op": "remove_rows", "page": 1, "rows": [0, 250], "cause": UNIT_CAUSE},
            {"op": "remove_rows", "page": 1, "rows": [250, 300], "cause": GAP_CAUSE},
            {"op": "remove_rows", "page": 2, "rows": [100, 500], "cause": INTER_CAUSE},
            {"op": "blank", "page": 2, "box": [0, 0, 10, 10], "fill": [0, 0, 0], "cause": UNIT_CAUSE},
            {"op": "infill", "page": 2, "box": [10, 0, 20, 10], "mask": _mask(10, 10), "cause": UNIT_CAUSE},
        ],
    }
    assert edit.junk_measure(doc, "pages", pages) == 1.0
    assert edit.junk_measure(doc, "strip", pages) == pytest.approx(2200.0)
    with pytest.raises(ValueError, match="layout"):
        edit.junk_measure(doc, "grid", pages)
    with pytest.raises(ValueError, match="out of range"):
        edit.junk_measure({"version": 1, "ops": [{"op": "remove_page", "page": 9, "cause": END_CAUSE}]}, "strip", pages)
    with pytest.raises(ValueError, match="positive width"):
        edit.junk_measure(
            {"version": 1, "ops": [{"op": "remove_page", "page": 0, "cause": UNIT_CAUSE}]},
            "strip",
            [{"width": 0, "height": 1000}],
        )
    assert (
        edit.junk_measure(
            {"version": 1, "ops": [{"op": "remove_page", "page": 0, "cause": GAP_CAUSE}]},
            "strip",
            pages,
        )
        == 0.0
    )


@budget(load="pure")
def test_surviving_row_spans():
    assert edit.surviving_row_spans(100, [(20, 40), (30, 50), (80, 120)]) == [(0, 20), (50, 80)]
    assert edit.surviving_row_spans(100, [(0, 40), (40, 100)]) == []
    assert edit.surviving_row_spans(0, []) == []
    with pytest.raises(ValueError, match="non-negative"):
        edit.surviving_row_spans(-1, [])
