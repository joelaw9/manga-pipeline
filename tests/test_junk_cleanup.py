"""Unit tests for `manga_pipeline.junk.cleanup`."""

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image

from manga_pipeline import strip
from manga_pipeline.junk import canvas, cleanup, seams

from tests.timing import budget

if TYPE_CHECKING:
    from manga_pipeline import edit


def _save_page(tmp_path: Path, name: str, arr: np.ndarray) -> tuple[str, str, tuple[int, int]]:
    p = tmp_path / name
    Image.fromarray(arr, "RGB").save(p, "PNG")
    return str(p), name, (arr.shape[1], arr.shape[0])


def _canvas_and_seams(
    tmp_path: Path,
    arrays: list[np.ndarray],
    *,
    layout: canvas.Layout,
) -> tuple[canvas.Canvas, seams.CanvasSeams]:
    paths: list[str] = []
    names: list[str] = []
    sizes: list[tuple[int, int]] = []
    for i, arr in enumerate(arrays):
        p, n, s = _save_page(tmp_path, f"{i:03d}.png", arr)
        paths.append(p)
        names.append(n)
        sizes.append(s)
    cv = canvas.build_canvas(paths, names, sizes, layout=layout)
    cs = seams.find_seams(cv)
    return cv, cs


def _art_band(h: int, w: int, val: int = 80) -> np.ndarray:
    arr = np.full((h, w, 3), val, dtype=np.uint8)
    arr[:, ::40] = min(255, val + 100)
    arr[:, 20::40] = max(0, val - 50)
    return arr


@budget(load="fs")
def test_cleanup_blank_end_pages_and_strip_gutter_trim(tmp_path: Path):
    white = np.full((100, 1000, 3), 255, dtype=np.uint8)
    art = _art_band(300, 1000)
    cv, cs = _canvas_and_seams(tmp_path, [white, art, white], layout="pages")
    res = cleanup.clean(cv, cs, [], [])
    assert res.kept_problem is None
    removed = {op["page"] for op in res.edit["ops"] if op["op"] == "remove_page"}
    assert removed == {0, 2}, f"expected blank end pages dropped, got {removed}"

    strip_arr = np.full((400, 1000, 3), 255, dtype=np.uint8)
    strip_arr[0:100] = _art_band(100, 1000)
    strip_arr[100:160] = _art_band(60, 1000, val=20)
    strip_arr[200:260] = _art_band(60, 1000, val=20)
    strip_arr[260:400] = _art_band(140, 1000)
    cv_s, cs_s = _canvas_and_seams(tmp_path, [strip_arr], layout="strip")
    cause: edit.UnitCause = {"kind": "unit", "unit": 1, "decision": 1, "rule": None}
    ops: list[edit.EditOp] = [
        {"op": "remove_rows", "page": 0, "rows": [100, 160], "cause": cause},
        {"op": "remove_rows", "page": 0, "rows": [200, 260], "cause": cause},
    ]
    res_s = cleanup.clean(cv_s, cs_s, ops, [(100, 160), (200, 260)])
    assert res_s.kept_problem is None
    trims = [
        op["rows"][1] - op["rows"][0]
        for op in res_s.edit["ops"]
        if op["op"] == "remove_rows" and op["cause"]["kind"] == "cleanup" and op["cause"]["reason"] == "gap_trim"
    ]
    # Gap [160, 200) is 40 px; centered 12 px gutter stays, leaving 28 px trimmed (14 px each side).
    assert sum(trims) == 40 - cleanup.gutter_px(1000), f"expected 28 px gap_trim, got {trims}"


@budget(load="fs")
def test_cleanup_pages_midpage_keeps_sub_gutter_and_protects_content(tmp_path: Path):
    page = np.full((400, 1000, 3), 255, dtype=np.uint8)
    page[0:100] = _art_band(100, 1000)
    page[100:150] = 30
    page[158:208] = 30
    page[208:400] = _art_band(192, 1000)
    cv, cs = _canvas_and_seams(tmp_path, [page], layout="pages")
    cause: edit.UnitCause = {"kind": "unit", "unit": 1, "decision": 1, "rule": None}
    ops: list[edit.EditOp] = [
        {"op": "remove_rows", "page": 0, "rows": [100, 150], "cause": cause},
        {"op": "remove_rows", "page": 0, "rows": [158, 208], "cause": cause},
    ]
    res = cleanup.clean(cv, cs, ops, [(100, 150), (158, 208)])
    gap_trims = [
        op
        for op in res.edit["ops"]
        if op["op"] == "remove_rows" and op["cause"]["kind"] == "cleanup" and op["cause"]["reason"] == "gap_trim"
    ]
    assert gap_trims == [], "pages layout must keep internal blank gaps <= gutter(w)"

    page2 = np.full((400, 1000, 3), 255, dtype=np.uint8)
    page2[0:80] = 20
    page2[80:120] = _art_band(40, 1000)
    page2[120:200] = 20
    page2[200:400] = _art_band(200, 1000)
    cv2, cs2 = _canvas_and_seams(tmp_path, [page2], layout="pages")
    ops2: list[edit.EditOp] = [
        {"op": "remove_rows", "page": 0, "rows": [0, 80], "cause": cause},
        {"op": "remove_rows", "page": 0, "rows": [120, 200], "cause": cause},
    ]
    res2 = cleanup.clean(
        cv2, cs2, ops2, [(0, 80), (120, 200)], opts=cleanup.CleanupOptions(protected_ranges=[(80, 120)])
    )
    inter = [
        op
        for op in res2.edit["ops"]
        if op["op"] == "remove_rows" and op["cause"]["kind"] == "cleanup" and op["cause"]["reason"] == "inter_taken"
    ]
    assert inter == [], "protected content sliver must survive inter_taken"


@budget(load="fs")
def test_cleanup_kept_problem_refuses_all_blank_or_empty(tmp_path: Path):
    # A 2-page chapter where removing the only art page leaves only a blank page -> refused.
    art = _art_band(200, 200)
    white = np.full((200, 200, 3), 255, dtype=np.uint8)
    cv, cs = _canvas_and_seams(tmp_path, [art, white], layout="pages")
    cause: edit.UnitCause = {"kind": "unit", "unit": 1, "decision": 1, "rule": None}
    rm_art: edit.RemovePageOp = {"op": "remove_page", "page": 0, "cause": cause}
    res = cleanup.clean(cv, cs, [rm_art], [(0, 200)])
    assert res.kept_problem is not None
    assert "blank" in res.kept_problem

    h_full = cleanup.MIN_PAGE + 200
    strip_art = _art_band(h_full, 400)
    cv_s, cs_s = _canvas_and_seams(tmp_path, [strip_art], layout="strip")
    take_op: edit.RemoveRowsOp = {"op": "remove_rows", "page": 0, "rows": [0, h_full - 100], "cause": cause}
    res_s = cleanup.clean(cv_s, cs_s, [take_op], [(0, h_full - 100)])
    assert res_s.kept_problem is not None
    assert "minimum" in res_s.kept_problem


@budget(load="fs")
def test_cleanup_blank_surviving_page_promotion_and_divide_ops(tmp_path: Path):
    p0 = np.full((300, 400, 3), 255, dtype=np.uint8)
    p0[0:100] = _art_band(100, 400)
    p1 = _art_band(300, 400)
    cv, cs = _canvas_and_seams(tmp_path, [p0, p1], layout="pages")
    cause: edit.UnitCause = {"kind": "unit", "unit": 1, "decision": 1, "rule": None}
    rm_op: edit.RemoveRowsOp = {"op": "remove_rows", "page": 0, "rows": [0, 100], "cause": cause}
    res = cleanup.clean(cv, cs, [rm_op], [(0, 100)])
    assert res.kept_problem is None
    assert any(op["op"] == "remove_page" and op["page"] == 0 for op in res.edit["ops"])

    # Exposed blank page behind a whole-page remove_rows outcome is dropped too.
    blank = np.full((300, 400, 3), 255, dtype=np.uint8)
    credit = _art_band(300, 400, val=60)
    cv_exp, cs_exp = _canvas_and_seams(tmp_path, [p1, blank, credit], layout="pages")
    full_rm: edit.RemoveRowsOp = {"op": "remove_rows", "page": 2, "rows": [0, 300], "cause": cause}
    res_exp = cleanup.clean(cv_exp, cs_exp, [full_rm], [(600, 900)])
    assert res_exp.kept_problem is None
    removed_exp = {op["page"] for op in res_exp.edit["ops"] if op["op"] == "remove_page"}
    assert removed_exp == {1, 2}, f"expected exposed blank page 1 dropped with credit page 2, got {removed_exp}"

    cv_st = canvas.Canvas(
        width=cv.width,
        height=cv.height,
        pages=cv.pages,
        end_zones=cv.end_zones,
        split=canvas.Split("stitched"),
        layout="pages",
        page_shape=cv.page_shape,
    )
    res_st = cleanup.clean(cv_st, cs, [], [])
    div_st = [op for op in res_st.edit["ops"] if op["op"] == "divide"]
    assert len(div_st) == 1
    assert div_st[0]["pages"] is None
    assert div_st[0]["cause"]["reason"] == "stitched"

    cv_rs = canvas.Canvas(
        width=cv.width,
        height=cv.height,
        pages=cv.pages,
        end_zones=cv.end_zones,
        split=canvas.Split("resliced", 3),
        layout="pages",
        page_shape=cv.page_shape,
    )
    res_rs = cleanup.clean(cv_rs, cs, [], [])
    div_rs = [op for op in res_rs.edit["ops"] if op["op"] == "divide"]
    assert len(div_rs) == 1
    assert div_rs[0]["pages"] == 3
    assert div_rs[0]["cause"]["reason"] == "resliced"


@budget(load="fs")
def test_cleanup_pages_halved_takes_precedence_over_slice_and_skips_removed(tmp_path: Path, monkeypatch):
    p0 = _art_band(300, 400)
    p1 = _art_band(300, 400)
    p2 = _art_band(600, 400)
    cv0, cs0 = _canvas_and_seams(tmp_path, [p0, p1, p2], layout="pages")
    cv = canvas.Canvas(
        width=cv0.width,
        height=cv0.height,
        pages=cv0.pages,
        end_zones=cv0.end_zones,
        split=None,
        layout="pages",
        page_shape=1.5,
    )
    monkeypatch.setattr(strip, "halved_pairs", lambda _s, _sh: [strip.HalvedPair(0, 1, ("bottom",))])
    monkeypatch.setattr(strip, "slice_pairs", lambda s: [1] if len(s) == 3 else [])
    monkeypatch.setattr(
        strip,
        "find_slices",
        lambda _s, _e: [{"page": 0, "sliver": 1, "join": True, "score": 0.0}],
    )
    res = cleanup.clean(cv, cs0, [], [])
    merges = [op for op in res.edit["ops"] if op["op"] == "merge"]
    assert len(merges) == 1
    assert merges[0]["page"] == 0
    assert merges[0]["sliver"] == 1
    assert merges[0]["cause"]["reason"] == "halved"

    cause: edit.UnitCause = {"kind": "unit", "unit": 1, "decision": 1, "rule": None}
    rm0: edit.RemovePageOp = {"op": "remove_page", "page": 0, "cause": cause}
    res_rm = cleanup.clean(cv, cs0, [rm0], [])
    assert not any(op["op"] == "merge" for op in res_rm.edit["ops"])


@budget(load="fs")
def test_kept_problem_skipped_when_no_rows_or_pages_removed(tmp_path: Path):
    blank = np.full((1280, 800, 3), 255, dtype=np.uint8)
    cv, cs = _canvas_and_seams(tmp_path, [blank], layout="strip")

    res_empty = cleanup.clean(cv, cs, [], [])
    assert res_empty.edit["ops"] == []
    assert res_empty.kept_problem is None

    # Removing rows from an all-blank strip triggers gap_trim -> 0 rows left -> still refused.
    cause: edit.UnitCause = {"kind": "unit", "unit": 1, "decision": 1, "rule": None}
    rm_rows: edit.RemoveRowsOp = {"op": "remove_rows", "page": 0, "rows": [0, 100], "cause": cause}
    res_removed = cleanup.clean(cv, cs, [rm_rows], [(0, 100)])
    assert res_removed.kept_problem is not None
    assert "0 rows" in res_removed.kept_problem


@budget(load="fs")
def test_cleanup_rework_skips_merge_and_divide(tmp_path: Path, monkeypatch):
    p0 = _art_band(300, 400)
    p1 = _art_band(300, 400)
    cv0, cs0 = _canvas_and_seams(tmp_path, [p0, p1], layout="pages")
    cv = canvas.Canvas(
        width=cv0.width,
        height=cv0.height,
        pages=cv0.pages,
        end_zones=cv0.end_zones,
        split=canvas.Split("resliced", 2),
        layout="pages",
        page_shape=1.5,
    )
    monkeypatch.setattr(strip, "halved_pairs", lambda _s, _sh: [strip.HalvedPair(0, 1, ("bottom",))])
    res = cleanup.clean(cv, cs0, [], [], opts=cleanup.CleanupOptions(rework=True))
    assert not any(op["op"] in ("merge", "divide") for op in res.edit["ops"])
