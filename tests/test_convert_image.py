"""The chapter plan and its execution (convert.plan, convert.image; SPEC "Conversion").

Routes, chroma, feeds, gates, retries, the lossless path, drops, rendered pages, and the record. Tools and scorer are
the fakes (tests/fakes/convert.py): avifenc writes a real AVIF with Pillow, jpegtran and oxipng copy.
"""

import dataclasses
import io
import subprocess
import sys
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageCms

from manga_pipeline import archive, edit, images, strip
from manga_pipeline.convert import covers, image, pages, plan, tools

from tests import pages as fx
from tests.builders import present
from tests.convert_pages import Chapter, colour, gray, jpeg, png, scorer, tool_paths, webp
from tests.fakes import convert as fake
from tests.timing import budget

_U = {"kind": "unit", "unit": 1, "decision": 1, "rule": None}
_STITCH = {"op": "divide", "pages": None, "cause": {"kind": "cleanup", "reason": "stitched"}}


def _reslice(n):
    return {"op": "divide", "pages": n, "cause": {"kind": "cleanup", "reason": "resliced"}}


_SLICE = {"kind": "cleanup", "reason": "slice"}


def _ed(*ops):
    return {"version": 1, "ops": list(ops)}


def calls(tool):
    return [args for name, args in fake.CALLS if name == tool]


def score_by_q(scores):
    """Return a fake score from the encode quality fake_run recorded for the AVIF: scores[q], else 90."""

    def f(_ref, dec):
        return scores.get(fake.quality_of(dec), 90.0)

    return f


def plan_page(fmt=images.JPEG, *, jpeg_feed=False, size=(96, 128), cover=False) -> plan.PlanPage:
    """Return a plan page of this format, JPEG feed, size and cover name; its other fields are placeholders."""
    return {
        "name": "001.jpg",
        "index": 0,
        "sha1": "",
        "format": fmt,
        "chroma": "420",
        "jpeg_feed": jpeg_feed,
        "jpeg_gray": False,
        "size": size,
        "bytes": 0,
        "cover": cover,
    }


def page_plan(pages) -> plan.ChapterPlan:
    """Return a plan of these plan pages with no edit."""
    edits: plan.PlannedEdits = {
        "drop": [],
        "crop": [],
        "join": [],
        "split": None,
        "strip": None,
        "blank": [],
        "lift": [],
    }
    return plan.ChapterPlan(
        name="test chapter", pages=pages, edits=edits, classes={}, layout=plan.SeriesLayout("pages", None)
    )


# ---------------------------------------------------------------- route, chroma, feeds


@budget(load="pure")
@pytest.mark.parametrize(
    ("fmts", "want"),
    [
        ({images.JPEG}, "avif"),
        ({images.JPEG, images.PNG, images.WEBP_LOSSLESS}, "avif"),
        ({images.JPEG, images.WEBP_LOSSY}, "avif-or-untouched"),
        ({images.WEBP_LOSSY}, "untouched"),
        ({images.GIF, images.AVIF}, "untouched"),
        ({images.WEBP_ANIMATED}, "untouched"),
        ({images.JPEG, images.GIF}, "untouched-flag"),
        ({images.JPEG, images.BMP}, "untouched-flag"),
    ],
)
def test_route_per_format_mix(fmts, want):
    assert plan.route(fmts) == want, "the bulk converter's route table"


@budget(load="pure")
def test_a_routed_plan_keeps_every_field_of_its_plan():
    p = page_plan([plan_page(images.JPEG), {**plan_page(images.JPEG), "name": "002.jpg"}])
    p.name, p.edits = "routed chapter", {**p.edits, "drop": [{"page": "002.jpg"}]}
    p.classes = {"001.jpg": images.COLOUR}
    p.quality, p.layout = {"colour": 80}, plan.SeriesLayout("pages", [1.5])
    p.render = [{"name": "001", "parts": [("001.jpg", None)], "class": images.COLOUR, "src": ["001.jpg"], "yuv": "444"}]
    defaults = page_plan([])
    unset = [f.name for f in dataclasses.fields(plan.ChapterPlan) if getattr(p, f.name) == getattr(defaults, f.name)]
    assert unset == [], "every field holds a value of its own"
    routed = plan.routes(p)
    kept = {f.name: getattr(routed, f.name) for f in dataclasses.fields(plan.ChapterPlan)}
    assert kept == {f.name: getattr(p, f.name) for f in dataclasses.fields(plan.ChapterPlan)}, (
        "routing adds the route and outcomes; the plan it routes is carried whole"
    )


@budget(load="pure")
def test_yuv_and_quality_group():
    assert [plan.yuv_for(c, "420") for c in (images.GRAY, images.TINTED, images.GRAY_MARK, images.COLOUR)] == [
        "400",
        "400",
        "400",
        "420",
    ], "grayish classes encode 4:0:0, colour keeps the source chroma"
    assert (plan.quality_group("400"), plan.quality_group("444")) == ("gray", "colour")


@budget(load="pure")
def test_only_a_colour_encode_of_a_feedable_jpeg_feeds_the_jpeg():
    q = plan_page(images.JPEG, jpeg_feed=True)
    assert plan.feeds_jpeg(q, "420")
    assert not plan.feeds_jpeg(q, "400")
    assert not plan.feeds_jpeg(plan_page(images.PNG), "444")


@budget(load="pure")
def test_jpeg_feed_and_gray_read_the_header():
    rgb = jpeg(colour())
    cmyk = jpeg(colour().convert("CMYK"))
    assert pages.jpeg_feed(rgb), "a plain YCbCr JPEG is fed as is and can be grayed"
    assert pages.jpeg_gray(rgb), "a plain YCbCr JPEG is fed as is and can be grayed"
    assert not pages.jpeg_feed(cmyk), "avifenc refuses CMYK; jpegtran cannot gray it"
    assert not pages.jpeg_gray(cmyk), "avifenc refuses CMYK; jpegtran cannot gray it"
    exif = Image.Exif()
    exif[0x0112] = 6
    turned = jpeg_with_exif(colour(), exif)
    assert not pages.jpeg_feed(turned), "avifenc would apply the rotation open_image does not"


def jpeg_with_exif(im, exif):
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=92, exif=exif.tobytes())
    return buf.getvalue()


# ---------------------------------------------------------------- the edit and the plan


@budget(load="pure")
def test_a_stored_page_aspect_is_read_as_its_numbers():
    assert plan.read_page_aspect(1, "[1.422, 1.5, 2]") == [1.422, 1.5, 2], "series_conversion.page_aspect as stored"


@budget(load="pure")
@pytest.mark.parametrize("text", ["[]", '"tall"', '[1.4, "a"]', '{"aspect": 1.4}'])
def test_a_malformed_stored_page_aspect_is_refused_naming_its_series(text):
    with pytest.raises(RuntimeError, match="series 7 page_aspect must be a non-empty list of numbers"):
        plan.read_page_aspect(7, text)


@budget(load="pool")
@pytest.mark.parametrize(
    "members",
    [
        [("001.jxl", fx.jxl(colour(seed=1))), ("002.jxl", fx.jxl(colour(seed=2)))],
        [("001.jxl", fx.jxl(colour(seed=1))), ("002.webp", webp(colour(seed=2)))],
    ],
    ids=["jxl", "jxl+lossy-webp"],
)
def test_a_chapter_with_a_jxl_page_renders_with_no_untouched_outcome(tmp_path, members):
    p = Chapter(tmp_path, members).plan()
    assert p.route == plan.RENDERED, "Kavita shows no JPEG XL page: the chapter is rendered"
    assert [r.get("parts") for r in p.render] == [[("001.jxl", None)], [(members[1][0], None)]], "each page whole"
    avif, last = p.outcomes
    assert avif is not None
    assert (avif["gate"], last["outcome"], last["edits"]) == ("floor", "lossless", "all"), "AVIF, else rendered PNGs"
    assert image.reshape_kind(p.edits) == "decode", "no edit reshapes it"


@budget(load="pool")
def test_a_chapter_with_no_jxl_page_and_no_reshaping_edit_does_not_render(tmp_path):
    p = Chapter(tmp_path, [("001.webp", webp(colour(seed=1)))]).plan()
    assert (p.render, p.route) == ([], "untouched"), "the rule for every other format is unchanged"


@budget(load="pool")
def test_a_jxl_chapter_with_a_crop_renders_once_as_a_rejoin(tmp_path):
    members = [("001.jxl", fx.jxl(colour(seed=1))), ("002.jxl", fx.jxl(colour(seed=2)))]
    p = Chapter(tmp_path, members).plan(_ed({"op": "remove_rows", "page": 1, "rows": [20, 128], "cause": _U}))
    assert len(p.render) == len(members), "1 render: each page once, the crop applied"
    assert p.render[1].get("parts") == [("002.jxl", [0, 0, 96, 20])], "the page rendered with its crop box"
    assert image.reshape_kind(p.edits) == "rejoin", "an edit that reshapes names the reshape, not decode"


@budget(load="pool")
def test_an_exif_rotated_jxl_page_needs_a_human(tmp_path):
    exif = Image.Exif()
    exif[0x0112] = 6
    ch = Chapter(tmp_path, [("001.jxl", fx.jxl_of_jpeg(jpeg_with_exif(colour(), exif)))])
    with pytest.raises(plan.NeedsHuman, match="EXIF orientation 6"):
        ch.plan()


@budget(load="pool")
def test_an_exif_rotated_page_needs_a_human(tmp_path):
    exif = Image.Exif()
    exif[0x0112] = 8
    ch = Chapter(tmp_path, [("001.jpg", jpeg_with_exif(colour(), exif))])
    with pytest.raises(plan.NeedsHuman, match="EXIF orientation 8"):
        ch.plan()


@budget(load="pool")
def test_pages_are_extracted_under_the_bulk_converters_names(tmp_path):
    ch = Chapter(tmp_path, [("p1.jpg", jpeg(colour())), ("x/p10.jpeg", jpeg(colour(seed=3))), ("p2.png", png(gray()))])
    assert [f.name for f in ch.files] == ["001.jpg", "002.png", "003.jpeg"], "001, 002, ... in reading order"


@budget(load="pure")
def test_cover_names_are_kept_or_prefixed_to_keep_the_order():
    assert pages.target_names([("000_cover.jpg", images.JPEG), ("a.jpg", images.JPEG)]) == ["000_cover.jpg", "001.jpg"]
    got = pages.target_names([("a.jpg", images.JPEG), ("Ch1_cover.jpg", images.JPEG), ("b.jpg", images.JPEG)])
    assert got == ["001.jpg", "001-Ch1_cover.jpg", "002.jpg"], "a cover inside the chapter keeps its place"


@budget(load="pool")
def test_2_pages_whose_names_share_a_stem_are_not_extracted(tmp_path):
    cbz = tmp_path / "c.cbz"
    archive.write(cbz, [("cover.jpg", jpeg(colour())), ("cover.png", png(gray()))])
    paths, _, problems = pages.extract_members(cbz, tmp_path / "x")
    assert paths == []
    assert "share a name stem" in problems[0]
    assert not (tmp_path / "x").exists()


@budget(load="pool")
def test_an_edit_naming_a_page_the_chapter_lacks_is_refused(tmp_path):
    ch = Chapter(tmp_path, [("001.jpg", jpeg(colour()))])
    with pytest.raises(edit.EditError, match="page 5"):
        ch.plan(_ed({"op": "remove_page", "page": 5, "cause": _U}))


# ---------------------------------------------------------------- AVIF page route


@budget(load="pool")
def test_colour_jpeg_chapter_becomes_avif_fed_as_is_at_its_chroma(tmp_path):
    ch = Chapter(tmp_path, [("001.jpg", jpeg(colour())), ("002.jpg", jpeg(colour(seed=4)))])
    p = ch.plan()
    rec = ch.run(p)
    assert (p.route, rec["outcome"]) == ("avif", "avif")
    assert [o["name"] for o in rec["output"]] == ["001.avif", "002.avif"], "pages keep their stem"
    enc = calls("avifenc")
    assert all(a[a.index("--yuv") + 1] == "420" for a in enc), "a 4:2:0 JPEG keeps 4:2:0"
    assert all("--ignore-exif" in a and a[-2].endswith(".jpg") for a in enc), "a feedable colour JPEG is fed as is"
    assert rec["scores"] == {"001.avif": 90.0, "002.avif": 90.0}
    assert rec["mean_score"] == 90.0
    assert rec["gray"] is False


@budget(load="pool")
def test_gray_png_chapter_encodes_400_from_the_gray_reference(tmp_path):
    ch = Chapter(tmp_path, [("001.png", png(gray().convert("RGB")))])
    rec = ch.run(ch.plan())
    a = calls("avifenc")[0]
    assert a[a.index("--yuv") + 1] == "400", "gray pages: 4:0:0 of the gray version"
    assert a[-2].endswith(".gray.png"), "gray pages: 4:0:0 of the gray version"
    assert rec["gray"] is True


@budget(load="pool")
def test_each_page_encodes_at_its_groups_quality(tmp_path):
    ch = Chapter(tmp_path, [("001.png", png(gray().convert("RGB"))), ("002.png", png(colour()))])
    ch.run(ch.plan(quality={"gray": 65, "colour": 75}))
    got = {Path(a[-1]).stem: a[a.index("-q") + 1] for a in calls("avifenc")}
    assert got == {"001": "65", "002": "75"}


@budget(load="pool")
def test_a_page_under_the_floor_retries_once_at_q90(tmp_path, monkeypatch):
    monkeypatch.setattr(image, "MAX_SIZE_RATIO", 100.0)  # the gate under test is the floor, not the size
    fake.SCORE[0] = score_by_q({80: 79.994, 90: 85.0})
    ch = Chapter(tmp_path, [("001.png", png(colour()))])
    rec = ch.run(ch.plan())
    assert rec["outcome"] == "avif"
    assert present(rec.get("avif_pages"))[0]["retried"]
    assert present(rec.get("avif_pages"))[0]["q"] == 90
    assert present(rec.get("avif_pages"))[0]["score"] == 85.0


def _sharp_by_attempt(tmp_path, data, *, yuv, jpeg_feed=False, qs=(80, 90)):
    """Encode 1 page that fails every score, at qs (first quality, retry's or None).

    Return whether each avifenc run had --sharpyuv.
    """
    fmt = images.detect(data)
    src = tmp_path / f"001{images.EXTENSION[fmt]}"
    src.write_bytes(data)
    fake.SCORE[0] = lambda _ref, _dec: 50.0
    task: image.PageTask = {
        "src": str(src),
        "out": str(tmp_path / "001.avif"),
        "tmp": str(tmp_path),
        "fmt": fmt,
        "cls": images.GRAY if yuv == "400" else images.COLOUR,
        "yuv": yuv,
        "jpeg_feed": jpeg_feed,
        "q": qs[0],
        "retry_q": qs[1],
    }
    with ThreadPoolExecutor(1) as pool:
        image.Encoder(pool, scorer(), tool_paths()).avif_pages([task])
    return ["--sharpyuv" in a for a in calls("avifenc")]


@budget(load="fs")
@pytest.mark.parametrize("make", [png, jpeg])
@pytest.mark.parametrize("q", [80, 90])
def test_the_retry_of_a_420_page_fed_as_png_uses_sharp_chroma(tmp_path, make, q):
    assert _sharp_by_attempt(tmp_path, make(colour()), yuv="420", qs=(q, 90)) == [False, True], (
        "the flag marks the retry, not the quality: a first attempt at q90 has none"
    )


@budget(load="fs")
@pytest.mark.parametrize("yuv", ["400", "422", "444"])
def test_a_retry_at_another_chroma_has_no_sharp_chroma(tmp_path, yuv):
    assert _sharp_by_attempt(tmp_path, png(colour()), yuv=yuv) == [False, False]


@budget(load="fs")
def test_the_retry_of_a_fed_jpeg_has_no_sharp_chroma(tmp_path):
    got = _sharp_by_attempt(tmp_path, jpeg(colour()), yuv="420", jpeg_feed=True)
    assert got == [False, False], "avifenc takes the JPEG's own chroma planes: there is nothing to sharpen"


@budget(load="fs")
@pytest.mark.parametrize("q", [80, 50])
def test_a_calibration_probe_has_no_sharp_chroma(tmp_path, q):
    assert _sharp_by_attempt(tmp_path, png(colour()), yuv="420", qs=(q, None)) == [False]


@budget(load="fs")
def test_colour_cover_encodes_at_444_without_sharp_chroma(tmp_path):
    """Colour 4:2:0 JPEG volume cover encodes at 4:4:4 with no --sharpyuv on retry."""
    src = jpeg(colour())
    assert images.chroma(src, images.JPEG) == "420"
    fake.SCORE[0] = score_by_q({80: 70.0, 90: 85.0})
    with ThreadPoolExecutor(1) as pool:
        got = image.Encoder(pool, scorer(), tool_paths()).cover(src, 96, tmp_path / "cover")
    assert (got["ok"], got["yuv"]) == (True, "444")
    enc = calls("avifenc")
    assert [a[a.index("--yuv") + 1] for a in enc] == ["444", "444"]
    assert ["--sharpyuv" in a for a in enc] == [False, False]


@budget(load="fs")
def test_gray_cover_encodes_at_400_without_sharp_chroma(tmp_path):
    """Gray volume cover stays 4:0:0 with no --sharpyuv on retry."""
    fake.SCORE[0] = score_by_q({80: 70.0, 90: 85.0})
    with ThreadPoolExecutor(1) as pool:
        got = image.Encoder(pool, scorer(), tool_paths()).cover(png(gray()), 96, tmp_path / "cover")
    assert (got["ok"], got["yuv"]) == (True, "400")
    enc = calls("avifenc")
    assert [a[a.index("--yuv") + 1] for a in enc] == ["400", "400"]
    assert ["--sharpyuv" in a for a in enc] == [False, False]


@budget(load="pool")
def test_a_page_failing_after_its_retry_sends_the_chapter_to_lossless(tmp_path):
    fake.SCORE[0] = score_by_q({80: 70.0, 90: 75.0})
    ch = Chapter(tmp_path, [("001.jpg", jpeg(colour())), ("002.png", png(gray()))])
    rec = ch.run(ch.plan())
    assert rec["outcome"] == "lossless"
    assert "scored 75.0 at q90" in present(rec.get("avif_rejected"))
    assert present(rec.get("avif_pages"))[0]["score"] == 75.0, "the record keeps the rejected attempt's pages"
    assert [o["name"] for o in rec["output"]] == ["001.jpg", "002.png"]
    assert rec["mean_score"] is None
    assert rec["scores"] == {}
    assert not list(ch.work.glob("*.avif")), "the rejected attempt's AVIF pages are removed"


@budget(load="pool")
def test_the_size_gate_rejects_avif_over_the_ratio(tmp_path, monkeypatch):
    monkeypatch.setattr(image, "MAX_SIZE_RATIO", 0.0)
    ch = Chapter(tmp_path, [("001.jpg", jpeg(colour()))])
    rec = ch.run(ch.plan())
    assert rec["outcome"] == "lossless"
    assert "of original > 0%" in present(rec.get("avif_rejected"))


@budget(load="pool")
def test_lossy_webp_chapter_stays_untouched_byte_for_byte(tmp_path):
    data = webp(colour())
    ch = Chapter(tmp_path, [("001.webp", data)])
    p = ch.plan()
    rec = ch.run(p)
    assert (p.route, rec["outcome"]) == ("untouched", "untouched")
    assert not calls("avifenc")
    assert (ch.out / "001.webp").read_bytes() == data


@budget(load="pool")
def test_jpeg_webp_mix_failing_the_gate_stays_untouched(tmp_path):
    fake.SCORE[0] = lambda _ref, _dec: 50.0
    ch = Chapter(tmp_path, [("001.jpg", jpeg(colour())), ("002.webp", webp(colour(seed=5)))])
    rec = ch.run(ch.plan())
    assert rec["outcome"] == "untouched"
    assert [o["name"] for o in rec["output"]] == ["001.jpg", "002.webp"]


@budget(load="pool")
def test_dropped_pages_are_left_out(tmp_path):
    ch = Chapter(tmp_path, [("001.jpg", jpeg(colour())), ("002.jpg", jpeg(colour(seed=6)))])
    rec = ch.run(ch.plan(_ed({"op": "remove_page", "page": 1, "cause": _U})))
    assert [o["name"] for o in rec["output"]] == ["001.avif"]
    assert rec["dropped"] == ["002.jpg"]
    assert rec["pages"] == 1


# ---------------------------------------------------------------- lossless path


@budget(load="pool")
def test_lossless_output_not_smaller_keeps_the_source_bytes(tmp_path):
    fake.SCORE[0] = lambda _ref, _dec: 50.0
    data = jpeg(colour())
    ch = Chapter(tmp_path, [("001.jpg", data)])
    rec = ch.run(ch.plan())
    assert present(rec.get("lossless_pages"))[0]["verify"] == "exact"
    assert (ch.out / "001.jpg").read_bytes() == data


@budget(load="pool")
def test_a_lossless_pixel_mismatch_names_the_page(tmp_path, monkeypatch):
    fake.SCORE[0] = lambda _ref, _dec: 50.0

    def bad_jpegtran(*args):
        args = [str(a) for a in args]
        if Path(args[0]).name.startswith("jpegtran"):
            Path(args[args.index("-outfile") + 1]).write_bytes(jpeg(gray()))
        else:
            fake.fake_run(*args)

    monkeypatch.setattr(tools, "run", bad_jpegtran)
    ch = Chapter(tmp_path, [("001.jpg", jpeg(colour()))])
    with pytest.raises(RuntimeError, match=r"lossless verification failed: 001\.jpg \(exact"):
        ch.run(ch.plan())


@budget(load="pool")
def test_gray_jpeg_on_the_lossless_path_is_grayscaled(tmp_path):
    fake.SCORE[0] = lambda _ref, _dec: 50.0
    ch = Chapter(tmp_path, [("001.jpg", jpeg(gray().convert("RGB")))])
    ch.run(ch.plan())
    assert "-grayscale" in calls("jpegtran")[0], "a gray YCbCr JPEG loses its chroma losslessly"


@budget(load="pure")
def test_tool_error_carries_stderr():
    err = tools.ToolError(1, ["avifenc"], b"", b"bad input")
    assert "stderr: bad input" in str(err)


# ---------------------------------------------------------------- rendered pages


@budget(load="pool")
def test_crop_and_join_render_numbered_avif_pages(tmp_path):
    ch = Chapter(
        tmp_path,
        [("001.jpg", jpeg(colour())), ("002.jpg", jpeg(colour((96, 40), seed=7))), ("003.jpg", jpeg(colour(seed=8)))],
    )
    ch_edit = _ed(
        {"op": "remove_rows", "page": 2, "rows": [100, 128], "cause": _U},
        {"op": "merge", "page": 0, "sliver": 1, "cause": _SLICE},
    )
    p = ch.plan(ch_edit)
    rec = ch.run(p)
    assert p.route == plan.RENDERED
    assert rec["outcome"] == "avif"
    assert [o["name"] for o in rec["output"]] == ["001.avif", "002.avif"]
    assert [r["src"] for r in p.render] == [["001.jpg", "002.jpg"], ["003.jpg"]]
    assert rec.get("reshape") == {"kind": "rejoin", "pages_in": 3, "pages_out": 2}
    with Image.open(ch.rendered_dir / "001.png") as im:
        assert im.size == (96, 168), "the sliver is joined under its page"


def same_pixels(a, b):
    """Return whether the 2 image files hold the same pixels."""
    return pages.pixels_match(Path(a).read_bytes(), Path(b).read_bytes(), "exact")[0]


@budget(load="pool")
def test_a_rendered_chapter_whose_avif_fails_goes_out_as_its_rendered_pages_lossless(tmp_path):
    fake.SCORE[0] = lambda _ref, _dec: 70.0
    ch = Chapter(
        tmp_path,
        [("001.jpg", jpeg(colour())), ("002.jpg", jpeg(colour((96, 40), seed=7))), ("003.jpg", jpeg(colour(seed=8)))],
    )
    rec = ch.run(
        ch.plan(
            _ed(
                {"op": "remove_rows", "page": 2, "rows": [100, 128], "cause": _U},
                {"op": "merge", "page": 0, "sliver": 1, "cause": _SLICE},
            )
        )
    )
    assert rec["outcome"] == "lossless", "A4: a rendered chapter is never published as its original pages"
    assert "scored 70.0" in present(rec.get("avif_rejected"))
    assert rec.get("reshape") == {"kind": "rejoin", "pages_in": 3, "pages_out": 2}
    assert [o["name"] for o in rec["output"]] == ["001.png", "002.png"], "the rendered pages, joined"
    assert all(same_pixels(ch.rendered_dir / n, ch.out / n) for n in ("001.png", "002.png")), "the render's pixels"


@budget(load="pool")
def test_a_dropped_and_banded_chapter_whose_avif_fails_keeps_its_drop_and_its_crop(tmp_path):
    fake.SCORE[0] = lambda _ref, _dec: 50.0
    ch = Chapter(tmp_path, [("001.jpg", jpeg(colour())), ("002.jpg", jpeg(colour(seed=9))), ("003.jpg", jpeg(gray()))])
    rec = ch.run(
        ch.plan(
            _ed(
                {"op": "remove_page", "page": 2, "cause": _U},
                {"op": "remove_rows", "page": 0, "rows": [64, 128], "cause": _U},
            )
        )
    )
    assert rec["outcome"] == "lossless"
    assert [o["name"] for o in rec["output"]] == ["001.png", "002.png"], "the dropped page stays out"
    with Image.open(ch.out / "001.png") as im:
        assert im.height < 128, "the band stays cropped"
    assert same_pixels(ch.rendered_dir / "001.png", ch.out / "001.png")


@budget(load="pool")
def test_a_strip_chapter_whose_avif_fails_goes_out_restitched_without_its_removed_rows(tmp_path):
    fake.SCORE[0] = lambda _ref, _dec: 50.0
    tall = [(f"{i:03d}.jpg", jpeg(colour((200, 1400), seed=i))) for i in range(1, 4)]
    ch = Chapter(tmp_path, [("000_cover.jpg", jpeg(colour((200, 300), seed=9))), *tall])
    p = ch.plan(_ed({"op": "remove_rows", "page": 3, "rows": [1100, 1400], "cause": _U}), layout="strip")
    rec = ch.run(p)
    names = [o["name"] for o in rec["output"]]
    assert rec["outcome"] == "lossless"
    assert names[0] == "000_cover.png", "the cover page stays first"
    assert len(names) == len(p.render), "the rendered pages, not the 4 source slices"
    heights = [Image.open(ch.out / n).height for n in names[1:]]
    assert sum(heights) == 3900, "the strip without its removed rows"
    assert present(rec.get("reshape"))["kind"] == "restitch"


@budget(load="pool")
def test_a_split_chapter_whose_avif_fails_goes_out_split(tmp_path):
    fake.SCORE[0] = lambda _ref, _dec: 50.0
    ch = Chapter(tmp_path, [("001.jpg", jpeg(colour((100, 280)))), ("002.jpg", jpeg(colour((100, 280), seed=3)))])
    rec = ch.run(ch.plan(_ed(_STITCH), page_aspect=[1.4]))
    assert rec["outcome"] == "lossless"
    assert len(rec["output"]) == 4, "2 stitched pages of 2 pages each"
    assert present(rec.get("reshape"))["kind"] == "split"


@pytest.mark.parametrize(("cls", "mode"), [(images.GRAY, "L"), (images.GRAY_MARK, "RGB"), (images.TINTED, "RGB")])
@budget(load="pool")
def test_a_rendered_lossless_page_is_grayed_only_when_its_class_is_gray(tmp_path, cls, mode):
    fake.SCORE[0] = lambda _ref, _dec: 50.0
    ch = Chapter(tmp_path, [("001.jpg", jpeg(gray().convert("RGB"))), ("002.jpg", jpeg(gray(seed=4).convert("RGB")))])
    p = ch.plan(_ed({"op": "remove_rows", "page": 0, "rows": [64, 128], "cause": _U}))
    p = dataclasses.replace(p, render=[{**r, "class": cls} for r in p.render])
    assert image.output_gray(p, present(p.outcomes.avif), []), (
        "an AVIF page of a gray, gray-mark or tinted class: 4:0:0"
    )
    rec = ch.run(p)
    assert rec["outcome"] == "lossless"
    with Image.open(ch.out / "001.png") as im:
        assert im.mode == mode, "a rendered page's class is its sources': only a gray one is grayed"
    assert rec["gray"] is (cls == images.GRAY)


@budget(load="pool")
def test_strip_chapter_restitches_and_keeps_a_cover_page_first(tmp_path):
    tall = [jpeg(colour((200, 1400), seed=s)) for s in range(3)]
    members = [("000_cover.jpg", jpeg(colour((200, 300), seed=9)))] + [
        (f"{i + 1:03d}.jpg", d) for i, d in enumerate(tall)
    ]
    ch = Chapter(tmp_path, members)
    p = ch.plan(layout="strip")
    rec = ch.run(p)
    assert present(p.edits["strip"])["pages"][0]["name"] == "001.jpg", "the cover-named page is not in the strip"
    names = [o["name"] for o in rec["output"]]
    assert names[0] == "000_cover.avif"
    assert names[1:] == [f"{n:03d}.avif" for n in range(1, len(names))]
    heights = [Image.open(ch.rendered_dir / f"{n:03d}.png").height for n in range(1, len(names))]
    assert sum(heights) == 4200, "cut into 1500-5000 px pages"
    assert all(1500 <= h <= 5000 for h in heights), "cut into 1500-5000 px pages"


@budget(load="pool")
def test_strip_removed_rows_are_cut_out(tmp_path):
    ch = Chapter(tmp_path, [(f"{i:03d}.jpg", jpeg(colour((200, 1400), seed=i))) for i in range(1, 4)])
    p = ch.plan(_ed({"op": "remove_rows", "page": 2, "rows": [1100, 1400], "cause": _U}), layout="strip")
    assert present(p.edits["strip"])["kept"] == [(0, 3900)]
    assert present(p.edits["strip"])["cuts"][-1] == 3900


@budget(load="pool")
def test_a_split_chapter_without_a_page_aspect_takes_the_height_its_images_imply(tmp_path):
    ch = Chapter(tmp_path, [("001.jpg", jpeg(colour((100, 140)))), ("002.jpg", jpeg(colour((100, 420), seed=3)))])
    p = ch.plan(_ed(_STITCH))
    assert len(p.render) == 4, "the smallest image is 1 page: the 420 px one holds 3"


@budget(load="pool")
def test_a_split_chapter_is_cut_at_the_series_page_aspect(tmp_path):
    ch = Chapter(tmp_path, [("001.jpg", jpeg(colour((100, 280)))), ("002.jpg", jpeg(colour((100, 280), seed=3)))])
    p = ch.plan(_ed(_STITCH), page_aspect=[1.4])
    rec = ch.run(p)
    assert present(rec.get("reshape"))["kind"] == "split", "2 stitched pages of 2 pages each"
    assert len(rec["output"]) == 4, "2 stitched pages of 2 pages each"


RED = (255, 0, 0)


def banded(size, band_h, where, seed=1):
    """Return a colour image of `size` with a red band `band_h` rows tall stitched onto its top or bottom."""
    w, h = size
    im = Image.new("RGB", (w, h + band_h), RED)
    im.paste(colour(size, seed=seed), (0, band_h if where == "top" else 0))
    return im


def red_rows(path):
    """Return how many rows of a rendered page are the band's red."""
    a = np.asarray(Image.open(path).convert("RGB"), np.int16)
    return int(((a[:, :, 0] > 200) & (a[:, :, 1] < 60) & (a[:, :, 2] < 60)).all(axis=1).sum())


def rendered(ch, chapter_plan):
    """Render the plan's pages (image.render) and return their paths."""
    src = image.sources(chapter_plan, ch.x, {}, ch.root / "sources")
    return image.render(chapter_plan, src, ch.rendered_dir, runs=1, each=map)


@budget(load="pool")
def test_a_split_chapter_with_no_drop_or_band_keeps_its_whole_stack_as_today(tmp_path):
    ch = Chapter(tmp_path, [("001.png", png(colour((100, 280)))), ("002.png", png(colour((100, 280), seed=3)))])
    st = present(ch.plan(_ed(_STITCH), page_aspect=[1.4]).edits["split"])
    assert st["kept"] == [[0, 560]], "no row of a split chapter is left out without a drop or a band"
    assert st["cuts"] == [0, 140, 280, 420, 560], "each image into its 2 pages"


@budget(load="pool")
def test_a_split_chapter_leaves_a_dropped_image_out_of_the_stack(tmp_path):
    ch = Chapter(tmp_path, [("001.png", png(colour((100, 280)))), ("002.png", png(colour((100, 280), seed=3)))])
    p = ch.plan(_ed(_STITCH, {"op": "remove_page", "page": 0, "cause": _U}), page_aspect=[1.4])
    st = present(p.edits["split"])
    assert [q["name"] for q in st["pages"]] == ["002.png"], "a dropped image is not in the stack"
    assert st["cuts"] == [0, 140, 280], "the image left is cut into its 2 pages"


@pytest.mark.parametrize(
    ("where", "rows", "kept"),
    [("top", [0, 40], [[40, 600]]), ("bottom", [280, 320], [[0, 280], [320, 600]])],
)
@budget(load="pool")
def test_a_split_chapter_takes_a_band_out_before_its_image_is_cut(tmp_path, where, rows, kept):
    first = banded((100, 280), 40, where)
    ch = Chapter(tmp_path, [("001.png", png(first)), ("002.png", png(colour((100, 280), seed=3)))])
    p = ch.plan(_ed(_STITCH, {"op": "remove_rows", "page": 0, "rows": rows, "cause": _U}), page_aspect=[1.4])
    st = present(p.edits["split"])
    assert st["kept"] == kept, "the band's rows are left out of the stack"
    assert st["cuts"] == [0, 140, 280, 420, 560], "the banded image is cut as its 2 pages, without the band"
    paths = rendered(ch, p)
    assert len(paths) == 4, "2 pages per image"
    assert [red_rows(x) for x in paths] == [0, 0, 0, 0], "no row of the band is on a page"
    assert [Image.open(x).height for x in paths] == [140, 140, 140, 140], "every page at the page height"


@budget(load="pool")
def test_a_band_on_an_image_narrower_than_the_chapter_ends_at_that_image(tmp_path):
    first = banded((70, 206), 17, "top")  # 70 x 223, laid 319 rows tall at width 100
    rest = [(f"00{n}.png", png(colour((100, 280), seed=n))) for n in (2, 3)]  # width 100 is the chapter's
    ch = Chapter(tmp_path, [("001.png", png(first)), *rest])
    p = ch.plan(_ed(_STITCH, {"op": "remove_rows", "page": 0, "rows": [0, 17], "cause": _U}), page_aspect=[1.4])
    st = present(p.edits["split"])
    assert st["kept"] == [[24, 879]], "the crop ends where the image ends: no row of the next image is lost or doubled"
    assert st["cuts"][-1] == 855, "the cuts count the kept rows only"


@budget(load="pool")
def test_a_split_chapter_dropping_every_image_needs_a_human(tmp_path):
    ch = Chapter(tmp_path, [("001.png", png(colour((100, 280)))), ("002.png", png(colour((100, 280), seed=3)))])
    with pytest.raises(plan.NeedsHuman, match=plan.DROPS_EVERY_PAGE):
        ch.plan(
            _ed(
                _STITCH,
                {"op": "remove_page", "page": 0, "cause": _U},
                {"op": "remove_page", "page": 1, "cause": _U},
            ),
            page_aspect=[1.4],
        )


@pytest.mark.parametrize(
    ("ops", "why"),
    [
        ([{"op": "merge", "page": 0, "sliver": 1, "cause": _SLICE}], "cannot hold both divide and merge"),
    ],
)
@budget(load="pool")
def test_a_split_edit_convert_cannot_apply_is_malformed(tmp_path, ops, why):
    ch = Chapter(tmp_path, [("001.png", png(colour((100, 280)))), ("002.png", png(colour((100, 280), seed=3)))])
    with pytest.raises(edit.EditError, match=why):
        ch.plan(_ed(_STITCH, *ops), page_aspect=[1.4])


@budget(load="pool")
def test_a_band_crop_that_keeps_no_row_of_a_wide_image_is_malformed(tmp_path):
    wide = ("001.png", png(colour((400, 100))))  # laid 25 rows tall at the chapter's width 100
    rest = [(f"00{n}.png", png(colour((100, 280), seed=n))) for n in (2, 3)]
    ch = Chapter(tmp_path, [wide, *rest])
    with pytest.raises(edit.EditError, match="leaves no row of the stack"):
        ch.plan(_ed(_STITCH, {"op": "remove_rows", "page": 0, "rows": [1, 100], "cause": _U}), page_aspect=[1.4])


@budget(load="pure")
def test_a_cover_inside_the_chapter_is_a_name_problem():
    names = pages.target_names([("a.jpg", images.JPEG), ("Ch1_cover.jpg", images.JPEG), ("b.jpg", images.JPEG)])
    assert pages.name_problems(names) == ["the renamed pages sort differently by natural and by plain order"]
    leading = pages.target_names([("cover.jpg", images.JPEG), ("a.jpg", images.JPEG)])
    assert leading == ["000-cover.jpg", "001.jpg"], "a leading cover is fine"
    assert pages.name_problems(leading) == [], "a leading cover is fine"


@budget(load="fs")
@pytest.mark.parametrize("join", [[[0, 0]], [[0, 1], [1, 0]], [[0, 1], [0, 2]], [[0, 2], [1, 2]]])
def test_join_pairs_that_do_not_chain_are_refused(tmp_path, join):
    ch = Chapter(tmp_path, [(f"{i:03d}.jpg", jpeg(colour(seed=i))) for i in range(3)])
    ops = [{"op": "merge", "page": a, "sliver": b, "cause": _SLICE} for a, b in join]
    with pytest.raises(edit.EditError):
        ch.plan(_ed(*ops))


@budget(load="pool")
def test_a_join_of_a_dropped_or_cover_page_is_refused(tmp_path):
    ch = Chapter(
        tmp_path,
        [("000_cover.jpg", jpeg(colour(seed=9)))] + [(f"{i:03d}.jpg", jpeg(colour(seed=i))) for i in range(1, 3)],
    )
    with pytest.raises(edit.EditError, match="cover-named"):
        ch.plan(_ed({"op": "merge", "page": 0, "sliver": 1, "cause": _SLICE}))
    with pytest.raises(edit.EditError):
        ch.plan(
            _ed({"op": "remove_page", "page": 1, "cause": _U}, {"op": "merge", "page": 1, "sliver": 2, "cause": _SLICE})
        )


@budget(load="pool")
@pytest.mark.parametrize(
    ("ops", "match"),
    [
        ([{"op": "remove_page", "page": 0, "cause": _U}], "cover-named"),
        ([{"op": "remove_rows", "page": 0, "rows": [100, 128], "cause": _U}], "cover-named"),
        (
            [
                {"op": "remove_page", "page": 1, "cause": _U},
                {"op": "remove_rows", "page": 1, "rows": [100, 128], "cause": _U},
            ],
            "removed page 1",
        ),
        ([{"op": "remove_rows", "page": 1, "rows": [0, 129], "cause": _U}], "out of bounds"),
    ],
)
def test_a_drop_or_band_the_junk_stage_never_writes_is_refused(tmp_path, ops, match):
    members = [("000_cover.jpg", jpeg(colour(seed=9))), ("001.jpg", jpeg(colour())), ("002.jpg", jpeg(colour(seed=3)))]
    ch = Chapter(tmp_path, members)
    with pytest.raises(edit.EditError, match=match):
        ch.plan(_ed(*ops))


@budget(load="pool")
def test_removed_rows_past_the_end_of_the_strip_are_refused(tmp_path):
    ch = Chapter(tmp_path, [(f"{i:03d}.jpg", jpeg(colour((200, 1400), seed=i))) for i in range(1, 4)])
    with pytest.raises(edit.EditError, match="out of bounds"):
        ch.plan(_ed({"op": "remove_rows", "page": 2, "rows": [1100, 1500], "cause": _U}), layout="strip")


@budget(load="pool")
def test_removed_rows_of_a_strip_chapter_with_only_a_cover_page_are_refused(tmp_path):
    ch = Chapter(tmp_path, [("000_cover.jpg", jpeg(colour(seed=9)))])
    with pytest.raises(edit.EditError, match="cover-named"):
        ch.plan(_ed({"op": "remove_rows", "page": 0, "rows": [0, 100], "cause": _U}), layout="strip")


@budget(load="pool")
def test_a_page_in_3_pieces_joins_its_2_pairs_into_1_page(tmp_path):
    ch = Chapter(tmp_path, [(f"{i:03d}.jpg", jpeg(colour((96, 40), seed=i))) for i in range(3)])
    p = ch.plan(
        _ed(
            {"op": "merge", "page": 0, "sliver": 1, "cause": _SLICE},
            {"op": "merge", "page": 1, "sliver": 2, "cause": _SLICE},
        )
    )
    assert [r["src"] for r in p.render] == [["001.jpg", "002.jpg", "003.jpg"]]


# ---------------------------------------------------------------- blanks of logos and badges

BOX, FILL = [10, 10, 40, 30], [200, 30, 30]
BLANK = _ed({"op": "blank", "page": 0, "box": BOX, "fill": FILL, "cause": _U})


def filled(path, box=BOX, fill=FILL):
    """Return whether box of the PNG at path is exactly fill."""
    with Image.open(path) as im:
        a = np.asarray(im.convert("RGB"))
    x0, y0, x1, y1 = box
    return bool((a[y0:y1, x0:x1] == fill).all())


@budget(load="pool")
@pytest.mark.parametrize(
    ("ops", "match"),
    [
        (
            [
                {"op": "remove_page", "page": 1, "cause": _U},
                {"op": "blank", "page": 1, "box": BOX, "fill": FILL, "cause": _U},
            ],
            "removed page 1",
        ),
        ([{"op": "blank", "page": 0, "box": BOX, "fill": FILL, "cause": _U}], "cover-named"),
        ([{"op": "blank", "page": 1, "box": [0, 0, 97, 10], "fill": FILL, "cause": _U}], "out of bounds"),
    ],
)
def test_a_blank_that_cannot_apply_is_refused(tmp_path, ops, match):
    ch = Chapter(tmp_path, [("000_cover.jpg", jpeg(colour(seed=9))), ("001.jpg", jpeg(colour()))])
    with pytest.raises(edit.EditError, match=match):
        ch.plan(_ed(*ops))


@budget(load="pool")
def test_2_overlapping_blanks_on_1_page_are_painted_in_order(tmp_path):
    ch = Chapter(tmp_path, [("001.jpg", jpeg(colour()))])
    second = {"op": "blank", "page": 0, "box": [20, 20, 50, 40], "fill": [0, 0, 255], "cause": _U}
    p = ch.plan(_ed(*BLANK["ops"], second))
    blanked = image.paint_pages(
        p, ch.x, tmp_path / "blank", each=lambda fn, names: image.on_pages(fn, names, workers=2)
    )
    assert list(blanked) == ["001.jpg"], "1 PNG per blanked page"
    assert filled(blanked["001.jpg"], [10, 10, 40, 20]), "the first box where the second does not cover it"
    assert filled(blanked["001.jpg"], [20, 20, 50, 40], [0, 0, 255]), "the second box painted over the first"


@budget(load="pool")
def test_infills_of_several_pages_are_painted_as_1_after_another(tmp_path):
    """Page 1 has 2 overlapping infills and ends last; every page is the serial painting, in the plan's order."""
    later_done = threading.Event()

    def fill(patch, _mask):
        return np.full_like(patch, int(patch.sum()) % 251)  # the 2nd box's fill depends on the 1st's

    def fake_inpaint(patch, mask):
        if np.array_equal(patch, sources[0]):
            assert later_done.wait(5), "page 3 is painted while page 1 is"
        elif np.array_equal(patch, sources[2]):
            later_done.set()
        return fill(patch, mask)

    ch = Chapter(tmp_path, [(f"{i:03d}.png", png(colour(seed=i))) for i in range(1, 4)])
    sources = [np.asarray(colour(seed=i)) for i in range(1, 4)]
    boxes = [(0, BOX), (0, [20, 20, 50, 40]), (1, BOX), (2, BOX)]
    masks = [images.mask_text(np.ones((y1 - y0, x1 - x0), bool)) for _, (x0, y0, x1, y1) in boxes]
    ops = [
        {"op": "infill", "page": page, "box": box, "mask": mask, "cause": _U}
        for (page, box), mask in zip(boxes, masks, strict=True)
    ]
    painted = image.paint_pages(
        ch.plan(_ed(*ops)),
        ch.x,
        tmp_path / "painted",
        inpainter=fake_inpaint,
        each=lambda fn, names: image.on_pages(fn, names, workers=4),
    )
    want = list(sources)
    for (page, box), mask in zip(boxes, masks, strict=True):
        want[page] = images.inpaint_blank(want[page], box, mask, fill)
    assert list(painted) == ["001.png", "002.png", "003.png"], "the plan's order, whichever page ends first"
    for path, page in zip(painted.values(), want, strict=True):
        with Image.open(path) as got:
            assert np.array_equal(np.asarray(got), page), path.name


@budget(load="pool")
def test_a_masked_blank_is_inpainted_as_paint_blank_paints_it(tmp_path):
    def fake_inpaint(patch_rgb, patch_mask):
        out = patch_rgb.copy()
        out[patch_mask] = np.round(patch_rgb[~patch_mask].mean(axis=0)).astype(np.uint8)
        return out

    ch = Chapter(tmp_path, [("001.jpg", jpeg(colour()))])
    mask = np.zeros((20, 30), bool)
    mask[5:15, 5:25] = True
    text = images.mask_text(mask)
    p = ch.plan(_ed({"op": "infill", "page": 0, "box": BOX, "mask": text, "cause": _U}))
    blanked = image.paint_pages(
        p,
        ch.x,
        tmp_path / "blank",
        inpainter=fake_inpaint,
        each=lambda fn, names: image.on_pages(fn, names, workers=2),
    )
    with Image.open(ch.x / "001.jpg") as src, Image.open(blanked["001.jpg"]) as got:
        want = images.inpaint_blank(np.asarray(src.convert("RGB")), BOX, text, fake_inpaint)
        assert np.array_equal(np.asarray(got.convert("RGB")), want), "convert inpaints the infill under its mask"


@budget(load="pool")
def test_a_flat_masked_blank_is_filled_under_its_mask(tmp_path):
    ch = Chapter(tmp_path, [("001.jpg", jpeg(colour()))])
    mask = np.zeros((20, 30), bool)
    mask[5:15, 5:25] = True
    text = images.mask_text(mask)
    p = ch.plan(_ed({"op": "blank", "page": 0, "box": BOX, "fill": FILL, "mask": text, "cause": _U}))
    blanked = image.paint_pages(
        p, ch.x, tmp_path / "blank", each=lambda fn, names: image.on_pages(fn, names, workers=2)
    )
    with Image.open(ch.x / "001.jpg") as src, Image.open(blanked["001.jpg"]) as got:
        want = images.paint_blank(np.asarray(src.convert("RGB")), BOX, FILL, text, flat=True)
        assert np.array_equal(np.asarray(got.convert("RGB")), want), "convert fills a shape blank under its mask"


@budget(load="pool")
def test_a_blank_makes_its_chapter_render_from_the_blanked_page(tmp_path):
    ch = Chapter(tmp_path, [("001.jpg", jpeg(colour())), ("002.jpg", jpeg(colour(seed=4)))])
    p = ch.plan(BLANK)
    assert p.render, "a blank makes the chapter render"
    rec = ch.run(p)
    assert rec["outcome"] == "avif"
    assert rec["blanked"] == ["001.jpg"]
    assert filled(ch.rendered_dir / "001.png"), "the render reads the blanked page"


@budget(load="pool")
def test_a_blank_survives_the_lossless_outcome(tmp_path):
    fake.SCORE[0] = lambda _ref, _dec: 50.0
    ch = Chapter(tmp_path, [("001.jpg", jpeg(colour()))])
    rec = ch.run(ch.plan(BLANK))
    assert rec["outcome"] == "lossless"
    assert rec["blanked"] == ["001.jpg"], "the rendered lossless outcome stores the blank"
    assert filled(ch.out / "001.png"), "the mark stays blanked"


@budget(load="pool")
def test_a_lossy_webp_chapter_with_a_blank_is_blanked(tmp_path):
    ch = Chapter(tmp_path / "w", [("001.webp", webp(colour()))])
    rec = ch.run(ch.plan(BLANK))
    assert rec["outcome"] == "avif", "a blank renders, so the chapter is no longer left untouched"
    assert rec["blanked"] == ["001.webp"]


@budget(load="pool")
def test_a_rendered_chapter_is_rendered_from_its_blanked_page(tmp_path):
    ch = Chapter(tmp_path, [("001.jpg", jpeg(colour())), ("002.jpg", jpeg(colour(seed=4)))])
    rec = ch.run(ch.plan(_ed(*BLANK["ops"], {"op": "remove_rows", "page": 0, "rows": [100, 128], "cause": _U})))
    assert rec["outcome"] == "avif"
    assert rec["blanked"] == ["001.jpg"]
    assert filled(ch.rendered_dir / "001.png"), "the render reads the blanked page"


@budget(load="pool")
def test_a_rendered_chapter_whose_avif_fails_keeps_its_logo_blanked(tmp_path):
    fake.SCORE[0] = lambda _ref, _dec: 50.0
    ch = Chapter(tmp_path, [("001.jpg", jpeg(colour())), ("002.jpg", jpeg(colour(seed=4)))])
    rec = ch.run(ch.plan(_ed(*BLANK["ops"], {"op": "remove_rows", "page": 0, "rows": [100, 128], "cause": _U})))
    assert rec["outcome"] == "lossless"
    assert rec["blanked"] == ["001.jpg"], "a rendered lossless outcome applies the blanks"
    assert filled(ch.out / "001.png"), "the logo stays blanked"


@budget(load="pool")
def test_a_strip_chapter_is_blanked_before_it_is_stacked(tmp_path):
    ch = Chapter(tmp_path, [(f"{i:03d}.jpg", jpeg(colour((200, 1400), seed=i))) for i in range(1, 4)])
    p = ch.plan(_ed({"op": "blank", "page": 1, "box": [10, 10, 40, 30], "fill": FILL, "cause": _U}), layout="strip")
    rec = ch.run(p)
    assert rec["blanked"] == ["002.jpg"]
    top = present(p.edits["strip"])["pages"][1]["top"]  # page 002 starts here in the stacked strip
    with Image.open(ch.rendered_dir / "001.png") as first:
        h = first.height
    assert top + 30 <= h
    assert filled(ch.rendered_dir / "001.png", [10, top + 10, 40, top + 30])


@budget(load="pool")
def test_a_blanked_page_keeps_its_alpha(tmp_path):
    im = colour().convert("RGBA")
    im.putalpha(128)
    ch = Chapter(tmp_path, [("001.png", png(im))])
    p = ch.plan(_ed({"op": "blank", "page": 0, "box": BOX, "fill": FILL, "cause": _U}))
    blanked = image.paint_pages(
        p, ch.x, tmp_path / "blank", each=lambda fn, names: image.on_pages(fn, names, workers=2)
    )
    with Image.open(blanked["001.png"]) as out:
        assert out.mode == "RGBA", "alpha kept"
        assert out.getchannel("A").getextrema() == (128, 128), "alpha kept"
    assert filled(blanked["001.png"])


@budget(load="pure")
def test_a_luma_check_refuses_pages_that_differ_only_in_alpha():
    page = gray()
    opaque = page.convert("LA")
    holed = page.convert("LA")
    a = np.full((page.height, page.width), 255, np.uint8)
    a[:32] = 0
    holed.putalpha(Image.fromarray(a))
    assert pages.pixels_match(png(opaque), png(opaque), "luma")[0], "the same gray page with its alpha matches"
    assert not pages.pixels_match(png(opaque), png(holed), "luma")[0], (
        "a lossless page whose alpha changed is not lossless: the luma check compares alpha too"
    )


# ---------------------------------------------------------------- page modes: the lossless and AVIF decisions
# Each mode's planned class, jpeg_feed and the route it reaches, then the tool, its arguments, jpeg_gray, keep_icc and
# the verify mode convert.image gives it. The fakes do not run the real tools: what those make of these arguments is not
# tested here.


def _matrix_colour():
    return fx.webtoon_page((96, 128), seed=3)


def _matrix_gray():
    return fx.manga_page((96, 128), seed=2, noise=3).convert("L")


def _gray16():
    a = np.asarray(_matrix_gray()).astype(np.uint16) * 257
    im = Image.fromarray(a)  # uint16 gray: Pillow's I;16
    assert im.mode == "I;16", im.mode
    return png(im)


def _transparent(im):
    """Return im with rows 0-31 fully transparent over black and rows 32-47 half transparent."""
    a = np.full(im.size[::-1], 255, np.uint8)
    rgb = np.asarray(im).copy()
    a[:32], a[32:48] = 0, 128
    rgb[:32] = 0
    return Image.merge("LA" if im.mode == "L" else "RGBA", [*Image.fromarray(rgb).split(), Image.fromarray(a)])


def _gray_icc():
    return (fx.PAGE_FIX / "icc_gray_azumi.icc").read_bytes()


# mode: (page bytes, extension, class, jpeg_feed, jpeg_gray,
#        AVIF (--yuv, what avifenc reads: "jpeg" the page itself, "ref" our decode, "gray" its gray version),
#        lossless (tool, its arguments before the output, the verify mode))
MATRIX = {
    "cmyk-jpeg-colour": (
        lambda: fx.jpeg(_matrix_colour().convert("CMYK")),
        ".jpg",
        images.COLOUR,
        False,
        False,
        ("444", "ref"),
        ("jpegtran", ["-copy", "none", "-optimize", "-progressive"], "exact"),
    ),
    "cmyk-jpeg-gray": (
        lambda: fx.jpeg(_matrix_gray().convert("RGB").convert("CMYK")),
        ".jpg",
        images.GRAY,
        False,
        False,
        ("400", "gray"),
        ("jpegtran", ["-copy", "none", "-optimize", "-progressive"], "exact"),
    ),
    "gray-icc-l-jpeg": (
        lambda: fx.jpeg(_matrix_gray(), icc_profile=_gray_icc()),
        ".jpg",
        images.GRAY,
        False,
        True,
        ("400", "gray"),
        ("jpegtran", ["-grayscale", "-copy", "icc", "-optimize", "-progressive"], "luma"),
    ),
    "gray-icc-rgb-jpeg": (
        lambda: fx.jpeg(_matrix_colour(), icc_profile=_gray_icc()),
        ".jpg",
        images.COLOUR,
        False,
        True,
        ("420", "ref"),
        ("jpegtran", ["-copy", "icc", "-optimize", "-progressive"], "exact"),
    ),
    "gray16-png": (
        _gray16,
        ".png",
        images.GRAY,
        False,
        False,
        ("400", "gray"),
        ("oxipng", ["-o", "4", "--strip", "safe", "-t", "1"], "luma"),
    ),
    "la-transparent-png": (
        lambda: png(_transparent(_matrix_gray())),
        ".png",
        images.GRAY,
        False,
        False,
        ("400", "gray"),
        ("oxipng", ["-o", "4", "--strip", "safe", "-t", "1"], "luma"),
    ),
    "rgba-transparent-png": (
        lambda: png(_transparent(_matrix_colour())),
        ".png",
        images.COLOUR,
        False,
        False,
        ("444", "ref"),
        ("oxipng", ["-o", "4", "--strip", "safe", "-t", "1"], "exact"),
    ),
}


@budget(load="pool")
@pytest.mark.parametrize("mode", list(MATRIX))
def test_a_page_mode_gets_the_bulk_converters_lossless_and_avif_decisions(tmp_path, monkeypatch, mode):
    make, ext, cls, feed, can_gray, (yuv, reads), (tool, args, verify) = MATRIX[mode]
    data, name = make(), "001" + ext
    monkeypatch.setattr(image, "MAX_SIZE_RATIO", 100.0)  # the decisions under test, not the size gate
    ch = Chapter(tmp_path / "avif", [(name, data)])
    p = ch.plan()
    [entry] = p.pages
    assert (p.classes[name], entry["jpeg_feed"], entry["jpeg_gray"]) == (cls, feed, can_gray), (
        f"{mode}: planned class, jpeg_feed, jpeg_gray"
    )
    rec = ch.run(p)
    [enc] = calls("avifenc")
    fed = Path(enc[-2]).name
    assert rec["outcome"] == "avif", f"{mode}: AVIF at --yuv {yuv}"
    assert enc[enc.index("--yuv") + 1] == yuv, f"{mode}: AVIF at --yuv {yuv}"
    assert fed == {"jpeg": name, "ref": "001.ref.png", "gray": "001.gray.png"}[reads], f"{mode}: avifenc reads {reads}"
    assert ("--ignore-exif" in enc) == (reads == "jpeg"), f"{mode}: only a fed JPEG has its EXIF ignored"

    fake.CALLS.clear()
    fake.SCORE[0] = lambda _ref, _dec: 50.0  # every AVIF fails: the lossless path
    modes = []
    real = pages.pixels_match
    monkeypatch.setattr(pages, "pixels_match", lambda a, b, m: modes.append(m) or real(a, b, m))
    ch = Chapter(tmp_path / "lossless", [(name, data)])
    rec = ch.run(ch.plan())
    [run] = calls(tool)
    assert rec["outcome"] == "lossless"
    assert not calls({"jpegtran": "oxipng", "oxipng": "jpegtran"}[tool])
    out_flag = "-outfile" if tool == "jpegtran" else "--out"
    assert run[: run.index(out_flag)] == args, f"{mode}: {tool} {' '.join(args)}"
    assert Path(run[-1]).name == name, f"{mode}: {tool} reads the page itself (no 8-bit colour container to gray)"
    assert modes == [verify], f"{mode}: verified {verify}"


@budget(load="pure")
def test_the_cover_width_is_the_most_common_non_cover_width_first_seen_on_a_tie():
    def p(*pages):
        return page_plan([plan_page(size=(w, 10), cover=c) for w, c in pages])

    assert covers.width(p((300, True), (80, False), (90, False), (90, False))) == 90
    assert covers.width(p((80, False), (90, False))) == 80, "a tie goes to the first seen"
    assert covers.width(p((300, True))) == 300, "only cover pages: their width"


@budget(load="pure")
def test_every_cover_format_but_avif_has_its_encoder():
    assert set(covers.SAVERS) == set(plan.COVER_FORMATS) - {images.AVIF}, (
        "a volume cover matches its pages in AVIF (copied) or in a format encoded here: the 2 lists are 1"
    )


@budget(load="fs")
def test_jpeg_cover_is_saved_at_444(tmp_path):
    """covers.insert writes JPEG volume covers at 4:4:4 chroma subsampling."""
    src = jpeg(colour())
    assert images.chroma(src, images.JPEG) == "420"
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    info = covers.insert(out_dir, {"format": images.JPEG, "data": src, "width": 96})
    written = (out_dir / info["name"]).read_bytes()
    assert images.chroma(written, images.JPEG) == "444"


@budget(load="pure")
def test_tools_run_raises_tool_error_on_timeout(monkeypatch):
    """tools.run converts subprocess.TimeoutExpired into ToolError naming the timeout (no fake signal name)."""

    def hang(*args, **kwargs):
        raise subprocess.TimeoutExpired(args[0], kwargs["timeout"], stderr=b"stalled")

    monkeypatch.setattr(tools, "run", fake.REAL_RUN)
    monkeypatch.setattr(tools.subprocess, "run", hang)
    with pytest.raises(tools.ToolError, match=r"exit status 124.*timed out after 5 s; stalled") as exc_info:
        tools.run("avifenc", "in.png", "out.avif", timeout=5)
    assert "Signals." not in str(exc_info.value)


@budget(load="pure")
def test_tools_run_passes_default_timeout(monkeypatch):
    """tools.run forwards DEFAULT_TIMEOUT_S when no explicit timeout is given."""
    seen = []

    def ok(*args, **kwargs):
        seen.append(kwargs.get("timeout"))
        return subprocess.CompletedProcess(args[0], 0, b"", b"")

    monkeypatch.setattr(tools, "run", fake.REAL_RUN)
    monkeypatch.setattr(tools.subprocess, "run", ok)
    tools.run("avifenc", "--version")
    assert seen == [tools.DEFAULT_TIMEOUT_S]


@budget(load="fs")
def test_encode_page_reuses_existing_shared_ref_png(tmp_path, monkeypatch):
    """encode_page writes ref.png once into ref_dir and reuses it on subsequent qualities."""
    src = tmp_path / "001.png"
    src.write_bytes(png(colour(seed=1)))
    ref_dir = tmp_path / "ref"
    ref_dir.mkdir()
    saved = []
    real_save = images.save_png

    def spy_save(im, path):
        saved.append(Path(path))
        return real_save(im, path)

    monkeypatch.setattr(images, "save_png", spy_save)
    tool_paths = {name: str(tmp_path / name) for name in tools.NAMES}
    for q in (80, 75):
        out_dir = tmp_path / f"q{q}"
        out_dir.mkdir()
        task: image.EncodeTask = {
            "src": str(src),
            "out": str(out_dir / "001.avif"),
            "tmp": str(out_dir),
            "ref_dir": str(ref_dir),
            "fmt": images.PNG,
            "cls": images.COLOUR,
            "yuv": "444",
            "jpeg_feed": False,
            "q": q,
            "retry_q": None,
            "tools": tool_paths,
        }
        got = image.encode_page((task, q, False))
        assert Path(got["ref"]) == ref_dir / "001.ref.png"
    assert saved == [ref_dir / "001.ref.png"], "ref.png written once and reused across qualities"


@budget(load="fs")
def test_encode_page_skips_ref_rewrite_when_ref_ready(tmp_path, monkeypatch):
    """ref_ready uses src directly as reference and feed; rendered_avif sets it only on composited non-4:0:0 pages."""
    src = tmp_path / "001.png"
    src.write_bytes(png(colour(seed=2)))
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    tool_paths = {name: str(tmp_path / name) for name in tools.NAMES}
    seen_tools = []
    real_run = tools.run

    def spy_run(*args, **kw):
        seen_tools.append([str(a) for a in args])
        return real_run(*args, **kw)

    def forbidden(*_a, **_kw):
        msg = "open_image and save_png must not be called when ref_ready=True"
        raise AssertionError(msg)

    monkeypatch.setattr(tools, "run", spy_run)
    monkeypatch.setattr(images, "open_image", forbidden)
    monkeypatch.setattr(images, "save_png", forbidden)
    task: image.EncodeTask = {
        "src": str(src),
        "out": str(out_dir / "001.avif"),
        "tmp": str(out_dir),
        "ref_ready": True,
        "fmt": image.RENDERED_FMT,
        "cls": images.COLOUR,
        "yuv": "444",
        "jpeg_feed": False,
        "q": 80,
        "retry_q": 90,
        "tools": tool_paths,
    }
    got = image.encode_page((task, 80, False))
    assert got["ref"] == str(src)
    assert seen_tools[0][-2] == str(src)

    # rendered_avif omits ref_ready for a non-composited single cover page and a composited 4:0:0 gray page.
    captured_tasks: list[image.PageTask] = []

    class _SpyEncoder(image.Encoder):
        def __init__(self):
            pass

        def avif_pages(self, tasks, *, stop_on_fail=False):
            _ = stop_on_fail
            captured_tasks.extend(tasks)
            for t in tasks:
                Path(t["out"]).write_bytes(b"avif")
            return [
                {
                    "name": Path(t["src"]).name,
                    "fmt": t["fmt"],
                    "class": t["cls"],
                    "yuv": t["yuv"],
                    "jpeg_feed": t["jpeg_feed"],
                    "bytes_in": 1,
                    "q": 80,
                    "score": 90.0,
                    "bytes_out": 4,
                    "ok": True,
                    "retried": False,
                    "sec": 0.01,
                }
                for t in tasks
            ], None

    monkeypatch.undo()
    x_dir = tmp_path / "x"
    ren_dir = tmp_path / "ren"
    x_dir.mkdir()
    ren_dir.mkdir()
    (x_dir / "000_cover.png").write_bytes(png(colour(seed=3)))
    (x_dir / "001.png").write_bytes(png(colour(seed=4)))
    (x_dir / "002.png").write_bytes(png(gray(seed=5)))
    for stem in ("000_cover", "001", "002"):
        (ren_dir / f"{stem}.png").write_bytes(png(colour(seed=6)))
    ch_plan = plan.ChapterPlan(
        name="ch",
        pages=[
            {
                "name": "000_cover.png",
                "index": 0,
                "sha1": "a",
                "format": images.PNG,
                "chroma": "444",
                "jpeg_feed": False,
                "jpeg_gray": False,
                "size": (80, 120),
                "bytes": 10,
                "cover": True,
            },
            {
                "name": "001.png",
                "index": 1,
                "sha1": "b",
                "format": images.PNG,
                "chroma": "444",
                "jpeg_feed": False,
                "jpeg_gray": False,
                "size": (80, 120),
                "bytes": 10,
                "cover": False,
            },
            {
                "name": "002.png",
                "index": 2,
                "sha1": "c",
                "format": images.PNG,
                "chroma": "444",
                "jpeg_feed": False,
                "jpeg_gray": False,
                "size": (80, 120),
                "bytes": 10,
                "cover": False,
            },
        ],
        edits={
            "drop": [],
            "crop": [{"page": "001.png", "box": [0, 0, 80, 100]}, {"page": "002.png", "box": [0, 0, 80, 100]}],
            "join": [],
            "split": None,
            "strip": None,
            "blank": [],
            "lift": [],
        },
        classes={"000_cover.png": images.COLOUR, "001.png": images.COLOUR, "002.png": images.GRAY},
        layout=plan.SeriesLayout("pages", None),
        quality={"gray": 80, "colour": 80},
        render=[
            {
                "name": "000_cover",
                "parts": [("000_cover.png", None)],
                "src": ["000_cover.png"],
                "class": images.COLOUR,
                "yuv": "444",
            },
            {
                "name": "001",
                "parts": [("001.png", [0, 0, 80, 100])],
                "src": ["001.png"],
                "class": images.COLOUR,
                "yuv": "444",
            },
            {
                "name": "002",
                "parts": [("002.png", [0, 0, 80, 100])],
                "src": ["002.png"],
                "class": images.GRAY,
                "yuv": "400",
            },
        ],
    )
    routed = plan.routes(ch_plan)
    assert routed.outcomes.avif is not None
    (tmp_path / "work").mkdir()
    image.process_chapter(
        image.PageFiles.of(x_dir, [ren_dir / "000_cover.png", ren_dir / "001.png", ren_dir / "002.png"]),
        out_dir,
        work_dir=tmp_path / "work",
        encoder=_SpyEncoder(),
        chapter_plan=routed,
    )
    flags = {Path(t["src"]).name: t.get("ref_ready", False) for t in captured_tasks}
    assert flags == {"000_cover.png": False, "001.png": True, "002.png": False}


@budget(load="fs")
def test_encode_page_rewrites_gray_ref_even_when_ref_ready(tmp_path):
    """ref_ready never skips writing the .gray.png reference for a 4:0:0 page."""
    src = tmp_path / "001.png"
    src.write_bytes(png(colour(seed=3)))
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    tool_paths = {name: str(tmp_path / name) for name in tools.NAMES}
    task: image.EncodeTask = {
        "src": str(src),
        "out": str(out_dir / "001.avif"),
        "tmp": str(out_dir),
        "ref_ready": True,
        "fmt": image.RENDERED_FMT,
        "cls": images.GRAY_MARK,
        "yuv": "400",
        "jpeg_feed": False,
        "q": 80,
        "retry_q": 90,
        "tools": tool_paths,
    }
    got = image.encode_page((task, 80, False))
    assert Path(got["ref"]) == out_dir / "001.gray.png"
    assert Path(got["ref"]).is_file()


@budget(load="fs")
def test_strip_render_composited_outputs_clean_rgb_without_icc_or_alpha(tmp_path):
    """strip.render writes composited crop parts and strip rows as RGB with no ICC profile or transparency."""
    x_dir, crop_dir, strip_dir = tmp_path / "x", tmp_path / "crop", tmp_path / "strip"
    x_dir.mkdir()
    icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    buf = io.BytesIO()
    colour((80, 120), seed=4).convert("RGBA").save(buf, "PNG", icc_profile=icc)
    (x_dir / "001.png").write_bytes(buf.getvalue())

    crop_out = strip.render(
        [{"name": "001", "parts": [("001.png", [0, 0, 80, 100])]}],
        x_dir,
        crop_dir,
    )
    strip_out = strip.render(
        [{"name": "001", "rows": [0, 100]}],
        x_dir,
        strip_dir,
        strip={"width": 80, "pages": [{"name": "001.png", "top": 0, "th": 120}], "kept": [[0, 120]]},
    )
    for out in (*crop_out, *strip_out):
        with Image.open(out) as im:
            assert im.mode == "RGB"
            assert "icc_profile" not in im.info
            assert "transparency" not in im.info


@budget(load="pure")
def test_pixels_match_exact_vs_luma_and_ycbcr_native_luma_and_page_reuse():
    """Checks pixels_match exact tolerance=0, luma vs exact mode, YCbCr native luma, and Page reuse."""
    base = Image.new("RGB", (8, 8), (100, 100, 100))
    plus1 = Image.new("RGB", (8, 8), (101, 101, 101))
    tinted = Image.new("RGB", (8, 8), (110, 96, 96))  # same luma ~100, different RGB chroma
    p_base, p_plus1, p_tinted = pages.Page(png(base)), pages.Page(png(plus1)), pages.Page(png(tinted))

    assert pages.pixels_match(p_base, p_plus1, "exact") == (False, 1), "exact mode rejects diff=1"
    assert pages.pixels_match(p_base, p_plus1, "luma") == (True, 1), "luma mode allows diff <= LUMA_TOLERANCE"
    ok_exact, diff_exact = pages.pixels_match(p_base, p_tinted, "exact")
    assert ok_exact is False
    assert diff_exact is not None
    assert diff_exact >= 10
    ok_luma, diff_luma = pages.pixels_match(p_base, p_tinted, "luma")
    assert ok_luma is True
    assert diff_luma is not None
    assert diff_luma <= pages.LUMA_TOLERANCE

    # YCbCr JPEG original vs grayscale JPEG (exact stored Y plane) vs PNG (falls back to LUMA_TOLERANCE)
    ycc_jpg = fx.jpeg(base)
    gray_jpg = fx.jpeg(base.convert("L"))
    assert pages.pixels_match(ycc_jpg, gray_jpg, "luma")[0] is True
    assert pages.pixels_match(ycc_jpg, png(plus1), "luma")[0] is True


@budget(load="pure")
def test_has_colour_distinguishes_colour_gray_and_transparent_rgba():
    """Verifies has_colour returns True for colour pages and False for gray or transparent-colour-on-white."""
    assert pages.has_colour(pages.Page(png(colour(seed=1)))) is True
    assert pages.has_colour(pages.Page(png(Image.new("L", (32, 32), 128)))) is False
    # Transparent red pixels composited onto white (alpha=0) become white (gray), not colour
    trans = Image.new("RGBA", (32, 32), (255, 0, 0, 0))
    assert pages.has_colour(pages.Page(png(trans))) is False


@budget(load="fs")
def test_target_names_name_problems_and_extract_members_edge_cases(tmp_path):
    """Checks backslash stems, cover prefixing, unknown ext, 5-dup cap, and nested/existing extract_members."""
    assert pages.target_names([("dir\\000_cover.jpg", images.JPEG), ("1.jpg", images.JPEG)]) == [
        "000_cover.jpg",
        "001.jpg",
    ]
    assert pages.target_names([("000a_cover.jpg", images.JPEG), ("1.jpg", images.JPEG)]) == [
        "000a_cover.jpg",
        "001.jpg",
    ]
    assert pages.target_names([("Ch1_cover.jpg", images.JPEG), ("1.jpg", images.JPEG)]) == [
        "000-Ch1_cover.jpg",
        "001.jpg",
    ]
    assert pages.target_names([("1.weird", images.UNKNOWN), ("2.png", images.JPEG)]) == [
        "001.weird",
        "002.jpg",
    ]

    dups = [f"dup.{ext}" for ext in ("a", "b", "c", "d", "e", "f")]
    probs = pages.name_problems(dups)
    assert probs == ["2 pages share a name stem: dup.a, dup.b, dup.c, dup.d, dup.e"]

    cbz_path = fx.cbz(tmp_path / "in.cbz", {"001.png": png(Image.new("L", (4, 4), 100))})
    nested = tmp_path / "a" / "b"
    paths1, _members1, probs1 = pages.extract_members(cbz_path, nested)
    assert probs1 == []
    assert [p.name for p in paths1] == ["001.png"]
    # Calling again on existing x_dir succeeds (exist_ok=True)
    paths2, _members2, probs2 = pages.extract_members(cbz_path, nested)
    assert probs2 == []
    assert paths2 == paths1


@budget(load="pure")
@pytest.mark.parametrize(
    "bad_name",
    ["C:cover.jpg", "c:cover.jpg", "C:/cover.jpg", "/cover.jpg", "\\cover.jpg"],
    ids=["drive-rel", "drive-rel-lower", "drive-abs", "posix-root", "win-root"],
)
def test_name_problems_refuses_drive_and_root_anchors(bad_name):
    """name_problems refuses any page name carrying a drive or root anchor."""
    probs = pages.name_problems(["001.jpg", bad_name])
    assert probs, f"page name {bad_name!r} carries an anchor and must be refused"
    assert any("anchor" in p for p in probs), f"problem must name the anchor rule: {probs}"


@budget(load="pure")
def test_target_names_prefixed_drive_anchor_is_refused_by_name_problems():
    """A drive-anchored cover prefixed by target_names (000-C:cover.jpg) is still refused by name_problems."""
    names = pages.target_names([("C:cover.jpg", images.JPEG), ("z.jpg", images.JPEG)])
    assert names == ["000-C:cover.jpg", "001.jpg"], "target_names prefixes an out-of-order cover with its index"
    probs = pages.name_problems(names)
    assert probs, f"prefixed colon name {names!r} must still be refused"
    assert any("anchor" in p for p in probs), f"problem must name the anchor/colon rule: {probs}"


@budget(load="pure")
def test_tools_run_and_tool_error_formatting_and_timeout(monkeypatch):
    """Checks ToolError.__str__ (bytes/str/None) and tools.run subprocess args, exit, and TimeoutExpired."""
    assert "bad\ufffd" in str(tools.ToolError(1, ["x"], b"", b"bad\xff"))
    assert "stderr: oops" in str(tools.ToolError(1, ["x"], "", "oops"))
    assert "stderr: (empty)" in str(tools.ToolError(1, ["x"], None, None))

    seen: list[tuple[list[str], dict[str, object]]] = []

    def ok_run(argv, **kwargs):
        seen.append((argv, kwargs))
        return subprocess.CompletedProcess(argv, 0, b"ok", b"")

    monkeypatch.setattr(subprocess, "run", ok_run)
    res = fake.REAL_RUN(Path("bin"), 42, timeout=12)
    assert res.stdout == b"ok"
    assert seen == [(["bin", "42"], {"capture_output": True, "check": False, "timeout": 12})]

    # Non-zero exit raises ToolError
    monkeypatch.setattr(subprocess, "run", lambda argv, **_kw: subprocess.CompletedProcess(argv, 3, b"o", b"boom"))
    with pytest.raises(tools.ToolError, match="stderr: boom") as exit_exc:
        fake.REAL_RUN("bin")
    assert exit_exc.value.returncode == 3

    # Timeout with bytes stderr (invalid UTF-8), str stderr, and None stderr
    for stderr_val, expected_tail in [
        (b"partial\xff", "timed out after 5 s; partial\ufffd"),
        ("str-err", "timed out after 5 s; str-err"),
        (None, "timed out after 5 s"),
    ]:

        def raise_timeout(argv, *, _err=stderr_val, **_kwargs):
            raise subprocess.TimeoutExpired(argv, 5, output=b"out", stderr=_err)

        monkeypatch.setattr(subprocess, "run", raise_timeout)
        with pytest.raises(tools.ToolError) as exc_info:
            fake.REAL_RUN("bin", timeout=5)
        err = exc_info.value
        assert err.returncode == tools.TIMEOUT_EXIT
        assert err.cmd == ["bin"]
        assert err.output == b"out"
        assert str(err).endswith(f"stderr: {expected_tail}")


@budget(load="pool")
def test_gray_jpeg_lossless_page_is_reencoded_grayscale_smaller_with_grayed_true(tmp_path):
    """Fake jpegtran -grayscale writes a smaller 1-channel L JPEG so lossless_page keeps grayed=True and mode=luma."""
    fake.SCORE[0] = lambda _ref, _dec: 50.0
    ch = Chapter(tmp_path, [("001.jpg", jpeg(gray().convert("RGB")))])
    rec = ch.run(ch.plan())
    assert rec["outcome"] == "lossless"
    assert rec["gray"] is True
    (page_rec,) = present(rec.get("lossless_pages"))
    assert page_rec["grayed"] is True, "fake jpegtran -grayscale must shrink the JPEG so grayed stays True"
    assert page_rec["verify"] == "luma", "grayed JPEG keeps luma verification"
    assert page_rec["bytes_out"] < page_rec["bytes_in"], "1-channel grayscale JPEG is smaller than YCbCr input"
    with Image.open(ch.out / "001.jpg") as im:
        assert im.mode == "L", "output JPEG is actually 1-channel grayscale"


@pytest.mark.parametrize(
    ("ops", "pages_out"),
    [
        (
            [
                {"op": "merge", "page": 0, "sliver": 1, "cause": _SLICE},
                {"op": "merge", "page": 2, "sliver": 3, "cause": _SLICE},
            ],
            2,
        ),
        ([_reslice(3)], 3),
        ([_STITCH], 8),
        ([_STITCH, {"op": "remove_page", "page": 0, "cause": _U}], 6),
    ],
    ids=["joined-slivers", "re-sliced", "stitched", "stitched-less-a-drop"],
)
@budget(load="pool")
def test_reshaped_counts_the_pages_convert_renders_less_than_its_images(tmp_path, ops, pages_out):
    """The better-copy rule's page count is the pages convert renders: images less reshaped (SPEC "Library copies")."""
    ch = Chapter(tmp_path, [(f"{i:03d}.png", png(colour((100, 280), seed=i))) for i in range(4)])
    full = edit.validate_edit(_ed(*ops))
    assert len(ch.plan(full, page_aspect=[1.4]).render) == pages_out, "set up: what convert renders"
    dropped = sum(1 for op in full["ops"] if op["op"] == "remove_page")
    assert len(ch.measured) - plan.reshaped(ch.measured, full, [1.4]) - dropped == pages_out, (
        "reshaped: the images less the pages convert renders of them"
    )


@budget(load="fs")
def test_lossless_page_records_grayed_true_for_unshrunk_one_channel_gray_png(tmp_path):
    """A kept 1-channel L PNG that oxipng cannot shrink still records grayed=True."""
    src = tmp_path / "001.png"
    out = tmp_path / "out.png"
    tmp = tmp_path / "tmp"
    tmp.mkdir()
    src.write_bytes(png(gray((64, 64))))
    task: image.LosslessJob = {
        "src": str(src),
        "out": str(out),
        "tmp": str(tmp),
        "fmt": images.PNG,
        "cls": images.GRAY,
        "jpeg_gray": False,
        "grayable": True,
        "tools": {"avifenc": "avifenc", "jpegtran": "jpegtran", "oxipng": "oxipng"},
    }
    res = image.lossless_page(task)
    assert res["verify"] == "exact", "unshrunk PNG keeps the original bytes"
    assert res["grayed"] is True, "a kept 1-channel L PNG is already gray so grayed stays True"


@budget(load="pool")
def test_a_chapter_rendered_by_blanks_alone_names_its_reshape_blank(tmp_path):
    members = [("001.png", png(colour(seed=1))), ("002.png", png(colour(seed=2)))]
    blank = {"op": "blank", "page": 1, "box": [0, 0, 10, 10], "fill": [255, 255, 255], "cause": _U}
    p = Chapter(tmp_path, members).plan(_ed(blank))
    assert image.reshape_kind(p.edits) == "blank", "blanks alone reshape nothing: the reshape says blank, not rejoin"


# ---------------------------------------------------------------- the page workers


@budget(load="pure")
def test_results_cancels_the_queued_jobs_when_one_fails():
    failed, queued = Future(), Future()
    failed.set_exception(ValueError("broken"))
    with pytest.raises(ValueError, match="broken"):
        image.results([failed, queued])
    assert queued.cancelled(), "the queued job is cancelled, not left to run"


@budget(load="pool")
def test_results_stops_the_queue_though_a_job_before_the_failed_one_still_runs():
    """The jobs beside the failed one end once the last job is cancelled (or, when it is not, after 2 s)."""
    cancelled = threading.Event()
    ran = []

    def broken():
        msg = "broken"
        raise ValueError(msg)

    with ThreadPoolExecutor(2) as pool:
        jobs = [pool.submit(cancelled.wait, 2), pool.submit(broken), pool.submit(cancelled.wait, 2)]
        last = pool.submit(ran.append, "last")
        last.add_done_callback(lambda _job: cancelled.set())
        with pytest.raises(ValueError, match="broken"):
            image.results([*jobs, last])
        assert last.cancelled(), "the last queued job never starts"
        assert all(j.done() for j in jobs), "the running jobs are waited for"
    assert ran == [], "nothing runs afterwards"


@budget(load="pool")
def test_results_raises_the_first_error_in_the_jobs_order():
    later_failed = threading.Event()

    def first():
        later_failed.wait(5)
        msg = "first"
        raise ValueError(msg)

    def later():
        msg = "later"
        raise OSError(msg)

    with ThreadPoolExecutor(2) as pool:
        jobs = [pool.submit(first), pool.submit(later)]
        jobs[1].add_done_callback(lambda _job: later_failed.set())
        with pytest.raises(ValueError, match="first"):
            image.results(jobs)


@budget(load="pool")
def test_on_pages_runs_4_pages_at_once_and_returns_them_in_order():
    lock, four = threading.Lock(), threading.Barrier(4, timeout=5)
    running: set[int] = set()
    most, ended = [], []

    def page(i):
        with lock:
            running.add(i)
            most.append(len(running))
        four.wait()
        time.sleep(0.02 * (3 - i % 4))  # a later page ends first
        with lock:
            running.remove(i)
            ended.append(i)
        return i * 10

    assert image.on_pages(page, range(12), workers=4) == [i * 10 for i in range(12)], "the pages' order"
    assert max(most) == 4, "4 pages at once, never more"
    assert ended != sorted(ended), "the pages ended in another order"


@budget(load="pool")
def test_on_pages_stops_at_a_later_pages_error():
    """Page 2 of 12 fails: no queued page starts but those a freed thread took first, and the running ones end."""
    started, ended = [], []

    def page(i):
        started.append(i)
        if i == 1:
            msg = "inpaint model missing"
            raise FileNotFoundError(msg)
        time.sleep(0.5)
        ended.append(i)

    with pytest.raises(FileNotFoundError, match=r"^inpaint model missing$"):
        image.on_pages(page, range(12), workers=4)
    assert sorted([*ended, 1]) == sorted(started), "every running page ended before the error came out"
    assert len(started) <= 5, "the queued pages are cancelled; the failed page's thread may take 1 more first"


@pytest.mark.parametrize("kind", ["strip", "crop and join", "split"])
@budget(load="pool")
def test_a_render_in_8_runs_writes_the_files_of_1_run(tmp_path, kind):
    if kind == "strip":
        ch = Chapter(tmp_path, [(f"{i:03d}.png", png(colour((200, 1400), seed=i))) for i in range(1, 9)])
        p = ch.plan(_ed({"op": "remove_rows", "page": 2, "rows": [1100, 1400], "cause": _U}), layout="strip")
    elif kind == "split":
        ch = Chapter(tmp_path, [(f"{i:03d}.png", png(colour((100, 280), seed=i))) for i in range(1, 7)])
        p = ch.plan(_ed(_STITCH), page_aspect=[1.4])
    else:
        ch = Chapter(tmp_path, [(f"{i:03d}.png", png(colour(seed=i))) for i in range(1, 12)])
        p = ch.plan(
            _ed(
                {"op": "remove_rows", "page": 0, "rows": [100, 128], "cause": _U},
                {"op": "merge", "page": 1, "sliver": 2, "cause": _SLICE},
            )
        )
    assert len(p.render) > 2, "enough pages for several runs"
    with fake.PicklingPool(8) as pool:
        each = image.Encoder(pool, scorer(), tool_paths()).map
        one = image.render(p, ch.x, tmp_path / "one", runs=1, each=each)
        eight = image.render(p, ch.x, tmp_path / "eight", runs=8, each=each)
    names = [f"{r['name']}.png" for r in p.render]
    assert [f.name for f in one] == [f.name for f in eight] == names, "the pages' order"
    assert [f.read_bytes() for f in one] == [f.read_bytes() for f in eight]


@budget(load="pool", seconds=20)
def test_an_undecodable_page_fails_a_render_in_the_workers_as_it_does_here(tmp_path, monkeypatch):
    ch = Chapter(tmp_path, [(f"{i:03d}.png", png(colour(seed=i))) for i in range(1, 9)])
    p = ch.plan(_ed({"op": "remove_rows", "page": 0, "rows": [100, 128], "cause": _U}))
    (ch.x / "003.png").write_bytes(b"not an image")
    with pytest.raises(OSError, match="cannot identify") as here:
        image.render(p, ch.x, tmp_path / "here", runs=1, each=map)
    jobs = []
    with fake.spawned_pool(2) as pool:
        submit = pool.submit

        def recorded(*job):
            jobs.append(submit(*job))
            return jobs[-1]

        monkeypatch.setattr(pool, "submit", recorded)
        with pytest.raises(OSError, match="cannot identify") as there:
            image.render(p, ch.x, tmp_path / "there", runs=8, each=image.Encoder(pool, scorer(), tool_paths()).map)
        assert len(jobs) == 8
        assert all(j.done() for j in jobs), "no job is left running"
    assert type(there.value) is type(here.value)


PARENT = """
import sys
from manga_pipeline.convert import image
from tests.fakes import convert as fake
image.pool(1).submit(fake.beat, sys.argv[1]).result()
"""


@budget(load="subprocess", seconds=20)
def test_a_page_worker_ends_when_its_parent_is_killed(tmp_path):
    beats = tmp_path / "beats"
    with subprocess.Popen([sys.executable, "-c", PARENT, str(beats)]) as parent:
        try:
            deadline = time.monotonic() + 15
            while not beats.exists():
                assert time.monotonic() < deadline, "the worker started"
                time.sleep(0.05)
        finally:
            parent.kill()
    time.sleep(0.5)
    size = beats.stat().st_size
    time.sleep(0.5)
    assert beats.stat().st_size == size, "the worker's job stopped with its parent"


@budget(load="pool")
def test_results_and_avif_pages_call_on_progress_on_calling_thread_and_cancel_on_error(tmp_path):
    caller = threading.get_ident()
    threads_seen: list[int] = []

    def progress():
        threads_seen.append(threading.get_ident())

    got = image.on_pages(lambda i: i * 2, range(5), workers=3, on_progress=progress)
    assert got == [0, 2, 4, 6, 8]
    assert threads_seen
    assert set(threads_seen) == {caller}, "on_progress runs strictly on the calling thread"

    started: list[int] = []

    def fail_first_and_slow(i):
        started.append(i)
        if i == 0:
            msg = "first failure"
            raise ValueError(msg)
        if i == 1:
            msg = "second failure"
            raise RuntimeError(msg)
        time.sleep(0.3)
        return i

    with pytest.raises(ValueError, match="first failure"):
        image.on_pages(fail_first_and_slow, range(8), workers=2, on_progress=progress)

    def boom():
        msg = "db died"
        raise ConnectionError(msg)

    ended: list[int] = []

    def slow(i):
        time.sleep(0.05)
        ended.append(i)
        return i

    with pytest.raises(ConnectionError, match="db died"):
        image.on_pages(slow, range(6), workers=2, on_progress=boom)
    assert len(ended) < 6, "queued jobs are cancelled when on_progress raises"

    ch = Chapter(tmp_path, [(f"{i:03d}.png", png(colour(seed=i))) for i in range(1, 3)])
    p = ch.plan(_ed())
    tasks: list[image.PageTask] = [
        {
            "src": str(ch.x / f"{i:03d}.png"),
            "out": str(tmp_path / f"{i:03d}.avif"),
            "tmp": str(tmp_path),
            "fmt": "PNG",
            "cls": "colour",
            "yuv": "444",
            "jpeg_feed": False,
            "q": 80,
            "retry_q": None,
        }
        for i in (1, 2)
    ]
    avif_threads: list[int] = []
    with fake.PicklingPool(2) as pool:
        enc = image.Encoder(
            pool, scorer(), tool_paths(), on_progress=lambda: avif_threads.append(threading.get_ident())
        )
        recs, failed = enc.avif_pages(tasks, stop_on_fail=False)
    assert failed is None
    assert len(recs) == 2
    assert not p.render
    assert avif_threads
    assert set(avif_threads) == {caller}
