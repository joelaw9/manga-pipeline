"""The review tool's recovery over the junk tables (`decision`, `sighting`, `segment`)."""

import io
import json
import zipfile
from contextlib import closing

import numpy as np
import pytest
from PIL import Image

from manga_pipeline import config, db, images
from manga_pipeline.junk import decision_store, ocr, question_store, segment
from scripts.human_review import recover

from tests import pages as fx
from tests.builders import add_series, site_cfg
from tests.timing import budget

KEY = "0f0f0f0f0f0f0f0f|0.7"


@budget(load="db")
def test_the_samples_files_are_ordered_with_library_first_for_content(tmp_path):
    cfg = site_cfg(tmp_path)
    with closing(db.connect(cfg)) as conn:
        series = add_series(conn, "S")
        with db.transaction(conn):
            conn.execute("UPDATE series SET rules_key = 'S' WHERE id = %s", (series,))
            res = decision_store.upsert(
                conn,
                decision_store.DecisionWrite(
                    series_key="S",
                    nature="content",
                    determiner="claude",
                    decided_at="2026-11-25T00:00:00+00:00",
                    keys=(decision_store.KeySpec("signature", KEY),),
                ),
            )
            assert res.decision_id is not None
            decision_id = res.decision_id
        with db.transaction(conn):
            for identity in ("c1", "c2"):
                conn.execute(
                    """INSERT INTO published_file (library_path, series_id, identity, state, origin, original)
                    VALUES (%s, %s, %s, 'confirmed', 'pipeline', %s)""",
                    (f"library/S/{identity}.cbz", series, identity, f"retention/S/{identity}.cbz"),
                )
        unit = recover.Unit(decision_id, "S", "signature", KEY, "content", "claude")
        with closing(db.read_only(cfg)) as ro, ro.transaction():
            got = recover.sources(cfg, ro, unit, [("S", "c2"), ("S", "c1")])
        local = config.to_local
        assert [(s.identity, s.kind, s.path) for s in got] == [
            ("c2", "library", local(cfg, "library/S/c2.cbz")),
            ("c2", "original", local(cfg, "retention/S/c2.cbz")),
            ("c1", "library", local(cfg, "library/S/c1.cbz")),
            ("c1", "original", local(cfg, "retention/S/c1.cbz")),
        ], "each sample's files (content: library first), once each"

        junk = unit._replace(nature="junk")
        with closing(db.read_only(cfg)) as ro, ro.transaction():
            kinds = [s.kind for s in recover.sources(cfg, ro, junk, [("S", "c2")])]
        assert "library" not in kinds, "a junk unit is not in the library files: their originals only"


@budget(load="fs")
def test_a_recovered_folder_is_replaced_whole(tmp_path, monkeypatch):
    monkeypatch.setattr(ocr, "text", lambda _im, _device, _model_dir: "scan by x")
    recoverer = recover.Recoverer(site_cfg(tmp_path, built=False), tmp_path / "review")
    unit = recover.Unit(1, "S", "signature", KEY, "content", "claude")
    source = recover.Source("S", "c1", "original", tmp_path / "c1.cbz", "strip", None)
    pos: question_store.QuestionPosition = {"chapter": 0, "page": 0, "rows": [0, 20], "box": None, "height": 20}
    found = recover.Found(
        Image.new("RGB", (40, 20), "black"),
        Image.new("RGB", (40, 60), "white"),
        pos,
        "block",
        "strip tail",
    )
    dest = recoverer.folder / "u1"
    recoverer.write(unit, dest, found, source)
    (dest / "stray.txt").write_text("from an earlier recovery", encoding="utf-8")
    meta = recoverer.write(unit._replace(determiner=decision_store.ML), dest, found._replace(note="again"), source)
    assert sorted(p.name for p in dest.iterdir()) == ["context.png", "info.json", "meta.json", "unit.png"]
    assert meta["note"] == "again"
    assert not meta["eligible_for_decided"], "an ML decision's recovered images are never eligible"
    assert json.loads((dest / "info.json").read_text(encoding="utf-8"))["text"] == "scan by x"
    assert [p.name for p in recoverer.folder.iterdir()] == ["u1"]


@budget(load="db")
def test_a_unit_no_file_shows_is_not_recovered(tmp_path):
    cfg = site_cfg(tmp_path)
    recoverer = recover.Recoverer(cfg, tmp_path / "review")
    outcome = recoverer.recover(
        recover.Unit(1, "S", "signature", KEY, "content", "claude"), [], use_suwayomi=False, force=False
    )
    assert outcome == recover.Outcome(ok=False, note="no chapter file of the unit was found")
    assert not recoverer.folder.exists()


def _segment_cbz(cbz_path, work, *, layout, aspects=None):
    work.mkdir()
    paths, names, sizes = [], [], []
    with zipfile.ZipFile(cbz_path) as z:
        for name in sorted(z.namelist()):
            p = work / name
            p.write_bytes(z.read(name))
            with Image.open(p) as im:
                sizes.append(im.size)
            paths.append(p)
            names.append(name)
    return segment.segment_chapter(paths, names, sizes, layout=layout, aspects=aspects)


@budget(load="fs")
def test_recover_find_recovers_strip_block_and_pages_band_units(tmp_path):
    """`recover.find` matches `block` and `page_end` units whose `page_index` is None."""
    # Pages-layout chapter with a warning banner (`page_end='top'`) on page 0.
    banded = fx.stack(fx.warning_banner(), (40, 600), fx.manga_page((600, 840), seed=1, noise=3))
    pages_cbz = tmp_path / "pages.cbz"
    with zipfile.ZipFile(pages_cbz, "w") as z:
        for i in range(4):
            im = banded if i == 0 else fx.manga_page((600, 852), seed=10 + i, noise=3)
            buf = io.BytesIO()
            im.save(buf, format="PNG")
            z.writestr(f"{i:03d}.png", buf.getvalue())
    pseg = _segment_cbz(pages_cbz, tmp_path / "pwork", layout="pages", aspects=[1.42])
    band_unit = next(u for u in pseg.units if u["page_end"] == "top" and u["pages"][0]["page"] == 0)
    assert band_unit["page_index"] is None
    band_sig = band_unit["signature"]
    assert band_sig is not None
    p_found = recover.find(
        recover.Source("S", "c1", "original", pages_cbz, "pages", [1.42]),
        recover.Unit(1, "S", "signature", band_sig, "junk", "human"),
    )
    assert p_found is not None
    assert p_found.unit_kind == "page_end"
    assert p_found.position["page"] == 0

    # Strip-layout chapter with 2 separated blocks on page 0.
    arr = np.full((1200, 600, 3), 255, dtype=np.uint8)
    arr[50:250, 50:550] = np.random.default_rng(7).integers(0, 255, (200, 500, 3), dtype=np.uint8)
    arr[400:1100, 50:550] = np.random.default_rng(8).integers(0, 255, (700, 500, 3), dtype=np.uint8)
    strip_cbz = tmp_path / "strip.cbz"
    with zipfile.ZipFile(strip_cbz, "w") as z:
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format="PNG")
        z.writestr("000.png", buf.getvalue())
    sseg = _segment_cbz(strip_cbz, tmp_path / "swork", layout="strip")
    blk = next(u for u in sseg.units if u["kind"] == "block" and u["signature"] is not None)
    assert blk["page_index"] is None
    blk_sig = blk["signature"]
    assert blk_sig is not None
    assert not images.unsignable(images.sig_from_str(blk_sig))
    s_found = recover.find(
        recover.Source("S", "c2", "original", strip_cbz, "strip", None),
        recover.Unit(2, "S", "signature", blk_sig, "junk", "human"),
    )
    assert s_found is not None
    assert s_found.unit_kind in ("block", "page_end")
    assert s_found.unit.height > 0
    assert s_found.context.height > 0


@budget(load="db")
def test_contains_junk_sources_append_library_files_after_all_originals(tmp_path):
    cfg = site_cfg(tmp_path)
    with closing(db.connect(cfg)) as conn:
        sid = add_series(conn, "S")
        with db.transaction(conn):
            conn.execute("UPDATE series SET rules_key = 'S' WHERE id = %s", (sid,))
            for i in range(1, 6):
                conn.execute(
                    """INSERT INTO published_file (library_path, series_id, identity, state, origin, original)
                    VALUES (%s, %s, %s, 'confirmed', 'pipeline', %s)""",
                    (f"library/S/c{i}.cbz", sid, f"c{i}", f"retention/S/c{i}.cbz"),
                )
        unit = recover.Unit(1, "S", "signature", KEY, "contains junk", "claude")
        samples = [("S", f"c{i}") for i in range(1, 6)]
        with closing(db.read_only(cfg)) as ro, ro.transaction():
            got = recover.sources(cfg, ro, unit, samples)
    assert [s.kind for s in got[:5]] == ["original"] * 5
    assert [s.kind for s in got[5:]] == ["library"] * 5


@budget(load="fs")
def test_recover_write_restores_previous_folder_when_second_rename_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(ocr, "text", lambda _im, _device, _model_dir: "txt")
    recoverer = recover.Recoverer(site_cfg(tmp_path, built=False), tmp_path / "review")
    unit = recover.Unit(1, "S", "signature", KEY, "content", "claude")
    source = recover.Source("S", "c1", "original", tmp_path / "c1.cbz", "strip", None)
    pos: question_store.QuestionPosition = {"chapter": 0, "page": 0, "rows": [0, 20], "box": None, "height": 20}
    found = recover.Found(
        Image.new("RGB", (40, 20), "black"),
        Image.new("RGB", (40, 60), "white"),
        pos,
        "block",
        "first",
    )
    dest = recoverer.folder / "u1"
    recoverer.write(unit, dest, found, source)
    orig_bytes = (dest / "meta.json").read_bytes()

    real_rename = recover.Path.rename

    def fail_part_rename(self, target):
        if self.name.startswith(".part-"):
            msg = "rename failed"
            raise OSError(msg)
        return real_rename(self, target)

    monkeypatch.setattr(recover.Path, "rename", fail_part_rename)
    with pytest.raises(OSError, match="rename failed"):
        recoverer.write(unit, dest, found._replace(note="second"), source)
    assert (dest / "meta.json").read_bytes() == orig_bytes
    assert [p.name for p in recoverer.folder.iterdir()] == ["u1"]
