"""Smoke unit test feeding `review_smoke.chapter_cbz(1)` through redesigned `segment`/`seams`/`propose` (#346)."""

import io
import zipfile
from contextlib import closing
from pathlib import Path

from PIL import Image

from manga_pipeline import db
from manga_pipeline.junk import decision_store, ocr, propose, segment
from scripts import review_smoke

from tests.builders import AT, adopted
from tests.timing import budget


@budget(load="db")
def test_review_smoke_chapter_through_segment_seams_propose(tmp_path: Path) -> None:
    cfg = adopted(tmp_path)
    pages_dir = tmp_path / "pages"
    pages_dir.mkdir()
    paths: list[Path] = []
    names: list[str] = []
    sizes: list[tuple[int, int]] = []
    with zipfile.ZipFile(io.BytesIO(review_smoke.chapter_cbz(1))) as zf:
        for name in sorted(zf.namelist()):
            data = zf.read(name)
            p = pages_dir / name
            p.write_bytes(data)
            with Image.open(io.BytesIO(data)) as im:
                sizes.append(im.size)
            paths.append(p)
            names.append(name)

    seg = segment.segment_chapter(paths, names, sizes, layout="strip")
    assert seg.units, "chapter_cbz(1) must produce segmented units"
    assert seg.canvas_seams.blank.shape[0] == seg.cv.height

    with closing(db.connect(cfg)) as conn:
        with db.transaction(conn):
            act_id = decision_store.new_act(conn, "review_smoke_test", AT)
            decision_store.upsert(
                conn,
                decision_store.DecisionWrite(
                    series_key=review_smoke.SERIES,
                    nature="junk",
                    determiner="human",
                    decided_at=AT,
                    keys=(decision_store.KeySpec("signature", review_smoke.band_key()),),
                    command="review_smoke",
                ),
                act_id=act_id,
            )
        decisions = decision_store.Decisions(conn, review_smoke.SERIES)

    empty_words: ocr.WordLists = {"keywords": [], "weak": [], "paired": [], "suppress": []}
    res = propose.run(
        seg.cv,
        seg.units,
        decisions,
        propose.ProposeOptions(
            words=empty_words,
            blank_rows=seg.canvas_seams.blank,
            qr_fn=lambda _arr: [],
        ),
    )
    judged_junk = [uid for uid, j in res.lookup.judgements.items() if j.nature == "junk"]
    assert judged_junk, "smoke band must match its decided junk signature"
    assert any(propose.REASON_BESIDE_TAKEN in p.reasons for p in res.proposals.values()), (
        "ornament rule line below the decided band must be proposed as beside_taken"
    )
