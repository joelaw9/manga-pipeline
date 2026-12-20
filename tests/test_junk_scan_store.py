"""Tests for `manga_pipeline.junk.scan_store` (Phase 3.2)."""

import math
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest

from manga_pipeline import db, images, workflow
from manga_pipeline.junk import decision_store, marks, ocr, offer, scan_store
from manga_pipeline.junk.scan_store import ScanRow, Sighting

from tests.builders import add_chapter, add_series, one, site_cfg
from tests.timing import budget

AT = "2026-12-20T00:00:00Z"


def _sig(word: int, *, aspect: float = 0.7) -> str:
    return images.sig_to_str(((word,), aspect))


def _flip_bits(word: int, count: int) -> int:
    return word ^ ((1 << count) - 1)


def _spot_key(seed: int = 1) -> str:
    rgb = np.zeros((10, 10, 3), dtype=np.uint8)
    rgb[2:8, 2:8, 0] = 200 if seed == 1 else 20
    rgb[2:8, 2:8, 2] = 20 if seed == 1 else 200
    mask = np.zeros((10, 10), dtype=bool)
    mask[2:8, 2:8] = True
    return marks.Template(rgb, mask).key_text()


def _seed_series_chapter(conn: db.Connection, *, layout: str = "strip", digest: str = "d1") -> tuple[int, int]:
    sid = add_series(conn, "Alpha")
    with db.transaction(conn):
        conn.execute("UPDATE series SET rules_key = 'Alpha' WHERE id = %s", (sid,))
        conn.execute(
            """INSERT INTO series_conversion (series_id, layout, origin) VALUES (%s, %s, 'computed')
            ON CONFLICT (series_id) DO UPDATE SET layout = excluded.layout""",
            (sid, layout),
        )
    cid = add_chapter(
        conn,
        sid,
        identity='["",null,null,1,""]',
        stage="junk",
        content_digest=digest,
        download_path=f"/dl/alpha-{digest}.cbz",
    )
    return sid, cid


def _scan_row(
    cid: int,
    sid: int,
    *,
    digest: str = "d1",
    ocr_version: str | None = ocr.OCR_VERSION,
    embedding_version: str | None = None,
) -> ScanRow:
    return ScanRow(
        chapter_id=cid,
        series_id=sid,
        series_key="Alpha",
        layout="strip",
        content_digest=digest,
        segment_version=2,
        ocr_version=ocr_version,
        embedding_version=embedding_version,
        scanned_at=AT,
        questions=(10, 20),
        document={"units": [{"id": 0}]},
    )


@budget(load="db")
def test_scan_roundtrip_validation_and_freshness(tmp_path):
    assert ocr.OCR_VERSION == "ppocr-v6-ko-v5-v1"
    cfg = site_cfg(tmp_path)
    with closing(db.connect(cfg)) as conn:
        sid, cid = _seed_series_chapter(conn, layout="strip", digest="abc")
        with db.transaction(conn):
            assert scan_store.load_scan(conn, cid) is None

            row = _scan_row(cid, sid, digest="abc", ocr_version=None, embedding_version=None)
            scan_store.save_scan(conn, row)
            assert scan_store.load_scan(conn, cid) == row

            with pytest.raises(ValueError, match="series_key"):
                scan_store.save_scan(conn, row._replace(series_key=""))
            with pytest.raises(ValueError, match="layout"):
                scan_store.save_scan(conn, row._replace(layout="book"))
            with pytest.raises(ValueError, match="segment_version"):
                scan_store.save_scan(conn, row._replace(segment_version=0))

        # Nullable versions match via IS NOT DISTINCT FROM.
        assert scan_store.is_current(conn, cid, segment_version=2, ocr_version=None, embedding_version=None) is True
        assert scan_store.is_current(conn, cid, segment_version=2, ocr_version=ocr.OCR_VERSION) is False
        assert scan_store.is_current(conn, cid, segment_version=1, ocr_version=None) is False

        with db.transaction(conn):
            updated = row._replace(ocr_version=ocr.OCR_VERSION, embedding_version="clip-sha", questions=(30,))
            scan_store.save_scan(conn, updated)
        assert scan_store.load_scan(conn, cid) == updated
        assert (
            scan_store.is_current(
                conn, cid, segment_version=2, ocr_version=ocr.OCR_VERSION, embedding_version="clip-sha"
            )
            is True
        )
        assert scan_store.is_current(conn, cid, segment_version=2, ocr_version=ocr.OCR_VERSION) is False

        # Layout, rules_key, and content_digest changes invalidate scan freshness;
        # adding a search template does NOT (spec line 81).
        with db.transaction(conn):
            tid = one(
                conn,
                """INSERT INTO decision (series_key, nature, determiner, found_by, decided_at)
                VALUES ('Alpha', 'junk', 'human', 'search', %s) RETURNING id""",
                (AT,),
            )
            conn.execute(
                """INSERT INTO decision_key (decision_id, series_key, active, key_kind, key_value)
                VALUES (%s, 'Alpha', TRUE, 'template', 'tpl|800')""",
                (tid,),
            )
        assert (
            scan_store.is_current(
                conn, cid, segment_version=2, ocr_version=ocr.OCR_VERSION, embedding_version="clip-sha"
            )
            is True
        )
        with pytest.raises(ValueError, match="segment_version"):
            scan_store.scanned_sql(db.sql.Identifier("c"), segment_version=0)

        with db.transaction(conn):
            conn.execute("UPDATE chapter SET content_digest = 'other' WHERE id = %s", (cid,))
        assert (
            scan_store.is_current(
                conn, cid, segment_version=2, ocr_version=ocr.OCR_VERSION, embedding_version="clip-sha"
            )
            is False
        )
        with db.transaction(conn):
            conn.execute("UPDATE chapter SET content_digest = 'abc' WHERE id = %s", (cid,))
            conn.execute("UPDATE series SET rules_key = 'Beta' WHERE id = %s", (sid,))
        assert (
            scan_store.is_current(
                conn, cid, segment_version=2, ocr_version=ocr.OCR_VERSION, embedding_version="clip-sha"
            )
            is False
        )
        with db.transaction(conn):
            conn.execute("UPDATE series SET rules_key = 'Alpha' WHERE id = %s", (sid,))
            conn.execute("UPDATE series_conversion SET layout = 'pages' WHERE series_id = %s", (sid,))
        assert (
            scan_store.is_current(
                conn, cid, segment_version=2, ocr_version=ocr.OCR_VERSION, embedding_version="clip-sha"
            )
            is False
        )

        with db.transaction(conn):
            scan_store.delete_scan(conn, cid)
        assert scan_store.load_scan(conn, cid) is None


@budget(load="db")
def test_sightings_index_and_repeating_keys(tmp_path):
    cfg = site_cfg(tmp_path)
    base = 0xAAAA_5555_1234_5678
    sig0 = _sig(base, aspect=0.7)
    sig_h4 = _sig(_flip_bits(base, 4), aspect=0.7)
    sig_h12 = _sig(_flip_bits(base, 12), aspect=0.7)
    sig_unsig = images.sig_to_str(((0,), 1.0))
    search_md5 = "0123456789abcdef0123456789abcdef"
    spot = _spot_key(1)
    spot_other = _spot_key(2)
    wording_a = "read free manga at example site"
    wording_b = "read free manga at example sites"

    with closing(db.connect(cfg)) as conn:
        with db.transaction(conn):
            with pytest.raises(ValueError, match="wording sighting"):
                scan_store.write_sightings(conn, "s1", "ch1", [Sighting("wording", "short")])
            with pytest.raises(ValueError, match="no '\\|'"):
                scan_store.write_sightings(conn, "s1", "ch1", [Sighting("template", f"{spot}|800")])
            n1 = scan_store.write_sightings(
                conn,
                "s1",
                "ch1",
                [
                    Sighting("signature", sig0),
                    Sighting("signature", sig0),
                    Sighting("signature", sig_unsig),
                    Sighting("wording", wording_a),
                    Sighting("template", search_md5),
                    Sighting("template", spot),
                ],
            )
            assert n1 == 4
            scan_store.write_sightings(
                conn,
                "s1",
                "ch2",
                [
                    Sighting("signature", sig_h4),
                    Sighting("wording", wording_b),
                    Sighting("template", search_md5),
                    Sighting("template", spot),
                ],
            )
            with pytest.raises(ValueError, match="key_kind"):
                scan_store.write_sightings(conn, "s1", "ch3", [Sighting("bad", "x")])

            scan_store.write_repeating_keys(
                conn,
                "s1",
                [Sighting("signature", sig0), Sighting("signature", sig0), Sighting("signature", sig_unsig)],
            )
            assert scan_store.load_repeating_keys(conn, "s1") == [Sighting("signature", sig0)]

        idx = scan_store.SightingIndex.from_db(conn, "s1")
        assert idx.count("signature", sig0) == 2
        assert idx.count("signature", sig0, current_identity="ch2") == 2
        assert idx.count("signature", sig0, current_identity="ch3") == 3
        assert idx.count("signature", sig_h12) == 0
        assert idx.count("signature", sig_unsig) == 0
        assert idx.count("wording", wording_a) == 2
        assert idx.count("wording", "too short") == 0
        assert idx.count("template", search_md5) == 2
        assert idx.count("template", "f" * 32) == 0
        assert idx.count("template", spot) == 2
        assert idx.count("template", spot_other) == 0
        with pytest.raises(ValueError, match="key_kind"):
            idx.count("invalid", "x")

        # Direct SightingIndex checks: short wording skipped without index shift, >64 vectorized sig table,
        # cross-aspect-bin match, and trailing-newline md5 rejected.
        edge = math.exp(decision_store.ASPECT_BIN)
        many_rows = [("c0", "wording", "short"), ("c1", "wording", "  READ Free Manga at Example Site!  ")]
        many_rows.extend(
            (
                f"s{i}",
                "signature",
                _sig(base if i == 0 else (base ^ 0xFF00_0000_0000_0000 ^ (i << 8)), aspect=edge * 0.995),
            )
            for i in range(70)
        )
        many_rows.append(("cross", "signature", _sig(base, aspect=edge * 1.005)))
        big_idx = scan_store.SightingIndex(many_rows)
        assert big_idx.count("wording", wording_a) == 1
        assert big_idx.count("signature", _sig(base, aspect=edge * 0.995)) == 2
        with pytest.raises((ValueError, OSError)):
            big_idx.count("template", f"{search_md5}\n")


@budget(load="db")
def test_delete_from_scan_live_paths(tmp_path):
    cfg = site_cfg(tmp_path)
    with closing(db.connect(cfg)) as conn:
        sid, c_offer = _seed_series_chapter(conn, digest="offer")
        c_drop = add_chapter(conn, sid, identity='["",null,null,2,""]', stage="junk", content_digest="drop")
        c_dropped = add_chapter(conn, sid, identity='["",null,null,3,""]', stage="junk", content_digest="dropped")
        with db.transaction(conn):
            pf_id = one(
                conn,
                """INSERT INTO published_file (library_path, series_id, identity, state, origin)
                VALUES ('/lib/f.cbz', %s, '["",null,null,4,""]', 'confirmed', 'library') RETURNING id""",
                (sid,),
            )
        c_own = add_chapter(
            conn,
            sid,
            identity='["",null,null,4,""]',
            stage="convert",
            content_digest="own",
            download_path=f"staging/{workflow.LINK_FOLDER}/f.cbz",
        )
        with db.transaction(conn):
            conn.execute("UPDATE chapter SET status = 'needs_human' WHERE id = %s", (c_drop,))
            conn.execute(
                "UPDATE chapter SET status = 'needs_human', published_file_id = %s WHERE id = %s",
                (pf_id, c_own),
            )
            for cid in (c_offer, c_drop, c_dropped, c_own):
                scan_store.save_scan(conn, _scan_row(cid, sid))

            # 1. junk/offer.py:117
            offer.rescan(conn, c_offer)
            assert scan_store.load_scan(conn, c_offer) is None
            conn.execute("UPDATE chapter SET status = 'needs_human' WHERE id = %s", (c_offer,))

        # 2. workflow.py:1488 (drop_chapter)
        workflow.drop_chapter(conn, c_drop, lambda _c, _r: None)
        assert scan_store.load_scan(conn, c_drop) is None

        # 3. workflow.py:1507 (drop_own_conversion)
        with db.transaction(conn):
            workflow.drop_own_conversion(conn, pf_id)
        assert scan_store.load_scan(conn, c_own) is None

        # 4. workflow.py:1611 (workflow.work returning Dropped)
        ctx = workflow.context(cfg, conn, "process")
        claimed = workflow.claim(ctx, ["junk"])
        assert claimed is not None
        assert claimed["id"] == c_dropped
        workflow.work(ctx, claimed, lambda _ctx, _ch: workflow.Dropped("test drop"))
        assert scan_store.load_scan(conn, c_dropped) is None


@budget(load="fs")
def test_every_delete_from_junk_scan_is_paired_with_scan():
    root = Path(__file__).resolve().parent.parent / "manga_pipeline"
    paired = 0
    for path in sorted(root.rglob("*.py")):
        lines = path.read_text(encoding="utf-8").splitlines()
        for i, line in enumerate(lines):
            if "DELETE FROM junk_scan" not in line:
                continue
            # identify.py:570 deletes held_id immediately before deleting the held series (FK CASCADE).
            if path.name == "identify.py" and "held_id" in line:
                continue
            next_line = lines[i + 1] if i + 1 < len(lines) else ""
            assert "DELETE FROM scan" in next_line, f"{path.relative_to(root)}:{i + 1} missing paired scan removal"
            paired += 1
    assert paired == 6
