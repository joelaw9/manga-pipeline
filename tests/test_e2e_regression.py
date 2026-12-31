"""Tests for the E2E regression pack archiver and isolated E2E runner."""

from __future__ import annotations

import io
import json
import os
import shutil
import zipfile
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from manga_pipeline import archive, config, db, errors, images, names
from manga_pipeline.junk import (
    canvas,
    decision_store,
    dossier_store,
    marks,
    ml_scorer,
    ocr,
    propose,
    propose_lookup,
    question_store,
    segment,
)
from scripts import archive_regression_packs as archiver

from tests import base_cfg, builders, e2e_regression, link_ocr_models
from tests.fakes import sources as fake_sources_mod
from tests.fakes import suwayomi as fake_suwayomi
from tests.timing import budget
from tests.world import cbz as world_cbz
from tests.world import credit_page


def _seed_source_series(
    cfg: config.Config,
    conn: db.Connection,
    *,
    with_override: bool = True,
    cbz_bytes: bytes | None = None,
    oracle: tuple[str, str] = ("page", "0f0f0f0f0f0f0f0f|0.7"),
) -> tuple[int, int, Path]:
    """Seed 1 confirmed series + retention CBZ + source/fetched + active junk decisions; return (sid, pf_id, cbz)."""
    name = "Brand New Thing"
    rules_key = "Old Rules Key"  # intentionally distinct from admitted AniList English title "The Brand New Thing"
    retention_name = "Chapter 1 (2).cbz"
    sid = builders.add_series(conn, name, origin="new", kavita_library_id=4)
    conn.execute(
        "UPDATE series SET rules_key = %s, comicinfo_series = %s, admitted_at = %s WHERE id = %s",
        (rules_key, "The Brand New Thing", "2026-01-01T00:00:00Z", sid),
    )
    conn.execute(
        "INSERT INTO series_conversion (series_id, layout, page_aspect, origin) VALUES (%s, 'pages', %s, 'computed')",
        (sid, json.dumps([16 / 24])),
    )
    conn.execute(
        "INSERT INTO series_source_id (series_id, source, origin, source_id) VALUES (%s, 'anilist', 'suwayomi', '101')",
        (sid,),
    )
    al_payload = {
        "id": 101,
        "format": "MANGA",
        "title": {"romaji": name, "english": "The Brand New Thing", "native": None},
    }
    conn.execute(
        """INSERT INTO fetched (series_id, source, kind, payload, payload_hash, fetched_at)
        VALUES (%s, 'anilist', 'media', %s::jsonb, 'h1', '2026-01-01T00:00:00Z')""",
        (sid, json.dumps(al_payload)),
    )

    ret_file = Path(cfg["paths"]["retention"]) / "Source (EN)" / rules_key / retention_name
    ret_file.parent.mkdir(parents=True, exist_ok=True)
    ret_file.write_bytes(fake_suwayomi.cbz(pages=3) if cbz_bytes is None else cbz_bytes)
    stored_orig = config.to_stored(cfg, ret_file)
    ident = names.identity(names.parse(archiver.clean_suwayomi_name(retention_name)))
    pf_row = conn.execute(
        """INSERT INTO published_file
            (series_id, identity, library_path, size, state, origin, original, pages_in, pages_out, junk)
        VALUES (%s, %s, %s, %s, 'confirmed', 'pipeline', %s, 3, 2, 1)
        RETURNING id""",
        (sid, ident, "library/Sample/Ch.1.cbz", ret_file.stat().st_size, stored_orig),
    ).fetchone()
    assert pf_row is not None
    pf_id = int(pf_row["id"])

    if with_override:
        override = Path(cfg["paths"]["naming_overrides"]) / f"{rules_key}.yaml"
        override.write_text("source_titles: false\n", encoding="utf-8")

    with db.transaction(conn):
        for series_key, key_kind, key_value, nature, determiner, images_dir in (
            (rules_key, "signature" if oracle[0] == "page" else oracle[0], oracle[1], "junk", "claude", None),
            (rules_key, "signature", "f0f0f0f0f0f0f0f0|0.7", "junk", "ml", None),
            ("Unrelated Series", "signature", "aaaa5555aaaa5555|0.7", "content", "claude", None),
        ):
            did = int(
                db.one_row(
                    conn,
                    """INSERT INTO decision (series_key, nature, determiner, decided_at, images)
                    VALUES (%s, %s, %s, '2026-01-01T00:00:00Z', %s) RETURNING id""",
                    (series_key, nature, determiner, images_dir),
                )[0]
            )
            conn.execute(
                """INSERT INTO decision_key (decision_id, series_key, active, key_kind, key_value)
                VALUES (%s, %s, TRUE, %s, %s)""",
                (did, series_key, key_kind, key_value),
            )
    return sid, pf_id, ret_file


def _archive_synthetic_credit_pack(
    tmp_path: Path,
    *,
    with_credit: bool = True,
    must_catch_page: int | None = 3,
    clear_oracle: bool = False,
) -> tuple[Path, int]:
    """Build a synthetic 1-series renamed page regression archive in `tmp_path/regression`; return `(reg_dir, sid)`."""
    src_cfg = builders.site_cfg(tmp_path / "src")
    credit_im = Image.open(io.BytesIO(credit_page()))
    page_sig = images.sig_to_str(images.signature(credit_im))
    data = world_cbz(pages=3, seed="e2e-ch1", credit=with_credit)
    with closing(db.connect(src_cfg)) as conn:
        sid, pf_id, _ = _seed_source_series(src_cfg, conn, cbz_bytes=data, oracle=("page", page_sig))

    mc: tuple[archiver.MustCatch, ...] = (
        ({"orig_pf_id": pf_id, "kind": "page", "page": must_catch_page, "note": "synthetic target"},)
        if must_catch_page is not None
        else ()
    )
    spec = archiver.SeriesSpec(sid, ("diverse",), "pages", (pf_id,), mc)
    reg_dir = tmp_path / "regression"
    archiver.archive_packs(src_cfg, reg_dir, ml_model="", specs=(spec,))
    if clear_oracle:
        oracle_path = reg_dir / "knowledge" / archiver.ORACLE_FILE
        oracle = json.loads(oracle_path.read_text(encoding="utf-8"))
        oracle["series"][str(sid)]["series_decisions"] = []
        oracle["series"][str(sid)]["series_ml_decisions"] = []
        oracle_path.write_text(json.dumps(oracle), encoding="utf-8")
    return reg_dir, sid


# --- Part 1: archiver unit tests


@budget(load="pure")
@pytest.mark.parametrize(
    ("filename", "expected"),
    [
        ("Chapter 1.cbz", "Chapter 1"),
        ("Chapter 1 (2).cbz", "Chapter 1"),
        ("Group_Ch.12 (14).cbz", "Group_Ch.12"),
        ("Chapter 1 (Extra).cbz", "Chapter 1 (Extra)"),
    ],
    ids=["plain", "dedup-single-digit", "dedup-two-digits", "non-dedup-parens"],
)
def test_clean_suwayomi_name_strips_extension_and_dedup_suffix(filename, expected):
    """Checks retention dedup suffix stripping without mangling non-numeric parenthetical titles."""
    assert archiver.clean_suwayomi_name(filename) == expected


@budget(3.0, load="db")
def test_archive_packs_writes_manifest_originals_override_and_restorable_knowledge(tmp_path):
    """Archives 1 synthetic series from PG and proves originals, override, oracle, and restore_knowledge work."""
    src_cfg = builders.site_cfg(tmp_path / "src")
    with closing(db.connect(src_cfg)) as conn:
        sid, pf_id, ret_file = _seed_source_series(src_cfg, conn)

    spec = archiver.SeriesSpec(
        sid,
        ("diverse",),
        "pages",
        (pf_id,),
        ({"orig_pf_id": pf_id, "kind": "page", "page": 0, "note": "sample target"},),
    )
    out_dir = tmp_path / "regression"
    manifest = archiver.archive_packs(src_cfg, out_dir, ml_model="", specs=(spec,))

    assert manifest["schema_version"] == archiver.SCHEMA_VERSION
    assert manifest["ml_model_id"] == ""
    assert manifest["clip_sha256"] == ""
    assert manifest["packs"] == {"diverse": [sid]}
    assert len(manifest["series"]) == 1
    entry = manifest["series"][0]
    assert entry["prod_series_id"] == sid
    assert entry["has_override"] is True
    assert (out_dir / "overrides" / f"s{sid}.yaml").read_text(encoding="utf-8") == "source_titles: false\n"
    assert len(entry["chapters"]) == 1
    ch = entry["chapters"][0]
    assert ch["suwayomi_name"] == "Chapter 1"
    assert ch["filename"] == "Chapter 1.cbz"
    assert ch["number"] == 1.0
    assert ch["sha256"] == archiver.sha256_file(ret_file)
    assert ch["pages_digest"] == archive.digest_or_none(ret_file)
    assert len(entry["source_ids"]) == 1
    assert len(entry["fetched"]) == 1

    # knowledge/columns.txt holds strictly backup.TABLES and restores cleanly into a fresh DB
    dst_cfg = builders.site_cfg(tmp_path / "dst")
    with closing(db.connect(dst_cfg)) as dst_conn:
        restored = e2e_regression.restore_knowledge(dst_conn, out_dir / "knowledge", [], keep_series_decisions=True)
    assert restored["decision"] == 3
    assert (out_dir / "knowledge" / archiver.EMBEDDING_COLUMNS_FILE).is_file()
    assert (out_dir / "knowledge" / archiver.EMBEDDING_COPY_FILE).is_file()

    oracle = json.loads((out_dir / "knowledge" / archiver.ORACLE_FILE).read_text(encoding="utf-8"))
    ser_oracle = oracle["series"][str(sid)]
    assert [d["determiner"] for d in ser_oracle["series_decisions"]] == ["claude"]
    assert ser_oracle["series_decisions"][0]["key_kind"] == "signature"
    assert ser_oracle["series_decisions"][0]["nature"] == "junk"
    assert [d["determiner"] for d in ser_oracle["series_ml_decisions"]] == ["ml"]
    assert ser_oracle["expected_new"] == []

    assert archiver.verify(out_dir) == []


@budget(load="db")
def test_archive_packs_loads_chapters_file_and_carries_v1_expected_new(tmp_path, capsys):
    """`--chapters` parses JSON specs and `--carry-expected-new-from` converts v1 entries while dropping frames."""
    src_cfg = builders.site_cfg(tmp_path / "src")
    with closing(db.connect(src_cfg)) as conn:
        sid, pf_id, _ = _seed_source_series(src_cfg, conn, with_override=False)

    v1_oracle = tmp_path / "old_oracle.json"
    v1_oracle.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "archived_at": "2026-01-01T00:00:00Z",
                "series": {
                    str(sid): {
                        "prod_series_id": sid,
                        "prod_rules_key": "Old Rules Key",
                        "series_decisions": [],
                        "series_ml_decisions": [],
                        "expected_new": [
                            {
                                "kind": "band",
                                "key": "old-band-key",
                                "resigned_key": "2222222222222222|0.7",
                                "verdict": "junk",
                                "decider": "human",
                                "note": "kept band",
                            },
                            {
                                "kind": "frame",
                                "key": "frame-key",
                                "verdict": "junk",
                                "decider": "human",
                            },
                        ],
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    chapters_file = tmp_path / "chapters.json"
    chapters_file.write_text(
        json.dumps([{"prod_series_id": sid, "packs": ["custom"], "layout": "pages", "pf_ids": [pf_id]}]),
        encoding="utf-8",
    )
    specs = archiver.load_chapter_specs(chapters_file)
    out_dir = tmp_path / "regression"
    manifest = archiver.archive_packs(src_cfg, out_dir, ml_model="", specs=specs, carry_expected_new_from=v1_oracle)
    assert manifest["packs"] == {"custom": [sid]}
    assert archiver.verify(out_dir) == []
    oracle = json.loads((out_dir / "knowledge" / archiver.ORACLE_FILE).read_text(encoding="utf-8"))
    assert oracle["series"][str(sid)]["expected_new"] == [
        {
            "key_kind": "signature",
            "key": "2222222222222222|0.7",
            "nature": "junk",
            "determiner": "human",
            "note": "kept band",
        }
    ]
    assert "1 kept, 1 legacy unconvertible dropped" in capsys.readouterr().out


@budget(load="db")
def test_archive_packs_preserves_existing_expected_new_on_rearchive(tmp_path):
    """Re-archiving into an existing folder preserves hand-curated expected_new verdicts in oracle.json."""
    src_cfg = builders.site_cfg(tmp_path / "src")
    with closing(db.connect(src_cfg)) as conn:
        sid, pf_id, _ = _seed_source_series(src_cfg, conn, with_override=False)

    spec = archiver.SeriesSpec(sid, ("targets",), "pages", (pf_id,), ())
    out_dir = tmp_path / "regression"
    archiver.archive_packs(src_cfg, out_dir, ml_model="", specs=(spec,))

    oracle_path = out_dir / "knowledge" / archiver.ORACLE_FILE
    oracle = json.loads(oracle_path.read_text(encoding="utf-8"))
    curated = {
        "key_kind": "signature",
        "key": "1111111111111111|0.7",
        "nature": "junk",
        "determiner": "human",
        "note": "PR271 new hit",
    }
    oracle["series"][str(sid)]["expected_new"].append(curated)
    oracle_path.write_text(json.dumps(oracle), encoding="utf-8")

    archiver.archive_packs(src_cfg, out_dir, ml_model="", specs=(spec,))
    after = json.loads(oracle_path.read_text(encoding="utf-8"))
    assert after["series"][str(sid)]["expected_new"] == [curated]


@budget(load="db")
def test_verify_detects_corrupted_original_cbz(tmp_path):
    """Corrupting an archived CBZ causes verify() to report the SHA-256 and digest mismatch."""
    src_cfg = builders.site_cfg(tmp_path / "src")
    with closing(db.connect(src_cfg)) as conn:
        sid, pf_id, _ = _seed_source_series(src_cfg, conn, with_override=False)

    spec = archiver.SeriesSpec(sid, ("diverse",), "pages", (pf_id,), ())
    out_dir = tmp_path / "regression"
    archiver.archive_packs(src_cfg, out_dir, ml_model="", specs=(spec,))

    archived = out_dir / "originals" / f"s{sid}" / "Chapter 1.cbz"
    archived.write_bytes(b"corrupted-cbz")
    problems = archiver.verify(out_dir)
    assert any("sha256 mismatch" in p for p in problems), f"expected sha256 mismatch in {problems}"


@budget(load="db")
def test_archive_packs_refuses_missing_requested_published_file(tmp_path):
    """Requesting a published_file id not in the DB fails fast naming the missing id."""
    src_cfg = builders.site_cfg(tmp_path / "src")
    with closing(db.connect(src_cfg)) as conn:
        sid, _, _ = _seed_source_series(src_cfg, conn, with_override=False)

    spec = archiver.SeriesSpec(sid, ("targets",), "pages", (999999,), ())
    with pytest.raises(ValueError, match="999999"):
        archiver.archive_packs(src_cfg, tmp_path / "regression", ml_model="", specs=(spec,))


# --- Part 2: E2E runner unit & offline synthetic end-to-end tests


@budget(load="pure")
def test_select_series_by_pack_and_tokens():
    """Checks series selection by pack name, s<id> tokens, and rejection of unknown inputs."""
    manifest = {
        "packs": {"diverse": [105, 469], "targets": [469, 452]},
        "series": [
            {"prod_series_id": 105},
            {"prod_series_id": 469},
            {"prod_series_id": 452},
        ],
    }
    assert [s["prod_series_id"] for s in e2e_regression.select_series(manifest, pack="diverse")] == [105, 469]
    assert [s["prod_series_id"] for s in e2e_regression.select_series(manifest, pack="all")] == [105, 469, 452]
    assert [s["prod_series_id"] for s in e2e_regression.select_series(manifest, series_tokens=("s452", "105"))] == [
        105,
        452,
    ]
    with pytest.raises(ValueError, match="unknown pack"):
        e2e_regression.select_series(manifest, pack="nope")
    with pytest.raises(ValueError, match="999"):
        e2e_regression.select_series(manifest, series_tokens=("s999",))


@budget(load="pure")
@pytest.mark.parametrize(
    ("removed", "span", "expected"),
    [
        ([{"start": 400, "end": 800}], [435, 703], True),
        ([{"start": 100, "end": 160}, {"start": 150, "end": 200}], [100, 200], True),
        ([{"start": 100, "end": 150}], [100, 200], False),
        ([], [100, 200], False),
    ],
    ids=["enclosed-by-cut", "covered-by-split-probe-and-block", "only-half-covered", "empty"],
)
def test_strip_span_covered_merges_intervals_against_threshold(removed, span, expected):
    """Checks interval-union coverage for strip must_catch spans removed by cuts or probe+block splits."""
    assert e2e_regression.strip_span_covered(removed, span) is expected


@budget(load="db")
def test_check_semantic_only_safety_rejects_ml_auto_junk(tmp_path):
    """Any captured semantic_only key written as a determiner='ml' decision fails the safety check."""
    cfg = builders.site_cfg(tmp_path)
    key = "0f0f0f0f0f0f0f0f|0.7"
    with closing(db.connect(cfg)) as conn:
        with db.transaction(conn):
            decision_store.upsert(
                conn,
                decision_store.DecisionWrite(
                    series_key="Series A",
                    nature="junk",
                    determiner="ml",
                    decided_at="2026-01-01T00:00:00Z",
                    keys=(decision_store.KeySpec("signature", key),),
                    command="ml:clip_b32_v2",
                ),
            )
        with pytest.raises(e2e_regression.E2EAssertionError, match="Auto-JUNKed by ML"):
            e2e_regression.check_semantic_only_safety(conn, {("Series A", "signature", key)})


@budget(15.0, load="pool")
def test_e2e_runs_renamed_page_series_with_credit_oracle_and_must_catch(tmp_path):
    """Runs real intake->process->oracle->export on a renamed page series with a credit page and must_catch."""
    reg_dir, _ = _archive_synthetic_credit_pack(tmp_path, with_credit=True, must_catch_page=3)
    opts = e2e_regression.RunOptions(
        pack="diverse",
        ml_model="",
        fast_convert=True,
        db_name=f"mp_test_e2e_u1_{os.getpid()}",
        enforce_network_guard=False,
    )
    report = e2e_regression.run_e2e(reg_dir, base_cfg(), opts)
    assert report["passed"] is True
    assert len(report["series"]) == 1
    ser = report["series"][0]
    assert ser["chapters"] == 1
    assert ser["junk"] == 1
    assert ser["pages_out"] == 3


@budget(15.0, load="pool")
def test_e2e_fails_fast_and_writes_sidecar_on_unmatched_candidate(tmp_path):
    """An open question with no oracle match fails fast and writes diagnostics when record_oracle_path is set."""
    reg_dir, sid = _archive_synthetic_credit_pack(tmp_path, with_credit=True, must_catch_page=3, clear_oracle=True)
    sidecar = tmp_path / "unmatched.json"
    opts = e2e_regression.RunOptions(
        pack="diverse",
        ml_model="",
        fast_convert=True,
        record_oracle_path=sidecar,
        db_name=f"mp_test_e2e_u2_{os.getpid()}",
        enforce_network_guard=False,
    )
    with pytest.raises(e2e_regression.UnmatchedCandidateError, match=f"s{sid}"):
        e2e_regression.run_e2e(reg_dir, base_cfg(), opts)
    recorded = json.loads(sidecar.read_text(encoding="utf-8"))
    assert len(recorded["unmatched"]) == 1
    assert recorded["unmatched"][0]["prod_series_id"] == sid


@budget(15.0, load="pool")
def test_e2e_fails_fast_when_must_catch_page_passes_clean(tmp_path):
    """A chapter whose must_catch target page is neither dropped nor cropped fails the post-run check."""
    reg_dir, _ = _archive_synthetic_credit_pack(tmp_path, with_credit=False, must_catch_page=0)
    opts = e2e_regression.RunOptions(
        pack="diverse",
        ml_model="",
        fast_convert=True,
        db_name=f"mp_test_e2e_u3_{os.getpid()}",
        enforce_network_guard=False,
    )
    with pytest.raises(e2e_regression.E2EAssertionError, match="target page 0 passed clean"):
        e2e_regression.run_e2e(reg_dir, base_cfg(), opts)


def _synthetic_strip_cbz() -> tuple[bytes, str, list[int]]:
    """Build a synthetic 4-slice long-strip CBZ (4/4 tall slices, 3220px content + 40px white gap + 240px banner)."""
    rng = np.random.default_rng(42)
    slices = [Image.fromarray(rng.integers(20, 220, (900, 400, 3), dtype=np.uint8)) for _ in range(3)]
    # 4th slice (400x800, aspect 2.0): 520px content + 40px white gutter + 240px noisy tail banner
    tail_arr = np.full((800, 400, 3), 255, dtype=np.uint8)
    tail_arr[:520, :, :] = rng.integers(30, 230, (520, 400, 3), dtype=np.uint8)
    tail_arr[560:, :, :] = rng.integers(0, 200, (240, 400, 3), dtype=np.uint8)
    slices.append(Image.fromarray(tail_arr))

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for idx, im in enumerate(slices, start=1):
            pbuf = io.BytesIO()
            im.save(pbuf, "PNG")
            zf.writestr(f"{idx:03d}.png", pbuf.getvalue())
    cbz_bytes = buf.getvalue()

    banner_sig = images.sig_to_str(images.signature(Image.fromarray(tail_arr[560:, :, :])))
    return cbz_bytes, banner_sig, [3260, 3500]


def _seed_strip_series(
    cfg: config.Config,
    conn: db.Connection,
    cbz_bytes: bytes,
    banner_sig: str,
) -> tuple[int, int]:
    """Seed 1 confirmed strip series + 1 unrelated near-decision so the tail banner opens as a block candidate."""
    name = "Synthetic Strip Saga"
    rules_key = name
    sid = builders.add_series(conn, name, origin="new", kavita_library_id=4)
    conn.execute(
        "UPDATE series SET rules_key = %s, comicinfo_series = %s, admitted_at = %s WHERE id = %s",
        (rules_key, name, "2026-01-01T00:00:00Z", sid),
    )
    conn.execute(
        "INSERT INTO series_conversion (series_id, layout, page_aspect, origin) VALUES (%s, 'strip', NULL, 'computed')",
        (sid,),
    )
    conn.execute(
        "INSERT INTO series_source_id (series_id, source, origin, source_id) VALUES (%s, 'anilist', 'suwayomi', '202')",
        (sid,),
    )
    al_payload = {
        "id": 202,
        "format": "MANGA",
        "title": {"romaji": name, "english": name, "native": None},
    }
    conn.execute(
        """INSERT INTO fetched (series_id, source, kind, payload, payload_hash, fetched_at)
        VALUES (%s, 'anilist', 'media', %s::jsonb, 'h2', '2026-01-01T00:00:00Z')""",
        (sid, json.dumps(al_payload)),
    )
    ret_file = Path(cfg["paths"]["retention"]) / "Source (EN)" / rules_key / "Chapter 1.cbz"
    ret_file.parent.mkdir(parents=True, exist_ok=True)
    ret_file.write_bytes(cbz_bytes)
    stored_orig = config.to_stored(cfg, ret_file)
    ident = names.identity(names.parse("Chapter 1"))
    pf_row = conn.execute(
        """INSERT INTO published_file
            (series_id, identity, library_path, size, state, origin, original, pages_in, pages_out, junk)
        VALUES (%s, %s, %s, %s, 'confirmed', 'pipeline', %s, 3, 2, 240.0)
        RETURNING id""",
        (sid, ident, "library/Synthetic Strip Saga/Ch.1.cbz", ret_file.stat().st_size, stored_orig),
    ).fetchone()
    assert pf_row is not None
    pf_id = int(pf_row["id"])
    with db.transaction(conn):
        for series_key in (rules_key, "Other Strip Series"):
            did = int(
                db.one_row(
                    conn,
                    """INSERT INTO decision (series_key, nature, determiner, decided_at)
                    VALUES (%s, 'junk', 'claude', '2026-01-01T00:00:00Z') RETURNING id""",
                    (series_key,),
                )[0]
            )
            conn.execute(
                """INSERT INTO decision_key (decision_id, series_key, active, key_kind, key_value)
                VALUES (%s, %s, TRUE, 'signature', %s)""",
                (did, series_key, banner_sig),
            )
    return sid, pf_id


@budget(15.0, load="pool")
def test_e2e_runs_strip_series_with_block_oracle_and_row_span_must_catch(tmp_path, monkeypatch):
    """Runs real intake->process->oracle->export on a synthetic strip series with block removal and row_span check."""
    monkeypatch.setattr(ocr, "texts", lambda ims, *_args, **_kw: [""] * len(ims))
    cbz_bytes, banner_sig, row_span = _synthetic_strip_cbz()
    src_cfg = builders.site_cfg(tmp_path / "src")
    with closing(db.connect(src_cfg)) as conn:
        sid, pf_id = _seed_strip_series(src_cfg, conn, cbz_bytes, banner_sig)

    mc: tuple[archiver.MustCatch, ...] = (
        {
            "orig_pf_id": pf_id,
            "kind": "block",
            "row_span": row_span,
            "where": "tail",
            "note": "synthetic strip tail banner",
        },
    )
    spec = archiver.SeriesSpec(sid, ("diverse",), "strip", (pf_id,), mc)
    reg_dir = tmp_path / "regression"
    archiver.archive_packs(src_cfg, reg_dir, ml_model="", specs=(spec,))

    opts = e2e_regression.RunOptions(
        pack="diverse",
        ml_model="",
        fast_convert=True,
        db_name=f"mp_test_e2e_strip_{os.getpid()}",
        enforce_network_guard=False,
    )
    report = e2e_regression.run_e2e(reg_dir, base_cfg(), opts)
    assert report["passed"] is True
    assert report["series"][0]["layout"] == "strip"
    assert report["junk_stats"]["removed_summary"]["strip_pixels_removed"] >= 240
    by_km = {(r["kind"], r["method"]): r["count"] for r in report["junk_stats"]["removed_by_kind_and_method"]}
    assert by_km.get(("strip:signature", "oracle"), 0) >= 1


@budget(15.0, load="pool")
def test_e2e_main_writes_markdown_and_json_reports_on_pass_and_fail(tmp_path, monkeypatch):
    """CLI main() writes Markdown + JSON reports (stage times, ML model, junk breakdown) on both PASS and FAIL."""
    reg_dir, _ = _archive_synthetic_credit_pack(tmp_path / "pass", with_credit=True, must_catch_page=3)
    cfg_path = tmp_path / "machine.yaml"
    link_ocr_models(tmp_path / "ml-models")
    raw_cfg = (config.ROOT / "tests" / "test_config.yaml").read_text(encoding="utf-8")
    cfg_path.write_text(
        raw_cfg.replace('"$TMP/ml-models"', f'"{(tmp_path / "ml-models").as_posix()}"'), encoding="utf-8"
    )
    monkeypatch.setattr(e2e_regression, "block_network", lambda _patch: None)

    pass_md = tmp_path / "reports" / "pass_run.md"
    rc = e2e_regression.main(
        [
            "--pack",
            "diverse",
            "--regression-dir",
            str(reg_dir),
            "--config",
            str(cfg_path),
            "--ml-model",
            "",
            "--fast-convert",
            "--report",
            str(pass_md),
        ]
    )
    assert rc == 0
    assert pass_md.is_file()
    pass_json = pass_md.with_suffix(".json")
    assert pass_json.is_file()
    md_text = pass_md.read_text(encoding="utf-8")
    assert "# E2E Regression Report — PASS" in md_text
    assert "## Stage Wall Times" in md_text
    assert "## Junk Detected & Removed" in md_text
    assert "`signature`" in md_text
    assert "`oracle`" in md_text
    data = json.loads(pass_json.read_text(encoding="utf-8"))
    assert data["passed"] is True
    assert "seed_seconds" in data["stage_times"]
    assert "process_seconds" in data["stage_times"]
    assert data["junk_stats"]["removed_summary"]["pages_dropped"] == 1

    fail_dir, _ = _archive_synthetic_credit_pack(tmp_path / "fail", with_credit=False, must_catch_page=0)
    fail_md = tmp_path / "reports" / "fail_run.md"
    rc_fail = e2e_regression.main(
        [
            "--pack",
            "diverse",
            "--regression-dir",
            str(fail_dir),
            "--config",
            str(cfg_path),
            "--ml-model",
            "",
            "--fast-convert",
            "--report",
            str(fail_md),
        ]
    )
    assert rc_fail == 1
    assert fail_md.is_file()
    assert "# E2E Regression Report — FAIL" in fail_md.read_text(encoding="utf-8")
    fail_data = json.loads(fail_md.with_suffix(".json").read_text(encoding="utf-8"))
    assert fail_data["passed"] is False
    assert "target page 0 passed clean" in fail_data["error"]


@budget(load="pure")
def test_main_parses_no_ml_auto_junk_flag(tmp_path, monkeypatch):
    """`e2e_regression.main` parses `--no-ml-auto-junk` into `RunOptions.ml_auto_junk = False` (default True)."""
    cfg_path = tmp_path / "machine.yaml"
    link_ocr_models(tmp_path / "ml-models")
    raw_cfg = (config.ROOT / "tests" / "test_config.yaml").read_text(encoding="utf-8")
    cfg_path.write_text(
        raw_cfg.replace('"$TMP/ml-models"', f'"{(tmp_path / "ml-models").as_posix()}"'), encoding="utf-8"
    )
    seen: list[bool] = []

    def fake_run(_reg_dir, _machine_cfg, opts):
        seen.append(opts.ml_auto_junk)
        return {}

    monkeypatch.setattr(e2e_regression, "run_e2e", fake_run)
    base = ["--config", str(cfg_path), "--regression-dir", str(tmp_path), "--no-report"]
    assert e2e_regression.main(base) == 0
    assert e2e_regression.main([*base, "--no-ml-auto-junk"]) == 0
    assert seen == [True, False]


@budget(load="db")
def test_check_semantic_only_safety_rejects_non_held_ml_prediction(tmp_path):
    """Only `nature='junk'` semantic_only keys with a non-held outcome fail the safety check."""
    cfg = builders.site_cfg(tmp_path)
    key_keep = "0f0f0f0f0f0f0f0f|0.7"
    key_junk = "0f0f0f0f0f0f0f0e|0.7"
    with closing(db.connect(cfg)) as conn:
        with db.transaction(conn):
            conn.execute(
                """INSERT INTO ml_prediction
                    (series_key, key_kind, key_value, model_id, prob, nature, outcome, chapter, predicted_at)
                VALUES (%s, 'signature', %s, 'clip_b32_v2', 0.05, 'content', 'acted', 1, '2026-01-01T00:00:00Z'),
                       (%s, 'signature', %s, 'clip_b32_v2', 0.99, 'junk', 'acted', 1, '2026-01-01T00:00:00Z')""",
                ("Series A", key_keep, "Series A", key_junk),
            )
        e2e_regression.check_semantic_only_safety(conn, {("Series A", "signature", key_keep)})
        with pytest.raises(e2e_regression.E2EAssertionError, match="non-held ML prediction"):
            e2e_regression.check_semantic_only_safety(conn, {("Series A", "signature", key_junk)})


@budget(load="db")
def test_archive_packs_fails_fast_on_malformed_oracle_json(tmp_path):
    """Malformed existing oracle.json raises ValueError instead of silently dropping curated verdicts."""
    src_cfg = builders.site_cfg(tmp_path / "src")
    with closing(db.connect(src_cfg)) as conn:
        sid, pf_id, _ = _seed_source_series(src_cfg, conn, with_override=False)

    out_dir = tmp_path / "regression"
    oracle_path = out_dir / "knowledge" / archiver.ORACLE_FILE
    oracle_path.parent.mkdir(parents=True, exist_ok=True)
    oracle_path.write_text(json.dumps({"series": {str(sid): {"expected_new": [{"bad": True}]}}}), encoding="utf-8")

    spec = archiver.SeriesSpec(sid, ("diverse",), "pages", (pf_id,), ())
    with pytest.raises(ValueError, match="malformed"):
        archiver.archive_packs(src_cfg, out_dir, ml_model="", specs=(spec,))


@budget(load="db")
def test_verify_detects_invalid_pgcopy_header(tmp_path):
    """Corrupting a knowledge .copy file header causes verify() to flag an invalid PGCOPY header."""
    src_cfg = builders.site_cfg(tmp_path / "src")
    with closing(db.connect(src_cfg)) as conn:
        sid, pf_id, _ = _seed_source_series(src_cfg, conn, with_override=False)

    out_dir = tmp_path / "regression"
    spec = archiver.SeriesSpec(sid, ("diverse",), "pages", (pf_id,), ())
    archiver.archive_packs(src_cfg, out_dir, ml_model="", specs=(spec,))
    (out_dir / "knowledge" / "decision.copy").write_bytes(b"not-a-pgcopy-file")
    problems = archiver.verify(out_dir)
    assert any("invalid PGCOPY binary header" in p for p in problems), f"unexpected problems: {problems}"


@budget(load="pure")
def test_verify_clip_sha_rejects_mismatch(monkeypatch):
    """Mismatched manifest vs live clip_sha256 fails fast at startup before seeding."""
    monkeypatch.setattr(ml_scorer, "clip_sha256", lambda _cfg: "live-sha-999")
    with pytest.raises(ValueError, match="CLIP SHA-256 mismatch"):
        e2e_regression.verify_clip_sha(base_cfg(), {"clip_sha256": "archive-sha-111"}, "clip_b32_v2")


@budget(load="pure")
def test_verify_clip_sha_names_ml_model_for_a_bundle_that_does_not_load(monkeypatch):
    """An archived model the program refuses (an older feature version) fails fast, naming --ml-model."""

    def refused(_cfg):
        raise errors.Unreachable(ml_scorer.SERVICE, "feature_version 1 != 2")

    monkeypatch.setattr(ml_scorer, "clip_sha256", refused)
    with pytest.raises(ValueError, match="--ml-model"):
        e2e_regression.verify_clip_sha(base_cfg(), {"clip_sha256": "archive-sha-111"}, "clip_b32_v6")


@budget(load="pure")
def test_drop_database_refuses_non_test_db_name():
    """drop_database refuses any database name that does not start with 'mp_test_'."""
    cfg = base_cfg()
    bad_cfg: config.Config = {**cfg, "database": {**cfg["database"], "name": "manga_pipeline"}}
    with pytest.raises(ValueError, match="non-test database"):
        e2e_regression.drop_database(bad_cfg)


@budget(load="pure")
def test_wire_platforms_populates_tapas_and_webtoons_fakes():
    """Frozen Tapas and Webtoons PlatformList payloads reconstruct the exact FakeTapas/FakeWebtoons records."""
    srcs = fake_sources_mod.fake_sources()
    fetched_map = {
        ("tapas", "episodes"): {
            "name": "tapas",
            "ref": "my-slug",
            "series_id": "12345",
            "episodes": [{"number": 1, "raw_title": "Ep. 1", "date": "2025-01-01", "id": 99}],
            "coverage": {"status": "complete", "reason": None},
        },
        ("webtoons", "episodes"): {
            "name": "webtoons",
            "ref": "webtoon:777",
            "episodes": [{"number": 1, "raw_title": "Episode 1", "date": "2025-01-02", "id": 100}],
            "coverage": {"status": "partial", "reason": "app-only"},
        },
    }
    e2e_regression.wire_platforms(srcs, fetched_map)
    assert srcs.tapas.series_id("my-slug") == "12345"
    assert srcs.tapas.episodes("12345") == ([(1, "Ep. 1", "2025-01-01", 99)], 1)
    assert srcs.webtoons.episodes("webtoon:777") == [(1, "Episode 1", "2025-01-02", 100)]
    assert srcs.webtoons.app_only("webtoon:777") is True


# --- Part 3: Report statistics, attribution & formatting unit tests


@budget(load="pure")
@pytest.mark.parametrize(
    ("row", "chapter_sk", "mode", "expected"),
    [
        (None, "Series A", "oracle", "unknown"),
        ({"determiner": "agreement", "series_key": "Series B"}, "Series A", "oracle", "cross_series_agreement"),
        ({"determiner": "human", "series_key": "Series B"}, "Series A", "oracle", "cross_series_agreement"),
        ({"determiner": "rule", "series_key": "Series A"}, "Series A", "oracle", "heuristic_rule"),
        ({"determiner": "ml", "series_key": "Series A"}, "Series A", "oracle", "ml_auto_junk"),
        ({"determiner": "human", "series_key": "Series A"}, "Series A", "oracle", "oracle"),
        ({"determiner": "claude", "series_key": "Series A"}, "Series A", "claude", "claude"),
        ({"determiner": "import", "series_key": "Series A"}, "Series A", "oracle", "import"),
    ],
    ids=["none", "agreement", "cross-target-agreement", "rule", "ml", "oracle", "claude", "import"],
)
def test_method_from_row_distinguishes_own_global_and_cross_target_agreement(row, chapter_sk, mode, expected):
    """Checks decision method attribution across determiners and cross-series agreement."""
    assert e2e_regression.method_from_row(row, chapter_sk, mode) == expected


@budget(load="pure")
@pytest.mark.parametrize(
    ("clause", "expected"),
    [
        ("width", "page_size"),
        ("tall", "page_size"),
        ("short", "page_size"),
        ("text", "page_text"),
        ("text 'discord': \"join our discord\"", "ocr_keyword"),
        ("offered", "offered"),
        ("offered by a person", "offered"),
        ("CLIP similarity 0.91 to decision 42", "clip_similarity"),
        ("CLIP linear score 0.88", "clip_linear"),
        ("near decision 12 (global) distance 3, aspect 1.0%", "near_decision"),
        ("seen in 3 chapters", "recurrence"),
        ("beside removed junk", "beside_junk"),
        ("tail piece after a credit band", "tail_piece"),
        ("something novel", "other"),
    ],
    ids=[
        "width",
        "tall",
        "short",
        "exact-text",
        "ocr-keyword",
        "offered-exact",
        "offered-phrase",
        "clip-sim",
        "clip-linear",
        "near",
        "recur",
        "beside",
        "tail-piece",
        "other",
    ],
)
def test_classify_trigger_covers_page_strip_ocr_and_clip_reasons(clause, expected):
    """Checks candidate trigger categorization across page-size, text, OCR, CLIP, and strip rules."""
    assert e2e_regression.classify_trigger(clause) == expected


@budget(load="pure")
def test_tally_dossier_counts_removed_blanked_and_row_crops():
    """tally_dossier counts remove_page, remove_rows, and judged_unit resolutions on pages and strips."""
    page_sig = "0f0f0f0f0f0f0f0f|0.7"
    band_sig = "5555aaaa5555aaaa|0.12"
    dossier = dossier_store.DossierRow(
        id=1,
        series_key="S",
        chapter_id=10,
        published_file_id=None,
        content_digest="d",
        decided_at="2026-01-01T00:00:00Z",
        rounds=1,
        units=3,
        proposals=0,
        natures={"junk": 3},
        resolutions={"removed": 2, "blanked": 1},
        segment_version=1,
        ocr_version=None,
        document={
            "edit": {
                "version": 1,
                "ops": [
                    {"op": "remove_page", "page": 0, "cause": {"kind": "unit", "unit": 0, "decision": 1, "rule": None}},
                    {
                        "op": "remove_rows",
                        "page": 1,
                        "rows": [0, 100],
                        "cause": {"kind": "unit", "unit": 1, "decision": None, "rule": "band_ocr"},
                    },
                ],
            }
        },
    )
    judged = [
        e2e_regression.JudgedUnitRow(1, 0, "S", "signature", page_sig, "junk", "human", 1, None, "removed", None),
        e2e_regression.JudgedUnitRow(
            1, 1, "S", "signature", band_sig, "junk", "rule", None, "band_ocr", "removed", None
        ),
        e2e_regression.JudgedUnitRow(1, 2, "S", "template", "tpl", "junk", "ml", 2, None, "blanked", None),
    ]
    tally = e2e_regression.EditTally(review_mode="oracle")
    e2e_regression.tally_dossier(dossier, judged, "pages", tally)
    assert tally.pages_dropped == 1
    assert tally.bands_cropped == 1
    assert tally.logos_blanked == 1
    assert tally.removed_counts[("signature", "oracle")] == 1
    assert tally.removed_counts[("signature", "heuristic_rule")] == 1
    assert tally.removed_counts[("template", "ml_auto_junk")] == 1


@budget(load="pure")
def test_format_report_markdown_escapes_pipes_and_renders_multiline_errors():
    """Markdown report renders multi-line errors in a code block and escapes '|' inside series table cells."""
    report = {
        "passed": False,
        "started_at": "2026-12-15T00:00:00+00:00",
        "selection": "pack-targets",
        "ml_model": "clip_b32_v2",
        "clip_sha256": "abcdef1234567890",
        "ml_auto_junk": True,
        "fast_convert": True,
        "mode": "oracle",
        "error": "must_catch failures:\n  s452 pf=57650 not removed",
        "stage_times": {"seed_seconds": 1.2, "total_seconds": 3.4},
        "junk_stats": {},
        "series": [
            {
                "prod_series_id": 452,
                "name": "Title | With Pipe",
                "layout": "strip",
                "chapters": 1,
                "pages_in": 10,
                "pages_out": 8,
                "junk": 120.0,
            }
        ],
    }
    md = e2e_regression.format_report_markdown(report)
    assert "# E2E Regression Report — FAIL" in md
    assert "```text\nmust_catch failures:\n  s452 pf=57650 not removed\n```" in md
    assert r"Title \| With Pipe" in md


@budget(load="pure")
def test_write_report_files_path_rules(tmp_path):
    """Checks .md, .json, and non-md/json suffix handling in write_report_files."""
    sample = {"passed": True, "stage_times": {}, "junk_stats": {}, "series": []}

    md1, js1 = e2e_regression.write_report_files(sample, tmp_path / "run.json", "pack-all")
    assert (md1.name, js1.name) == ("run.md", "run.json")
    assert md1.is_file()
    assert js1.is_file()

    md2, js2 = e2e_regression.write_report_files(sample, tmp_path / "out.v1", "pack-all")
    assert (md2.name, js2.name) == ("out.v1.md", "out.v1.json")
    assert md2.is_file()
    assert js2.is_file()

    md3, js3 = e2e_regression.write_report_files(sample, tmp_path / "plain", "pack-all")
    assert (md3.name, js3.name) == ("plain.md", "plain.json")
    assert md3.is_file()
    assert js3.is_file()


def _sample_report(**overrides):
    base = {
        "passed": True,
        "selection": "pack-all",
        "fast_convert": True,
        "mode": "oracle",
        "ml_model": "clip_b32_v8",
        "ml_auto_junk": True,
        "clip_sha256": "a" * 64,
        "manifest_sha256": "b" * 64,
        "oracle_sha256": "c" * 64,
        "published_files": [
            {
                "prod_series_id": 10,
                "orig_pf_id": 100,
                "identity": '["", null, "", "1", ""]',
                "library_path": "library/S/Ch.1.cbz",
                "pages_out": 3,
                "junk": 1.0,
                "sha256": "d" * 64,
                "pages_digest": "e" * 64,
            }
        ],
        "chapter_outcomes": [
            {
                "prod_series_id": 10,
                "orig_pf_id": 100,
                "kind": "download",
                "identity": '["", null, "", "1", ""]',
                "stage": "confirm",
                "status": "done",
                "notes": [],
                "last_error": None,
            }
        ],
    }
    return {**base, **overrides}


@budget(20.0, load="pool")
def test_e2e_report_records_digests_and_chapter_outcomes_on_pass_and_early_fail(tmp_path, monkeypatch):
    """Passing report includes pack hashes, file digests, and chapter outcomes; early failure never hits unbound var."""
    reg_dir, sid = _archive_synthetic_credit_pack(tmp_path / "ok", with_credit=True, must_catch_page=3)
    cfg = builders.site_cfg(tmp_path / "machine")
    monkeypatch.setattr(e2e_regression, "block_network", lambda _patch: None)

    report1 = e2e_regression.run_e2e(
        reg_dir,
        cfg,
        e2e_regression.RunOptions(pack="diverse", ml_model="", fast_convert=True),
    )
    report2 = e2e_regression.run_e2e(
        reg_dir,
        cfg,
        e2e_regression.RunOptions(pack="diverse", ml_model="", fast_convert=True),
    )
    assert report1["passed"] is True
    assert len(report1["manifest_sha256"]) == 64
    assert len(report1["oracle_sha256"]) == 64
    assert len(report1["published_files"]) == 1
    pf = report1["published_files"][0]
    assert pf["prod_series_id"] == sid
    assert isinstance(pf["orig_pf_id"], int)
    assert pf["library_path"].endswith(".cbz")
    assert len(pf["sha256"]) == 64
    assert len(pf["pages_digest"]) == 64
    assert len(report1["chapter_outcomes"]) == 1
    out = report1["chapter_outcomes"][0]
    assert (out["kind"], out["stage"], out["status"]) == ("download", "confirm", "done")
    assert isinstance(out["notes"], list)
    assert out["notes"] == sorted(out["notes"])
    assert any(n.startswith("convert:") for n in out["notes"])
    assert e2e_regression.compare_reports(report1, report2) == []

    # Corrupt archived original so _populate_fakes raises E2EAssertionError before returning `fakes`.
    orig_cbz = next((reg_dir / "originals").rglob("*.cbz"))
    orig_cbz.write_bytes(b"corrupted")
    with pytest.raises(e2e_regression.E2EAssertionError, match="SHA-256 mismatch") as exc_info:
        e2e_regression.run_e2e(
            reg_dir,
            cfg,
            e2e_regression.RunOptions(pack="diverse", ml_model="", fast_convert=True),
        )
    assert exc_info.value.report is not None
    assert exc_info.value.report["passed"] is False
    assert exc_info.value.report["published_files"] == []
    assert exc_info.value.report["chapter_outcomes"] == []


@budget(load="db")
def test_verify_outputs_and_chapter_outcomes_handle_null_suwayomi_and_junk_chapter(tmp_path):
    """Joined files (junk_chapter IS NULL) and chapters with NULL suwayomi_chapter_id never raise TypeError."""
    cfg = builders.site_cfg(tmp_path)
    cbz_path = Path(cfg["paths"]["library"]) / "Sample" / "Ch.1.cbz"
    cbz_path.parent.mkdir(parents=True, exist_ok=True)
    data = world_cbz(pages=3, seed="null-ids", credit=False)
    # Add valid ComicInfo.xml so _verify_one_cbz passes.
    buf = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(data)) as src, zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as dst:
        for info in src.infolist():
            dst.writestr(info, src.read(info.filename))
        dst.writestr(
            "ComicInfo.xml",
            b"<ComicInfo><Series>Sample</Series><Number>1</Number><PageCount>3</PageCount></ComicInfo>",
        )
    cbz_path.write_bytes(buf.getvalue())

    with closing(db.connect(cfg)) as conn:
        sid = builders.add_series(conn, "Sample", origin="new", kavita_library_id=4)
        with db.transaction(conn):
            conn.execute(
                """INSERT INTO series_conversion (series_id, layout, page_aspect, origin)
                VALUES (%s, 'pages', '[]', 'computed')""",
                (sid,),
            )
            conn.execute(
                """INSERT INTO published_file (series_id, identity, library_path, state, origin, junk_dossier)
                VALUES (%s, '["", null, "", "1", ""]', %s, 'confirmed', 'pipeline', NULL)""",
                (sid, config.to_stored(cfg, cbz_path)),
            )
            conn.execute(
                """INSERT INTO chapter (series_id, kind, identity, stage, status, discovered_at, updated_at)
                VALUES (%s, 'rewrite', '["", null, "", "1", ""]', 'confirm', 'done',
                    '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')""",
                (sid,),
            )
        _, pfs, outs = e2e_regression.verify_published_outputs(cfg, conn, 1, {}, {})
    assert len(pfs) == 1
    assert pfs[0]["prod_series_id"] is None
    assert pfs[0]["orig_pf_id"] is None
    assert len(pfs[0]["sha256"]) == 64
    assert len(pfs[0]["pages_digest"]) == 64
    assert len(outs) == 1
    assert outs[0]["prod_series_id"] is None
    assert outs[0]["orig_pf_id"] is None


@budget(load="pure")
def test_compare_reports_accepts_equal_and_ignores_last_error():
    before = _sample_report()
    after = _sample_report(chapter_outcomes=[{**before["chapter_outcomes"][0], "last_error": "OSError: mp-e2e-other"}])
    assert e2e_regression.compare_reports(before, after) == []


@budget(load="pure")
@pytest.mark.parametrize(
    ("patch", "needle"),
    [
        ({"passed": False}, "did not pass"),
        ({"published_files": []}, "published_files"),
        ({"chapter_outcomes": []}, "chapter_outcomes"),
        ({"selection": "pack-targets"}, "setting selection"),
        ({"fast_convert": False}, "setting fast_convert"),
        ({"mode": "claude"}, "setting mode"),
        ({"ml_model": "other"}, "setting ml_model"),
        ({"ml_auto_junk": False}, "setting ml_auto_junk"),
        ({"clip_sha256": "f" * 64}, "setting clip_sha256"),
        ({"manifest_sha256": "f" * 64}, "setting manifest_sha256"),
        ({"oracle_sha256": "f" * 64}, "setting oracle_sha256"),
    ],
)
def test_compare_reports_rejects_non_comparable_or_empty_reports(patch, needle):
    diffs = e2e_regression.compare_reports(_sample_report(), _sample_report(**patch))
    assert any(needle in d for d in diffs), diffs


@budget(load="pure")
def test_compare_reports_missing_keys_duplicates_and_field_diffs():
    base = _sample_report()
    no_files = {k: v for k, v in base.items() if k != "published_files"}
    assert any("published_files" in d for d in e2e_regression.compare_reports(base, no_files))
    no_outs = {k: v for k, v in base.items() if k != "chapter_outcomes"}
    assert any("chapter_outcomes" in d for d in e2e_regression.compare_reports(base, no_outs))

    dup = _sample_report(published_files=[base["published_files"][0], base["published_files"][0]])
    assert any("duplicate key" in d for d in e2e_regression.compare_reports(base, dup))

    for field, val in [
        ("library_path", "library/S/Ch.1-renamed.cbz"),
        ("sha256", "0" * 64),
        ("pages_digest", "0" * 64),
        ("pages_out", 4),
        ("junk", 2.0),
    ]:
        changed = _sample_report(published_files=[{**base["published_files"][0], field: val}])
        assert any(field in d for d in e2e_regression.compare_reports(base, changed)), field

    extra = _sample_report(
        published_files=[*base["published_files"], {**base["published_files"][0], "orig_pf_id": 101}]
    )
    assert any("extra in after" in d for d in e2e_regression.compare_reports(base, extra))
    assert any("missing in after" in d for d in e2e_regression.compare_reports(extra, base))

    bad_stage = _sample_report(chapter_outcomes=[{**base["chapter_outcomes"][0], "stage": "junk"}])
    assert any("stage" in d for d in e2e_regression.compare_reports(base, bad_stage))
    bad_status = _sample_report(chapter_outcomes=[{**base["chapter_outcomes"][0], "status": "needs_human"}])
    assert any("status" in d for d in e2e_regression.compare_reports(base, bad_status))
    bad_notes = _sample_report(chapter_outcomes=[{**base["chapter_outcomes"][0], "notes": ["kept notice"]}])
    assert any("notes" in d for d in e2e_regression.compare_reports(base, bad_notes))

    two_kinds = _sample_report(
        chapter_outcomes=[
            {**base["chapter_outcomes"][0], "orig_pf_id": None, "kind": "download"},
            {**base["chapter_outcomes"][0], "orig_pf_id": None, "kind": "rewrite"},
        ]
    )
    assert e2e_regression.compare_reports(two_kinds, two_kinds) == []

    no_manifest = {k: v for k, v in base.items() if k != "manifest_sha256"}
    assert any("manifest_sha256" in d for d in e2e_regression.compare_reports(no_manifest, no_manifest))
    empty_manifest = _sample_report(manifest_sha256="")
    assert any("manifest_sha256" in d for d in e2e_regression.compare_reports(empty_manifest, empty_manifest))

    no_sha = _sample_report(published_files=[{k: v for k, v in base["published_files"][0].items() if k != "sha256"}])
    assert any("sha256" in d for d in e2e_regression.compare_reports(no_sha, no_sha))
    empty_sha = _sample_report(published_files=[{**base["published_files"][0], "sha256": ""}])
    assert any("sha256" in d for d in e2e_regression.compare_reports(empty_sha, empty_sha))


@budget(30.0, load="pool")
def test_e2e_stop_for_human_resume_and_journal_replay(tmp_path):
    """--stop-for-human pauses with open question, --resume finishes + exports journal, --journal replays it."""
    reg_dir, _ = _archive_synthetic_credit_pack(tmp_path / "pack", with_credit=True, must_catch_page=3)
    mcfg = base_cfg()
    db_name = f"mp_test_e2e_hr_{os.getpid()}"
    scratch_dir: Path | None = None
    try:
        paused_rep = e2e_regression.run_e2e(
            reg_dir,
            mcfg,
            e2e_regression.RunOptions(
                pack="diverse",
                ml_model="",
                fast_convert=True,
                stop_for_human=True,
                db_name=db_name,
                enforce_network_guard=False,
            ),
        )
        assert paused_rep["paused"] is True
        scratch_dir = Path(paused_rep["scratch_dir"])
        sc_cfg = e2e_regression.real_load_machine(scratch_dir / "config.yaml", env={})
        with closing(db.connect(sc_cfg)) as conn:
            open_qs = e2e_regression.question_store.open_rows(conn)
            assert len(open_qs) == 1
            e2e_regression.review.decide(conn, [open_qs[0].id], "junk", None, db.now(conn))

        jpath = tmp_path / "exported" / "human.json"
        resumed_rep = e2e_regression.run_e2e(
            reg_dir,
            mcfg,
            e2e_regression.RunOptions(
                resume_dir=scratch_dir,
                fast_convert=True,
                export_journal_path=jpath,
                enforce_network_guard=False,
            ),
        )
        assert resumed_rep["passed"] is True
        assert resumed_rep["series"][0]["junk"] == 1
        assert jpath.is_file()
    finally:
        if scratch_dir is not None and scratch_dir.is_dir():
            try:
                e2e_regression.drop_database(e2e_regression.real_load_machine(scratch_dir / "config.yaml", env={}))
            finally:
                shutil.rmtree(scratch_dir, ignore_errors=True)

    # Fresh run replaying the exported journal against an empty oracle finishes cleanly with 0 unmatched questions.
    oracle_path = reg_dir / "knowledge" / archiver.ORACLE_FILE
    oracle = json.loads(oracle_path.read_text(encoding="utf-8"))
    for ser in oracle["series"].values():
        ser["series_decisions"] = []
        ser["series_ml_decisions"] = []
    oracle_path.write_text(json.dumps(oracle), encoding="utf-8")

    replayed_rep = e2e_regression.run_e2e(
        reg_dir,
        mcfg,
        e2e_regression.RunOptions(
            pack="diverse",
            ml_model="",
            fast_convert=True,
            journal_path=jpath,
            db_name=f"mp_test_e2e_jr_{os.getpid()}",
            enforce_network_guard=False,
        ),
    )
    assert replayed_rep["passed"] is True
    assert replayed_rep["series"][0]["junk"] == 1


@budget(load="db")
def test_restore_knowledge_strips_target_series_and_resume_validates_flags(tmp_path):
    """restore_knowledge strips target series' active + superseded decisions, and --resume validates flags."""
    src_cfg = builders.site_cfg(tmp_path / "src")
    expected_sig = images.sig_to_str(images.signature(Image.open(io.BytesIO(credit_page()))))

    with closing(db.connect(src_cfg)) as conn:
        sid, pf_id, _ = _seed_source_series(src_cfg, conn, with_override=False)
        with db.transaction(conn):
            new_id = int(
                db.one_row(
                    conn,
                    """INSERT INTO decision (series_key, nature, determiner, decided_at)
                    VALUES ('Old Rules Key', 'junk', 'human', '2026-01-02T00:00:00Z') RETURNING id""",
                )[0]
            )
            conn.execute(
                """INSERT INTO decision_key (decision_id, series_key, active, key_kind, key_value)
                VALUES (%s, 'Old Rules Key', TRUE, 'signature', %s)""",
                (new_id, expected_sig),
            )
            old_id = int(
                db.one_row(
                    conn,
                    """INSERT INTO decision (series_key, nature, determiner, decided_at, superseded_by, active)
                    VALUES ('Old Rules Key', 'content', 'human', '2026-01-01T00:00:00Z', %s, FALSE) RETURNING id""",
                    (new_id,),
                )[0]
            )
            conn.execute(
                """INSERT INTO decision_key (decision_id, series_key, active, key_kind, key_value)
                VALUES (%s, 'Old Rules Key', FALSE, 'signature', %s)""",
                (old_id, expected_sig),
            )
    out_dir = tmp_path / "regression"
    archiver.archive_packs(
        src_cfg,
        out_dir,
        ml_model="",
        specs=(archiver.SeriesSpec(sid, ("diverse",), "pages", (pf_id,), ()),),
    )
    assert archiver.verify(out_dir) == []
    dst_cfg = builders.site_cfg(tmp_path / "dst")
    with closing(db.connect(dst_cfg)) as dst_conn:
        e2e_regression.restore_knowledge(dst_conn, out_dir / "knowledge", ["Old Rules Key"])
        left = dst_conn.execute("SELECT count(*) FROM decision WHERE series_key = 'Old Rules Key'").fetchone()
        assert left is not None
        assert int(left[0]) == 0
    oracle = json.loads((out_dir / "knowledge" / archiver.ORACLE_FILE).read_text(encoding="utf-8"))

    qrow = question_store.QuestionRow(
        id=1,
        series_key="Old Rules Key",
        key_kind="signature",
        key_value=expected_sig,
        unsure=False,
        offered=False,
        reasons=("band_rule",),
        folder="q1",
        closed_at=None,
        reviews=0,
        review_id=None,
        review_open=0,
        meta=question_store.QuestionMeta(unit_kind="band"),
    )
    matched = e2e_regression.match_oracle_question(qrow, oracle["series"][str(sid)])
    assert matched is not None
    assert matched["key"] == expected_sig

    with pytest.raises(ValueError, match="Claude token"):
        e2e_regression.run_e2e(
            out_dir,
            base_cfg(),
            e2e_regression.RunOptions(resume_dir=tmp_path, use_claude=True, claude_token=None),
        )
    with pytest.raises(ValueError, match="--resume cannot be combined"):
        e2e_regression.run_e2e(
            out_dir,
            base_cfg(),
            e2e_regression.RunOptions(resume_dir=tmp_path, journal_path=tmp_path / "j.json"),
        )


@budget(load="pure")
def test_check_manifest_version_rejects_v1_pack_before_drop_database(tmp_path, monkeypatch):
    """A schema_version=1 manifest raises ValueError at load time before drop_database is ever called."""
    reg_dir = tmp_path / "v1_pack"
    (reg_dir / "knowledge").mkdir(parents=True)
    (reg_dir / archiver.MANIFEST_FILE).write_text(json.dumps({"schema_version": 1, "series": []}), encoding="utf-8")
    (reg_dir / "knowledge" / archiver.ORACLE_FILE).write_text(
        json.dumps({"schema_version": 1, "series": {}}), encoding="utf-8"
    )
    dropped = False

    def fail_drop(_cfg):
        nonlocal dropped
        dropped = True

    monkeypatch.setattr(e2e_regression, "drop_database", fail_drop)
    with pytest.raises(ValueError, match=r"unsupported schema_version 1.*archive_regression_packs"):
        e2e_regression.run_e2e(reg_dir, base_cfg(), e2e_regression.RunOptions(pack="diverse"))
    assert dropped is False


@budget(load="db")
def test_archive_packs_refuses_carry_over_existing_oracle_and_v1_inplace_overwrite(tmp_path):
    """Refuses --carry-expected-new-from when out oracle exists, and refuses overwriting a v1 pack in place."""
    src_cfg = builders.site_cfg(tmp_path / "src")
    with closing(db.connect(src_cfg)) as conn:
        sid, pf_id, _ = _seed_source_series(src_cfg, conn, with_override=False)
    spec = archiver.SeriesSpec(sid, ("diverse",), "pages", (pf_id,), ())

    v1_dir = tmp_path / "v1_pack"
    v1_dir.mkdir()
    (v1_dir / archiver.MANIFEST_FILE).write_text(json.dumps({"schema_version": 1, "series": []}), encoding="utf-8")
    with pytest.raises(ValueError, match=r"refusing to overwrite.*schema_version=1"):
        archiver.archive_packs(src_cfg, v1_dir, ml_model="", specs=(spec,))

    out_dir = tmp_path / "v2_pack"
    archiver.archive_packs(src_cfg, out_dir, ml_model="", specs=(spec,))
    carry = tmp_path / "carry.json"
    carry.write_text(json.dumps({"schema_version": 1, "series": {}}), encoding="utf-8")
    with pytest.raises(ValueError, match="refusing --carry-expected-new-from"):
        archiver.archive_packs(src_cfg, out_dir, ml_model="", specs=(spec,), carry_expected_new_from=carry)


@budget(load="pure")
def test_keys_match_uses_same_variant_for_spot_templates():
    """Spot template keys match perceptually via marks.same_variant, matching question_store."""
    arr = np.full((12, 12), 200, dtype=np.uint8)
    arr[2:10, 2:10] = 20
    buf_a = io.BytesIO()
    Image.fromarray(arr, mode="L").save(buf_a, format="PNG")
    tpl_a = marks.Template.from_png(buf_a.getvalue())
    arr_b = arr.copy()
    arr_b[3, 3] = 25
    buf_b = io.BytesIO()
    Image.fromarray(arr_b, mode="L").save(buf_b, format="PNG")
    tpl_b = marks.Template.from_png(buf_b.getvalue())
    key_a, key_b = tpl_a.key_text(), tpl_b.key_text()
    assert key_a != key_b
    assert e2e_regression.keys_match("template", key_a, key_b) is True


@budget(load="pure")
def test_spy_candidates_reads_spot_and_placement_from_lookup_extras(monkeypatch):
    """spy_candidates uses lookup.extras, spot reps[0], placement key_value, and unit semantic_only."""
    unit: segment.Unit = {
        "id": 5,
        "kind": "block",
        "rows": (0, 20),
        "box": (0, 0, 1000, 20),
        "pages": [],
        "zone": "last",
        "ground": "own",
        "signature": "sig-block-key",
        "parent": None,
        "members": [],
        "page_index": 0,
        "page_end": None,
        "seams": [],
    }
    spot: propose_lookup.Spot = {
        "id": 10,
        "kind": "spot",
        "variant": 0,
        "reps": ("rep-a",),
        "page": 0,
        "tight": (0, 0, 10, 10),
        "box": (0, 0, 10, 10),
        "rows": (0, 10),
        "fill": (255, 255, 255),
        "ring_frac": 1.0,
        "template": "spot-tpl-key",
        "ground": "plain",
        "parent": None,
    }
    placement: propose_lookup.Placement = {
        "id": 20,
        "kind": "placement",
        "template_id": "0" * 32,
        "decision_id": 1,
        "key_value": "place-tpl-key",
        "page": 0,
        "tight": (0, 0, 10, 10),
        "box": (0, 0, 10, 10),
        "rows": (0, 10),
        "fill": (255, 255, 255),
        "ring_frac": 1.0,
        "ground": "plain",
        "tpl_kind": "paint",
        "pad_top": 0,
        "pad_bottom": 0,
        "shape": False,
        "mask": "",
        "flat": False,
        "infill": False,
        "parent": None,
    }
    extras = propose_lookup.PageScanExtras(placements=(placement,), spots=(spot,), spot_groups=(), text_features={})
    lookup = propose_lookup.LookupResult(
        judgements={},
        margined_leaves={},
        parent_of={},
        members_of={},
        extras=extras,
        repeating=propose_lookup.RepeatingResult(repeating_keys=(), credit_start=None, watermark_unit_ids=frozenset()),
    )
    fake_res = propose.ProposeResult(
        lookup=lookup,
        proposals={
            5: propose.Proposal(unit_id=5, reasons=(propose.REASON_SEMANTIC,)),
            10: propose.Proposal(unit_id=10, reasons=(propose.REASON_SPOT,)),
            20: propose.Proposal(unit_id=20, reasons=(propose.REASON_KEYWORD,)),
        },
        suppressed_parents=frozenset(),
        evidence={},
        sightings=(),
        skipped_ocr_ids=frozenset(),
    )
    monkeypatch.setattr(propose, "run", lambda _cv, _units, _decisions, _opts: fake_res)
    decisions = decision_store.Decisions.of_index(decision_store.Index((), ()), "Series A")
    opts = propose.ProposeOptions(words={"keywords": [], "weak": [], "paired": [], "suppress": []})
    cv = canvas.Canvas(
        width=1000,
        height=100,
        pages=(),
        end_zones=canvas.EndZones(0, 0, (), ()),
        split=None,
        layout="pages",
        page_shape=None,
    )
    spy = e2e_regression.CandidateSpy()
    with e2e_regression.spy_candidates(spy):
        propose.run(cv, (unit,), decisions, opts)

    unit_ident = ("Series A", "signature", "sig-block-key")
    spot_ident = ("Series A", "template", "rep-a")
    place_ident = ("Series A", "template", "place-tpl-key")
    assert spy.picked[unit_ident] == {
        "kind": "block",
        "reasons": {propose.REASON_SEMANTIC},
        "semantic_only": True,
    }
    assert spy.picked[spot_ident] == {
        "kind": "spot",
        "reasons": {propose.REASON_SPOT},
        "semantic_only": False,
    }
    assert spy.picked[place_ident] == {
        "kind": "placement",
        "reasons": {propose.REASON_KEYWORD},
        "semantic_only": False,
    }
    assert spy.semantic_only == {unit_ident}


@budget(30.0, load="pool")
def test_e2e_keep_series_decisions_aligns_prod_rules_key_and_override(tmp_path, monkeypatch):
    """keep_series_decisions=True aligns admitted rules_key + override to prod_rules_key so kept decisions match."""
    reg_dir, _ = _archive_synthetic_credit_pack(
        tmp_path / "pack", with_credit=True, must_catch_page=3, clear_oracle=True
    )
    captured: dict[str, object] = {}
    orig_align = e2e_regression.align_prod_rules_keys
    orig_seed = e2e_regression.seed_series_conversion

    def spy_align(cfg, selected, s2p, p2s):
        out = orig_align(cfg, selected, s2p, p2s)
        captured["s2p"] = dict(out)
        captured["override_exists"] = (Path(cfg["paths"]["naming_overrides"]) / "Old Rules Key.yaml").is_file()
        with closing(db.connect(cfg)) as conn:
            captured["rules_key"] = str(db.one_row(conn, "SELECT rules_key FROM series")["rules_key"])
        return out

    def spy_seed(cfg, selected, p2s):
        count = orig_seed(cfg, selected, p2s)
        captured["seeded"] = count
        with closing(db.connect(cfg)) as conn:
            row = db.one_row(conn, "SELECT layout, origin FROM series_conversion")
            captured["sc_layout"] = str(row["layout"])
            captured["sc_origin"] = str(row["origin"])
        return count

    monkeypatch.setattr(e2e_regression, "align_prod_rules_keys", spy_align)
    monkeypatch.setattr(e2e_regression, "seed_series_conversion", spy_seed)
    rep = e2e_regression.run_e2e(
        reg_dir,
        base_cfg(),
        e2e_regression.RunOptions(
            pack="diverse",
            ml_model="",
            fast_convert=True,
            keep_series_decisions=True,
            db_name=f"mp_test_e2e_kpd_{os.getpid()}",
            enforce_network_guard=False,
        ),
    )
    assert rep["passed"] is True
    assert rep.get("paused") is not True
    assert rep["series"][0]["junk"] == 1
    assert rep["stage_times"]["process_rounds"][0]["open_candidates"] == 0
    s2p = captured["s2p"]
    assert isinstance(s2p, dict)
    assert "Old Rules Key" in s2p
    assert "The Brand New Thing" not in s2p
    assert captured["override_exists"] is True
    assert captured["rules_key"] == "Old Rules Key"
    assert captured["seeded"] == 1
    assert captured["sc_layout"] == "pages"
    assert captured["sc_origin"] == "record"


@budget(load="db")
def test_run_claude_review_allow_unsure_behavior(tmp_path, monkeypatch):
    """run_claude_review returns cleanly on unsure questions when allow_unsure=True, else raises."""
    cfg = builders.site_cfg(tmp_path / "site")
    with closing(db.connect(cfg)) as conn, db.transaction(conn):
        conn.execute(
            """INSERT INTO question (
                series_key, key_kind, key_value, reasons, folder, unsure, reviews, created_at, meta
            ) VALUES ('Series A', 'signature', '0f0f0f0f0f0f0f0f|0.7', '["keyword"]', 'f1', TRUE, 1,
                      '2026-01-01T00:00:00Z', '{}'::jsonb)"""
        )

    class _OkProc:
        returncode = 0

    monkeypatch.setattr(e2e_regression.subprocess, "run", lambda *_a, **_kw: _OkProc())
    e2e_regression.run_claude_review(cfg, tmp_path / "config.yaml", "tok", allow_unsure=True)
    with pytest.raises(e2e_regression.E2EAssertionError, match="unsure/stuck"):
        e2e_regression.run_claude_review(cfg, tmp_path / "config.yaml", "tok", allow_unsure=False)


@budget(load="db")
def test_align_prod_rules_keys_handles_swaps_collisions_and_resume_skip(tmp_path):
    """align_prod_rules_keys handles swaps/stale overrides safely, rejects collisions, and resume skips re-staging."""
    cfg = builders.site_cfg(tmp_path / "site")
    overrides_dir = Path(cfg["paths"]["naming_overrides"])
    overrides_dir.mkdir(parents=True, exist_ok=True)
    (overrides_dir / "Alpha.yaml").write_text("source_titles: false\n", encoding="utf-8")
    (overrides_dir / "Beta.yaml").write_text("source_titles: true\n", encoding="utf-8")

    with closing(db.connect(cfg)) as conn:
        s_a = builders.add_series(conn, "Alpha", origin="new", kavita_library_id=4)
        s_b = builders.add_series(conn, "Beta", origin="new", kavita_library_id=4)
        s_c = builders.add_series(conn, "Delta", origin="new", kavita_library_id=4)
        s_other = builders.add_series(conn, "Gamma", origin="new", kavita_library_id=4)
        with db.transaction(conn):
            conn.execute("UPDATE series SET rules_key = 'Alpha' WHERE id = %s", (s_a,))
            conn.execute("UPDATE series SET rules_key = 'Beta' WHERE id = %s", (s_b,))
            conn.execute("UPDATE series SET rules_key = 'Delta' WHERE id = %s", (s_c,))
            conn.execute("UPDATE series SET rules_key = 'Taken' WHERE id = %s", (s_other,))

    # 3-way cycle Alpha (ov=a) -> Beta (ov=b) -> Delta (ov=none) -> Alpha: no overwrite corruption, no stale Alpha.yaml.
    selected = [
        {"prod_series_id": 10, "prod_rules_key": "Beta", "has_override": True},
        {"prod_series_id": 20, "prod_rules_key": "Delta", "has_override": True},
        {"prod_series_id": 30, "prod_rules_key": "Alpha", "has_override": False},
    ]
    aligned = e2e_regression.align_prod_rules_keys(
        cfg,
        selected,
        {"Alpha": 10, "Beta": 20, "Delta": 30},
        {10: s_a, 20: s_b, 30: s_c},
    )
    assert aligned == {"Beta": 10, "Delta": 20, "Alpha": 30}
    assert (overrides_dir / "Beta.yaml").read_text(encoding="utf-8") == "source_titles: false\n"
    assert (overrides_dir / "Delta.yaml").read_text(encoding="utf-8") == "source_titles: true\n"
    assert not (overrides_dir / "Alpha.yaml").exists()
    with closing(db.connect(cfg)) as conn:
        rks = dict(conn.execute("SELECT id, rules_key FROM series").fetchall())
    assert rks[s_a] == "Beta"
    assert rks[s_b] == "Delta"
    assert rks[s_c] == "Alpha"

    # Duplicate prod_rules_key among selected raises E2EAssertionError.
    with pytest.raises(e2e_regression.E2EAssertionError, match="collision"):
        e2e_regression.align_prod_rules_keys(
            cfg,
            [
                {"prod_series_id": 10, "prod_rules_key": "Same", "has_override": False},
                {"prod_series_id": 20, "prod_rules_key": "Same", "has_override": False},
            ],
            {"Beta": 10, "Alpha": 20},
            {10: s_a, 20: s_b},
        )

    # Collision with an unselected DB series raises E2EAssertionError.
    with pytest.raises(e2e_regression.E2EAssertionError, match="unselected"):
        e2e_regression.align_prod_rules_keys(
            cfg,
            [{"prod_series_id": 10, "prod_rules_key": "Taken", "has_override": False}],
            {"Beta": 10},
            {10: s_a},
        )

    # populate_fakes(stage_overrides=False) must not re-stage an override under _admitted_rules_key on resume.
    reg_dir = tmp_path / "reg"
    (reg_dir / "overrides").mkdir(parents=True, exist_ok=True)
    (reg_dir / "overrides" / "s10.yaml").write_text("source_titles: true\n", encoding="utf-8")
    entry = {
        "prod_series_id": 10,
        "name": "Alpha",
        "comicinfo_series": "Alpha",
        "has_override": True,
        "source_ids": [],
        "fetched": [],
        "chapters": [],
    }
    e2e_regression.populate_fakes(cfg, [entry], reg_dir, stage_overrides=False)
    assert not (overrides_dir / "Alpha.yaml").exists()


@budget(load="db")
def test_replay_human_source_ids_unblocks_conflicting_series(tmp_path, monkeypatch):
    """replay_human_source_ids applies human IDs (incl. none), unholds needs_human, skips admitted."""
    cfg = builders.site_cfg(tmp_path / "site")
    with closing(db.connect(cfg)) as conn:
        s_held = builders.add_series(conn, "Held", origin="new", kavita_library_id=4)
        s_ok = builders.add_series(conn, "Pending", origin="new", kavita_library_id=4)
        s_done = builders.add_series(conn, "Admitted", origin="new", kavita_library_id=4)
        with db.transaction(conn):
            conn.execute("UPDATE series SET admitted_at = NULL, status = 'needs_human' WHERE id = %s", (s_held,))
            conn.execute("UPDATE series SET admitted_at = NULL, status = 'ok' WHERE id = %s", (s_ok,))
            conn.execute(
                "UPDATE series SET admitted_at = '2026-01-01T00:00:00Z', status = 'ok' WHERE id = %s", (s_done,)
            )
            conn.execute(
                "INSERT INTO suwayomi_manga (manga_id, series_id, title, source_id) VALUES "
                "(101, %s, 'Held', '1'), (102, %s, 'Pending', '1'), (103, %s, 'Admitted', '1')",
                (s_held, s_ok, s_done),
            )

    selected = [
        {
            "prod_series_id": 10,
            "source_ids": [
                {"source": "anilist", "origin": "human", "source_id": "206858"},
                {"source": "mangadex", "origin": "mangadex", "source_id": "ignore-me"},
            ],
        },
        {
            "prod_series_id": 20,
            "source_ids": [{"source": "mangabaka", "origin": "human", "source_id": "none"}],
        },
        {
            "prod_series_id": 30,
            "source_ids": [{"source": "anilist", "origin": "human", "source_id": "999999"}],
        },
    ]
    calls: list[tuple[str, tuple[object, ...]]] = []
    orig_set_id = e2e_regression.metadata_human.set_id
    orig_new = e2e_regression.metadata_human.new_series

    def spy_set_id(conn, sid, src, val):
        calls.append(("set_id", (sid, src, val)))
        return orig_set_id(conn, sid, src, val)

    def spy_new(conn, sid, name=None):
        calls.append(("new_series", (sid, name)))
        return orig_new(conn, sid, name)

    monkeypatch.setattr(e2e_regression.metadata_human, "set_id", spy_set_id)
    monkeypatch.setattr(e2e_regression.metadata_human, "new_series", spy_new)

    replayed = e2e_regression.replay_human_source_ids(cfg, selected, {101: 10, 102: 20, 103: 30})
    assert replayed == 2
    assert calls == [
        ("set_id", (s_held, "anilist", "206858")),
        ("new_series", (s_held, None)),
        ("set_id", (s_ok, "mangabaka", None)),
    ]
    with closing(db.connect(cfg)) as conn:
        st_held = db.one_row(conn, "SELECT status FROM series WHERE id = %s", (s_held,))["status"]
        done_ids = conn.execute("SELECT 1 FROM series_source_id WHERE series_id = %s", (s_done,)).fetchall()
    assert st_held == "ok"
    assert done_ids == []


@budget(load="db")
def test_seed_series_conversion_preserves_layout_and_page_aspect(tmp_path):
    """seed_series_conversion writes origin='record', guards page_aspect, and leaves existing rows alone."""
    cfg = builders.site_cfg(tmp_path / "site")
    with closing(db.connect(cfg)) as conn:
        s_pages = builders.add_series(conn, "PagesWithAspect", origin="new", kavita_library_id=4)
        s_empty = builders.add_series(conn, "PagesEmpty", origin="new", kavita_library_id=4)
        s_null = builders.add_series(conn, "PagesNull", origin="new", kavita_library_id=4)
        s_strip = builders.add_series(conn, "Strip", origin="new", kavita_library_id=4)
        s_exist = builders.add_series(conn, "Existing", origin="new", kavita_library_id=4)
        with db.transaction(conn):
            conn.execute(
                "INSERT INTO series_conversion (series_id, layout, page_aspect, aspect_origin, origin) "
                "VALUES (%s, 'pages', '[1.5]', 'computed', 'override')",
                (s_exist,),
            )

    selected = [
        {"prod_series_id": 1, "layout": "pages", "page_aspect": "[1.422, 1.667]"},
        {"prod_series_id": 2, "layout": "pages", "page_aspect": "[]"},
        {"prod_series_id": 3, "layout": "pages", "page_aspect": None},
        {"prod_series_id": 4, "layout": "strip", "page_aspect": "[1.422]"},
        {"prod_series_id": 5, "layout": "strip", "page_aspect": None},
    ]
    p2s = {1: s_pages, 2: s_empty, 3: s_null, 4: s_strip, 5: s_exist}
    seeded = e2e_regression.seed_series_conversion(cfg, selected, p2s)
    assert seeded == 4

    with closing(db.connect(cfg)) as conn:
        rows = {
            int(r["series_id"]): (r["layout"], r["page_aspect"], r["aspect_origin"], r["origin"])
            for r in conn.execute(
                "SELECT series_id, layout, page_aspect, aspect_origin, origin FROM series_conversion"
            ).fetchall()
        }
    assert rows[s_pages] == ("pages", "[1.422, 1.667]", "record", "record")
    assert rows[s_empty] == ("pages", None, None, "record")
    assert rows[s_null] == ("pages", None, None, "record")
    assert rows[s_strip] == ("strip", None, None, "record")
    assert rows[s_exist] == ("pages", "[1.5]", "computed", "override")

    with pytest.raises(e2e_regression.E2EAssertionError, match="page_aspect"):
        e2e_regression.seed_series_conversion(
            cfg,
            [{"prod_series_id": 1, "layout": "pages", "page_aspect": '["bad"]'}],
            p2s,
        )


@budget(load="db")
def test_run_intake_phase_runs_third_pass_when_human_ids_replayed(tmp_path, monkeypatch):
    """run_intake_phase runs pass 1 -> replay -> pass 2, adding pass 3 only when replay returns > 0."""
    cfg = builders.site_cfg(tmp_path / "site")
    with closing(db.connect(cfg)) as conn:
        sid = builders.add_series(conn, "Replayed", origin="new", kavita_library_id=4)
        with db.transaction(conn):
            conn.execute(
                "UPDATE series SET admitted_at = '2026-01-01T00:00:00Z', rules_key = 'Replayed' WHERE id = %s",
                (sid,),
            )
            conn.execute(
                "INSERT INTO suwayomi_manga (manga_id, series_id, title, source_id) VALUES (201, %s, 'Replayed', '1')",
                (sid,),
            )

    events: list[str] = []
    monkeypatch.setattr(e2e_regression, "_run_part", lambda _cfg, _part, _fakes: events.append("intake"))

    def spy_replay_one(*_a):
        events.append("replay")
        return 1

    def spy_replay_zero(*_a):
        events.append("replay")
        return 0

    monkeypatch.setattr(e2e_regression, "replay_human_source_ids", spy_replay_one)
    fakes = e2e_regression.populate_fakes(cfg, [], tmp_path)
    fakes.manga_to_prod[201] = 42
    selected = [{"prod_series_id": 42, "prod_rules_key": "Replayed", "layout": "pages", "has_override": False}]
    timings = e2e_regression.StageTimings()
    e2e_regression.run_intake_phase(cfg, fakes, selected, timings, keep_series_decisions=False)
    assert events == ["intake", "replay", "intake", "intake"]

    events.clear()
    monkeypatch.setattr(e2e_regression, "replay_human_source_ids", spy_replay_zero)
    e2e_regression.run_intake_phase(cfg, fakes, selected, timings, keep_series_decisions=False)
    assert events == ["intake", "replay", "intake"]


@budget(load="pure")
@pytest.mark.parametrize("args", [["--claude"], ["--model", "a-model"]])
def test_claude_and_its_model_go_together(capsys, args):
    with pytest.raises(SystemExit):
        e2e_regression.main(args)
    assert "go together" in capsys.readouterr().err
