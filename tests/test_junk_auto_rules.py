"""Unit tests for deterministic non-ML junk rules (`manga_pipeline.junk.auto_rules`)."""

import cv2
import numpy as np

from manga_pipeline.junk import auto_rules, groups, junk_domains, ocr, runner, sheet_draw, subsplit
from scripts import legacy_info, mine_junk_domains, train_junk_ml

from tests.timing import budget

WORDS: ocr.WordLists = {
    "keywords": ["discord", "repost*", "clean*", ".com", ".top", ".me", "*scans"],
    "weak": [".com", ".top", ".me", "*scans"],
    "paired": ["clean*"],
    "suppress": ["yen press", "all rights reserved"],
}


@budget()
def test_band_metrics_distinguishes_plain_credit_band_from_art_slice():
    plain = np.full((80, 200, 3), 255, dtype=np.uint8)
    plain[30:50, 40:160] = 20  # centred text block, clean top/bottom seams
    m_plain = auto_rules.band_metrics(plain)
    assert m_plain["plain_frac"] >= 0.75
    assert m_plain["seam_ink"] == 0.0

    art = np.full((80, 200, 3), 255, dtype=np.uint8)
    art[:, :100] = 30  # dense dark art crossing both top and bottom seams
    m_art = auto_rules.band_metrics(art)
    assert m_art["seam_ink"] > 0.30


@budget()
def test_domain_or_qr_junk_matches_pure_domains_and_discord_qr_only():
    assert auto_rules.domain_or_qr_junk("Read on asura.gg now", [], WORDS) == auto_rules.RULE_DOMAIN_JUNK
    assert auto_rules.domain_or_qr_junk("normal dialogue", [], WORDS) is None
    assert auto_rules.domain_or_qr_junk("", ["https://discord.gg/39RyGvFKbk"], WORDS) == auto_rules.RULE_QR_JUNK
    assert auto_rules.domain_or_qr_junk("", ["https://asuracomic.net/ch1"], WORDS) == auto_rules.RULE_QR_JUNK
    assert auto_rules.domain_or_qr_junk("", ["https://author-blog.example.com"], WORDS) is None
    assert "asura.gg" in junk_domains.PURE_JUNK_DOMAINS


@budget()
def test_subdomain_matches_pure_junk_domain_and_qr_urls_decodes_single_and_multi_qr():
    assert auto_rules.domain_or_qr_junk("Visit www.asuracomic.net today", [], WORDS) == auto_rules.RULE_DOMAIN_JUNK
    enc = cv2.QRCodeEncoder.create()
    q1 = cv2.resize(enc.encode("https://discord.gg/test123"), (120, 120), interpolation=cv2.INTER_NEAREST)
    q2 = cv2.resize(enc.encode("https://asuracomic.net/ch1"), (120, 120), interpolation=cv2.INTER_NEAREST)
    canvas = np.full((180, 340, 3), 255, dtype=np.uint8)
    canvas[30:150, 30:150] = np.repeat(q1[..., None], 3, axis=2)
    assert auto_rules.qr_urls(canvas) == ["https://discord.gg/test123"]
    canvas[30:150, 190:310] = np.repeat(q2[..., None], 3, axis=2)
    assert set(auto_rules.qr_urls(canvas)) == {"https://discord.gg/test123", "https://asuracomic.net/ch1"}


@budget()
def test_unified_constant_bindings():
    assert groups.SHEET_LONG_EDGE == sheet_draw.SHEET_LONG_EDGE
    assert groups.SHEET_PIXELS == sheet_draw.SHEET_PIXELS
    assert runner.PROACTIVE_MIN_NORM_HEIGHT == ocr.MAX_WEAK_PX
    assert subsplit.SAFE_URL_DOMAINS <= mine_junk_domains.EXCLUDED_DOMAINS
    assert train_junk_ml.REWRITE_SOURCES == legacy_info.REWRITE_SOURCES
