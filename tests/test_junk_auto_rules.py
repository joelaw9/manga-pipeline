"""Unit tests for deterministic non-ML junk rules (`manga_pipeline.junk.auto_rules`)."""

import cv2
import numpy as np

from manga_pipeline.junk import auto_rules, junk_domains, ocr

from tests.timing import budget

WORDS: ocr.WordLists = {
    "keywords": ["discord", "repost*", "clean*", "next chapter preview", ".com", ".top", ".me", "*scans"],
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
def test_band_verdict_auto_junks_credit_band_and_auto_keeps_art_slice():
    credit_meta: auto_rules.BandMeta = {
        "plain_frac": 0.85,
        "seam_ink": 0.0,
        "max_seam_ink": 0.0,
        "ocr_text": "Join our Discord!",
        "qr_urls": [],
    }
    assert auto_rules.band_verdict(credit_meta, 100, WORDS) == "junk"

    art_meta: auto_rules.BandMeta = {
        "plain_frac": 0.40,
        "seam_ink": 0.35,
        "max_seam_ink": 0.50,
        "ocr_text": "hello there",
        "qr_urls": [],
    }
    assert auto_rules.band_verdict(art_meta, 100, WORDS) == "keep"

    suppressed_meta: auto_rules.BandMeta = {
        "plain_frac": 0.90,
        "seam_ink": 0.0,
        "max_seam_ink": 0.0,
        "ocr_text": "All Rights Reserved Yen Press asura.gg",
        "qr_urls": ["https://discord.gg/abc123"],
    }
    assert auto_rules.band_verdict(suppressed_meta, 100, WORDS) is None, "junk.suppress cancels auto-junk"

    for weak_text in ("Trust.me", "Trust.me, I will clean it", "on.top", "Visit example.com"):
        weak_meta: auto_rules.BandMeta = {
            "plain_frac": 0.90,
            "seam_ink": 0.0,
            "max_seam_ink": 0.0,
            "ocr_text": weak_text,
            "qr_urls": [],
        }
        assert auto_rules.band_verdict(weak_meta, 100, WORDS) is None, (
            f"weak-only hit {weak_text!r} must not auto-crop without review"
        )

    preview_meta: auto_rules.BandMeta = {
        "plain_frac": 0.85,
        "seam_ink": 0.0,
        "max_seam_ink": 0.0,
        "ocr_text": "NEXT CHAPTER PREVIEW",
        "qr_urls": [],
    }
    assert auto_rules.band_verdict(preview_meta, 100, WORDS) == "junk"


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
