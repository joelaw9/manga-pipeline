"""Tests for `manga_pipeline.junk.determine` (Phase 3.5)."""

import numpy as np
from PIL import Image

from manga_pipeline import images
from manga_pipeline.junk import auto_rules, canvas, decision_store, determine, ocr, propose, segment
from manga_pipeline.junk.decision_store import DecisionRow

from tests.timing import budget

WORDS: ocr.WordLists = {
    "keywords": ["discord", "credit", "join", "server"],
    "weak": ["credit"],
    "paired": ["server"],
    "suppress": ["official release"],
}


def _sig(word: int, *, aspect: float = 0.7) -> str:
    return images.sig_to_str(((word,), aspect))


def _flip_bits(word: int, count: int) -> int:
    return word ^ ((1 << count) - 1)


def _unit(
    uid: int,
    kind: segment.UnitKind,
    rows: tuple[int, int],
    sig: str,
    **extra: object,
) -> segment.Unit:
    raw_page = extra.get("page")
    page = raw_page if isinstance(raw_page, int) else 0
    zone: canvas.Zone = "last"
    raw_zone = extra.get("zone")
    if raw_zone in ("first", "last", "body"):
        zone = raw_zone
    parent = extra.get("parent")
    members = extra.get("members")
    page_end = extra.get("page_end")
    pe: segment.PageEnd | None = page_end if page_end in ("top", "bottom") else None
    seams = extra.get("seams")
    raw_y0 = extra.get("y0")
    y0 = raw_y0 if isinstance(raw_y0, int) else rows[0]
    raw_y1 = extra.get("y1")
    y1 = raw_y1 if isinstance(raw_y1, int) else rows[1]
    return {
        "id": uid,
        "kind": kind,
        "rows": rows,
        "box": (0, rows[0], 1000, rows[1]),
        "pages": [{"page": page, "y0": y0, "y1": y1}],
        "zone": zone,
        "ground": "own",
        "signature": sig,
        "parent": parent if isinstance(parent, int) else None,
        "members": [int(m) for m in members] if isinstance(members, list) else [],
        "page_index": page if kind == "leaf" else None,
        "page_end": pe,
        "seams": list(seams) if isinstance(seams, list) else [],
    }


def _drow(did: int, series_key: str, nature: str) -> DecisionRow:
    return DecisionRow(
        id=did,
        series_key=series_key,
        nature=nature,
        determiner="claude",
        subject=None,
        origin=None,
        tags=(),
        command=None,
        found_by=None,
        resolves=None,
        images=None,
        decided_at="2026-12-20T00:00:00Z",
        written_by=None,
        retired_by=None,
        superseded_by=None,
        active=True,
        geometry=None,
    )


def _tag_color(im: Image.Image) -> tuple[int, int, int]:
    """Read the unique marker colour painted in column 0..4 of row 0 of a unit band."""
    px = np.asarray(im)[0, 0]
    return (int(px[0]), int(px[1]), int(px[2]))


def _paint_band(arr: np.ndarray, y0: int, y1: int, rgb: tuple[int, int, int]) -> None:
    arr[y0:y1, :] = rgb


@budget(load="fs")
def test_rule1_all_guards_pixel_break_qr_suppress_members_and_body(tmp_path):
    # Colour-coded bands so OCR/QR stubs are order-independent and unambiguously verify every single guard.
    arr = np.full((4200, 1000, 3), 255, dtype=np.uint8)
    _paint_band(arr, 0, 200, (255, 0, 10))  # u0: text domain -> rule:domain-junk
    _paint_band(arr, 200, 400, (255, 0, 20))  # u1: QR junk ONLY (non-domain text) -> rule:domain-junk (D35)
    _paint_band(arr, 400, 1250, (255, 0, 30))  # u2: height 850 > 800 -> skip
    _paint_band(arr, 1250, 1450, (255, 0, 40))  # u3: interior gutter in seams -> skip
    _paint_band(arr, 1450, 1650, (255, 0, 50))  # u4: has decided content child u5 + domain hit -> skip
    _paint_band(arr, 1650, 1850, (255, 0, 60))  # u6: suppressed domain hit -> skip
    _paint_band(arr, 1850, 2050, (255, 0, 70))  # u7: body proposed via near + domain hit -> Decision 3.6(a) skip
    _paint_band(arr, 2050, 2250, (255, 0, 80))  # u8: stored content beats rule
    # u9: hard-joined pixel break seam (top dark / bottom light, u["seams"] == []) -> interior_seams blocks Rule 1!
    _paint_band(arr, 2250, 2350, (15, 0, 90))
    _paint_band(arr, 2350, 2450, (245, 245, 245))
    path = tmp_path / "strip_r1.png"
    Image.fromarray(arr, "RGB").save(path)
    lp: canvas.CanvasPage = {"page": 0, "w": 1000, "h": 4200, "top": 0, "th": 4200, "path": str(path)}
    cv = canvas.Canvas(1000, 4200, (lp,), canvas.EndZones(0, 0, (0,), (0,)), None, "strip", 1.0)

    sig_near_ref = _sig(0x8888_9999_AAAA_BBBB)
    sig_u7 = _sig(_flip_bits(0x8888_9999_AAAA_BBBB, 7))  # Hamming 7 -> near proposal on body
    seam_gutter = {"row": 1350, "start": 1340, "end": 1360, "kinds": ("gutter",), "score": 0.0}
    units = [
        _unit(0, "block", (0, 200), _sig(0x1111_2222_3333_4444), zone="last"),
        _unit(1, "block", (200, 400), _sig(0x2222_3333_4444_5555), zone="last"),
        _unit(2, "block", (400, 1250), _sig(0x3333_4444_5555_6666), zone="last"),
        _unit(3, "block", (1250, 1450), _sig(0x4444_5555_6666_7777), zone="last", seams=[seam_gutter]),
        _unit(4, "block", (1450, 1650), _sig(0x5555_6666_7777_8888), zone="last"),
        _unit(5, "block", (1460, 1640), _sig(0x6666_7777_8888_9999), zone="last", parent=4),
        _unit(6, "block", (1650, 1850), _sig(0x7777_8888_9999_AAAA), zone="last"),
        _unit(7, "block", (1850, 2050), sig_u7, zone="body"),
        _unit(8, "block", (2050, 2250), _sig(0x9999_AAAA_BBBB_CCCC), zone="last"),
        _unit(9, "block", (2250, 2450), _sig(0xAAAA_BBBB_CCCC_DDDD), zone="last"),
    ]
    d_rows = [_drow(1, "s1", "content"), _drow(2, "s1", "content"), _drow(3, "s1", "junk")]
    k_rows = [
        (1, "signature", units[8]["signature"], None),
        (2, "signature", units[5]["signature"], None),
        (3, "signature", sig_near_ref, None),
    ]
    dec = decision_store.Decisions.of_index(decision_store.index_of(d_rows, k_rows), "s1")

    ocr_map = {
        (255, 0, 10): "visit discord.gg/abc123",
        (255, 0, 20): "scan the code",  # NO domain text: QR alone must trigger Rule 1
        (255, 0, 30): "visit discord.gg/abc123",
        (255, 0, 40): "visit discord.gg/abc123",
        (255, 0, 50): "visit discord.gg/abc123",  # has decided child u5 -> has_members must block Rule 1
        (255, 0, 60): "official release discord.gg/abc123",  # suppressed -> must block Rule 1
        (255, 0, 70): "visit discord.gg/abc123",  # body -> Decision 3.6(a) must block Rule 1
        (255, 0, 80): "visit discord.gg/abc123",
        (15, 0, 90): "visit discord.gg/abc123",  # hard-joined pixel break -> interior_seams must block Rule 1
    }

    def _ocr(im: Image.Image) -> str:
        return ocr_map.get(_tag_color(im), "")

    def _qr(rgb: np.ndarray) -> list[str]:
        return ["https://discord.gg/fromqr"] if tuple(int(v) for v in rgb[0, 0]) == (255, 0, 20) else []

    opts = propose.ProposeOptions(words=WORDS, domains=("discord.gg/abc123",), ocr_fn=_ocr, qr_fn=_qr)
    res = determine.run(cv, units, dec, opts)

    assert res.rule_judgements[0].rule == auto_rules.RULE_DOMAIN_JUNK, "text domain hit triggers Rule 1"
    assert res.rule_judgements[1].rule == auto_rules.RULE_DOMAIN_JUNK, "QR alone triggers Rule 1 (D35)"
    assert 0 not in res.remaining_proposals
    assert 1 not in res.remaining_proposals
    assert 2 not in res.rule_judgements, "height > 800 blocks Rule 1"
    assert 3 not in res.rule_judgements, "interior gutter seam blocks Rule 1"
    assert 4 not in res.rule_judgements, "has_members blocks Rule 1 even with decided child"
    assert 6 not in res.rule_judgements, "junk.suppress blocks Rule 1"
    assert 7 in res.remaining_proposals, "body unit must remain proposed"
    assert 7 not in res.rule_judgements, "body excluded (Decision 3.6(a))"
    assert res.judgements[8].nature == "content", "stored content beats Rule 1"
    assert 9 not in res.rule_judgements, "on-demand pixel break seam blocks Rule 1"
    assert res.repeating.credit_start == 0, "credit_start refreshes after Rule 1 adds junk at row 0"


@budget(load="fs")
def test_rule1_strip_margined_leaf_and_multi_block_leaf(tmp_path):
    arr = np.full((1800, 1000, 3), 255, dtype=np.uint8)
    _paint_band(arr, 20, 180, (10, 200, 30))  # sole margined block inside leaf 0
    _paint_band(arr, 600, 1200, (10, 200, 40))  # multi-block leaf 2
    _paint_band(arr, 1320, 1480, (10, 200, 50))  # sole margined block 6 with stored content decision
    path = tmp_path / "margined_leaf.png"
    Image.fromarray(arr, "RGB").save(path)
    lp: canvas.CanvasPage = {"page": 0, "w": 1000, "h": 1800, "top": 0, "th": 1800, "path": str(path)}
    cv = canvas.Canvas(1000, 1800, (lp,), canvas.EndZones(0, 0, (0,), (0,)), None, "strip", 1.0)

    units = [
        _unit(0, "leaf", (0, 200), _sig(0x1212_3434_5656_7878), zone="last", page=0, members=[1]),
        _unit(1, "block", (20, 180), _sig(0x2323_4545_6767_8989), zone="last", page=0, parent=0),
        _unit(2, "leaf", (600, 1200), _sig(0x3434_5656_7878_9A9A), zone="last", page=0, members=[3, 4]),
        _unit(3, "block", (620, 900), _sig(0x4545_6767_8989_ABAB), zone="last", page=0, parent=2),
        _unit(4, "block", (900, 1180), _sig(0x5656_7878_9A9A_BCBC), zone="last", page=0, parent=2),
        _unit(5, "leaf", (1300, 1500), _sig(0x6767_8989_ABAB_CDCD), zone="last", page=0, members=[6]),
        _unit(6, "block", (1320, 1480), _sig(0x7878_9A9A_BCBC_DEDE), zone="last", page=0, parent=5),
    ]
    dec = decision_store.Decisions.of_index(
        decision_store.index_of(
            [_drow(1, "s1", "content"), _drow(2, "s1", "content"), _drow(3, "s1", "content")],
            [
                (1, "signature", units[3]["signature"], None),
                (2, "signature", units[4]["signature"], None),
                (3, "signature", units[6]["signature"], None),
            ],
        ),
        "s1",
    )

    def _ocr(im: Image.Image) -> str:
        c = _tag_color(im)
        if c in ((10, 200, 30), (10, 200, 40)):
            return "discord.gg/abc123"
        # Leaf 5's own white margin image carries domain text while sole block 6 is stored content -> MUST NOT fire!
        if c == (255, 255, 255) and im.height == 200 and float((np.asarray(im)[..., 2] == 50).mean()) > 0.1:
            return "discord.gg/abc123"
        return ""

    opts = propose.ProposeOptions(words=WORDS, domains=("discord.gg/abc123",), ocr_fn=_ocr)
    res = determine.run(cv, units, dec, opts)
    assert res.rule_judgements[0].rule == auto_rules.RULE_DOMAIN_JUNK, "margined strip leaf judged via sole block"
    assert res.judgements[1].nature == "junk"
    assert res.judgements[1].from_parent == 0
    assert 2 not in res.rule_judgements, "multi-block leaf is never decided by Rule 1"
    assert 5 not in res.rule_judgements, "margined leaf over stored content sole block must NOT be ruled junk"
    assert res.judgements[6].nature == "content"


@budget(load="fs")
def test_rule1_pages_page_end_and_rule2_guards(tmp_path):
    arr = np.full((1800, 1200, 3), 255, dtype=np.uint8)
    _paint_band(arr, 0, 200, (240, 240, 10))  # u0: strong kw + plain -> Rule 2
    _paint_band(arr, 200, 400, (240, 240, 20))  # u1: weak+paired only -> skip
    _paint_band(arr, 400, 600, (240, 240, 30))  # u3: body page_end with domain hit -> Decision 3.6(a) skip
    _paint_band(arr, 600, 800, (240, 240, 40))  # u4: non-page_end on pages with domain hit -> skip
    _paint_band(arr, 800, 1000, (240, 240, 50))  # u5: end-zone page_end with domain hit -> Rule 1!
    rng = np.random.default_rng(7)
    arr[1600:1800, :] = rng.integers(0, 256, size=(200, 1200, 3), dtype=np.uint8)  # u2: plain_frac < 0.75
    path = tmp_path / "pages_r2.png"
    Image.fromarray(arr, "RGB").save(path)
    lp: canvas.CanvasPage = {"page": 0, "w": 1200, "h": 1800, "top": 0, "th": 1800, "path": str(path)}
    cv = canvas.Canvas(1200, 1800, (lp,), canvas.EndZones(0, 0, (0,), (0,)), None, "pages", 1.5)

    units = [
        _unit(0, "block", (0, 200), _sig(0x1111_AAAA_2222_BBBB), zone="last", page_end="top"),
        _unit(1, "block", (200, 400), _sig(0x2222_BBBB_3333_CCCC), zone="last", page_end="top"),
        _unit(2, "block", (1600, 1800), _sig(0x3333_CCCC_4444_DDDD), zone="last", page_end="bottom", y0=1600, y1=1800),
        _unit(3, "block", (400, 600), _sig(0x4444_DDDD_5555_EEEE), zone="body", page_end="top"),
        _unit(4, "block", (600, 800), _sig(0x5555_EEEE_6666_FFFF), zone="last"),
        _unit(5, "block", (800, 1000), _sig(0x6666_FFFF_7777_0001), zone="last", page_end="top"),
    ]
    ocr_map = {
        (240, 240, 10): "join our group",
        (240, 240, 20): "credit server",
        (240, 240, 30): "discord.gg/abc123",
        (240, 240, 40): "discord.gg/abc123",
        (240, 240, 50): "discord.gg/abc123",
    }

    def _ocr(im: Image.Image) -> str:
        c = _tag_color(im)
        return ocr_map.get(c, "join our group")

    dec = decision_store.Decisions.of_index(decision_store.index_of([], []), "s1")
    opts = propose.ProposeOptions(words=WORDS, domains=("discord.gg/abc123",), ocr_fn=_ocr)
    res = determine.run(cv, units, dec, opts)

    assert res.rule_judgements[0].rule == determine.RULE_BAND_OCR_JUNK
    assert res.rule_judgements[0].determiner == "rule"
    assert 1 not in res.rule_judgements, "weak + paired only excluded from Rule 2"
    assert 2 not in res.rule_judgements, "plain_frac < 0.75 excluded from Rule 2"
    assert 3 in res.remaining_proposals, "body page_end must remain proposed"
    assert 3 not in res.rule_judgements, "body page_end excluded (Decision 3.6(a))"
    assert 4 not in res.rule_judgements, "non-page_end block on pages excluded from Rule 1"
    assert res.rule_judgements[5].rule == auto_rules.RULE_DOMAIN_JUNK, "pages end-zone page_end gets Rule 1"
    assert res.repeating.credit_start is None, "page_end=='top' never anchors credit_start"


@budget(load="fs")
def test_newly_unsuppressed_parents_after_rule2_decides_child(tmp_path):
    arr = np.full((1800, 1200, 3), 255, dtype=np.uint8)
    _paint_band(arr, 0, 200, (10, 20, 240))  # page_end child decided by Rule 2
    _paint_band(arr, 200, 1800, (240, 240, 240))  # sibling block already decided content
    path = tmp_path / "unsup.png"
    Image.fromarray(arr, "RGB").save(path)
    lp: canvas.CanvasPage = {"page": 0, "w": 1200, "h": 1800, "top": 0, "th": 1800, "path": str(path)}
    cv = canvas.Canvas(1200, 1800, (lp,), canvas.EndZones(0, 0, (0,), (0,)), None, "pages", 1.5)

    units = [
        _unit(10, "leaf", (0, 1800), _sig(0x1111_2222_3333_9999), zone="last", page=0, members=[11, 12]),
        _unit(11, "block", (0, 200), _sig(0x2222_3333_4444_8888), zone="last", page=0, parent=10, page_end="top"),
        _unit(12, "block", (200, 1800), _sig(0x3333_4444_5555_7777), zone="last", page=0, parent=10, y0=200, y1=1800),
    ]
    dec = decision_store.Decisions.of_index(
        decision_store.index_of([_drow(1, "s1", "content")], [(1, "signature", units[2]["signature"], None)]), "s1"
    )
    opts = propose.ProposeOptions(
        words=WORDS,
        ocr_fn=lambda _im: "join our group",
    )
    res = determine.run(cv, units, dec, opts)
    assert res.rule_judgements[11].rule == determine.RULE_BAND_OCR_JUNK
    assert 10 in res.proposal_result.suppressed_parents
    assert 10 in res.newly_unsuppressed_parents, "leaf 10 unsuppressed once Rule 2 decides its only open child 11"
