"""Tests for `manga_pipeline.junk.determine` (Phase 3.5)."""

import numpy as np
from PIL import Image

from manga_pipeline import images
from manga_pipeline.junk import canvas, decision_store, determine, ocr, propose, segment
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
    y0 = raw_y0 if isinstance(raw_y0, int) else 0
    raw_y1 = extra.get("y1")
    y1 = raw_y1 if isinstance(raw_y1, int) else rows[1] - rows[0]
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


def _canvas_file(tmp_path, name: str, w: int, h: int, *, layout: canvas.Layout = "strip") -> canvas.Canvas:
    arr = np.full((h, w, 3), 255, dtype=np.uint8)
    path = tmp_path / name
    Image.fromarray(arr, "RGB").save(path)
    lp: canvas.CanvasPage = {"page": 0, "w": w, "h": h, "top": 0, "th": h, "path": str(path)}
    return canvas.Canvas(w, h, (lp,), canvas.EndZones(0, 0, (0,), (0,)), None, layout, 1.0)


@budget(load="fs")
def test_rule1_domain_and_qr_guards_and_credit_start_refresh(tmp_path):
    cv = _canvas_file(tmp_path, "strip.png", 1000, 4000, layout="strip")
    seam_gutter = {"row": 150, "start": 140, "end": 160, "kinds": ("gutter",), "score": 0.0}
    units = [
        _unit(0, "block", (0, 200), _sig(0x1111_2222_3333_4444), zone="last"),  # text domain -> rule:domain-junk
        _unit(1, "block", (200, 400), _sig(0x2222_3333_4444_5555), zone="last"),  # QR junk -> rule:domain-junk (D35)
        _unit(2, "block", (400, 1250), _sig(0x3333_4444_5555_6666), zone="last"),  # height 850 > 800 -> skipped
        _unit(
            3, "block", (1250, 1450), _sig(0x4444_5555_6666_7777), zone="last", seams=[seam_gutter]
        ),  # gutter -> skip
        _unit(4, "block", (1450, 1650), _sig(0x5555_6666_7777_8888), zone="last"),  # has member 5 -> skip
        _unit(5, "block", (1460, 1640), _sig(0x6666_7777_8888_9999), zone="last", parent=4),  # clean child
        _unit(6, "block", (1650, 1850), _sig(0x7777_8888_9999_AAAA), zone="last"),  # suppressed -> skip
        _unit(7, "block", (1850, 2050), _sig(0x8888_9999_AAAA_BBBB), zone="body"),  # body -> Decision 3.6(a) skip
        _unit(8, "block", (2050, 2250), _sig(0x9999_AAAA_BBBB_CCCC), zone="last"),  # stored content beats rule
    ]
    dec = decision_store.Decisions.of_index(
        decision_store.index_of([_drow(1, "s1", "content")], [(1, "signature", units[8]["signature"], None)]), "s1"
    )
    texts = {
        200: "join discord.gg/abc123",
        850: "join discord.gg/abc123",
    }

    def _ocr(im: Image.Image) -> str:
        return texts.get(im.height, "")

    qr_calls = 0

    def _qr(_arr: np.ndarray) -> list[str]:
        nonlocal qr_calls
        qr_calls += 1
        return ["https://discord.gg/fromqr"] if qr_calls == 2 else []

    opts = propose.ProposeOptions(
        words=WORDS,
        domains=("discord.gg/abc123",),
        ocr_fn=_ocr,
        qr_fn=_qr,
    )
    res = determine.run(cv, units, dec, opts)
    assert res.rule_judgements[0].rule == determine.RULE_DOMAIN_JUNK
    assert res.rule_judgements[1].rule == determine.RULE_DOMAIN_JUNK
    assert 0 not in res.remaining_proposals
    assert 1 not in res.remaining_proposals
    assert 2 not in res.rule_judgements  # height > 800
    assert 3 not in res.rule_judgements  # interior gutter
    assert 4 not in res.rule_judgements  # has member
    assert 7 not in res.rule_judgements  # body excluded (Decision 3.6(a))
    assert res.judgements[8].nature == "content"
    assert res.repeating.credit_start == 0  # refreshed after Rule 1 added junk at row 0


@budget(load="fs")
def test_rule2_band_ocr_junk_and_pages_guards(tmp_path):
    # Plain white page -> plain_frac == 1.0 >= 0.75.
    arr = np.full((1800, 1200, 3), 255, dtype=np.uint8)
    # Noisy art band at bottom -> plain_frac < 0.75.
    rng = np.random.default_rng(7)
    arr[1600:1800, :] = rng.integers(0, 256, size=(200, 1200, 3), dtype=np.uint8)
    path = tmp_path / "pages.png"
    Image.fromarray(arr, "RGB").save(path)
    lp: canvas.CanvasPage = {"page": 0, "w": 1200, "h": 1800, "top": 0, "th": 1800, "path": str(path)}
    cv = canvas.Canvas(1200, 1800, (lp,), canvas.EndZones(0, 0, (0,), (0,)), None, "pages", 1.5)

    units = [
        _unit(0, "block", (0, 200), _sig(0x1111_AAAA_2222_BBBB), zone="last", page_end="top"),  # strong kw + plain
        _unit(1, "block", (200, 400), _sig(0x2222_BBBB_3333_CCCC), zone="last", page_end="top"),  # weak/paired only
        _unit(
            2,
            "block",
            (1600, 1800),
            _sig(0x3333_CCCC_4444_DDDD),
            zone="last",
            page_end="bottom",
            y0=1600,
            y1=1800,
        ),  # plain < 0.75
        _unit(3, "block", (400, 600), _sig(0x4444_DDDD_5555_EEEE), zone="body", page_end="top"),  # body -> 3.6(a) skip
        _unit(4, "block", (600, 800), _sig(0x5555_EEEE_6666_FFFF), zone="last"),  # non-page_end on pages -> skip
    ]
    # Make units 1 & 2 return strong/weak text via OCR by using a call counter matching unit order.
    responses = {
        0: "join our group",
        1: "credit server",  # weak + paired only -> Rule 2 must skip
        2: "join our group",
        3: "join our group",
        4: "join discord.gg/abc123",
    }
    idx = 0

    def _ocr(_im: Image.Image) -> str:
        nonlocal idx
        text = responses[idx]
        idx += 1
        return text

    dec = decision_store.Decisions.of_index(decision_store.index_of([], []), "s1")
    opts = propose.ProposeOptions(words=WORDS, domains=("discord.gg/abc123",), ocr_fn=_ocr)
    res = determine.run(cv, units, dec, opts)
    assert res.rule_judgements[0].rule == determine.RULE_BAND_OCR_JUNK
    assert res.rule_judgements[0].determiner == "rule"
    assert 1 not in res.rule_judgements
    assert 2 not in res.rule_judgements
    assert 3 not in res.rule_judgements
    assert 4 not in res.rule_judgements
    assert res.repeating.credit_start is None  # page_end=='top' never anchors credit_start
