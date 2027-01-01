"""Dossiers with infills and their audit rows, for the tests of the audit pictures (SPEC "Conversion", Blanks)."""

import json
from pathlib import Path

import numpy as np
from PIL import Image

from manga_pipeline import config, db, edit, images, inpaint
from manga_pipeline.junk import dossier_store

FIRST_UNIT_NO = 10  # an audit row's unit_no is never its op's cause.unit
RULE = "ocr_stamp:asura"


def infill(unit, page, box, decision=None) -> edit.InfillOp:
    """Return an infill op of the whole box, caused by `unit`."""
    x0, y0, x1, y1 = box
    return {
        "op": "infill",
        "page": page,
        "box": list(box),
        "mask": images.mask_text(np.ones((y1 - y0, x1 - x0), dtype=np.bool_)),
        "cause": {"kind": "unit", "unit": unit, "decision": decision, "rule": None if decision else RULE},
    }


def rel(chapter_id, k):
    """Return the folder of the chapter's k-th audit row, as the row names it."""
    return f"infill-audit/ch-{chapter_id}-{FIRST_UNIT_NO + k}"


def save_dossier(conn, chapter_id, ops, rows=None, digest="d"):
    """Store a dossier of the ops with `rows` audit rows (default: 1 per infill op); return its id."""
    n = sum(op["op"] == "infill" for op in ops) if rows is None else rows
    numbers = range(FIRST_UNIT_NO, FIRST_UNIT_NO + n)
    draft = dossier_store.DossierDraft(
        series_key="s",
        chapter_id=chapter_id,
        content_digest=digest,
        decided_at="2026-01-01T00:00:00Z",
        rounds=1,
        units=n,
        proposals=0,
        natures={},
        resolutions={},
        segment_version=1,
        ocr_version="v",
        document=json.loads(json.dumps({"edit": {"version": 1, "ops": ops}})),
        judged_units=tuple(
            dossier_store.JudgedUnitDraft(no, "wording", f"w{no}", "junk", "rule", rule=RULE, resolution="infilled")
            for no in numbers
        ),
        infill_audits=tuple(
            dossier_store.InfillAuditDraft(no, None, rel(chapter_id, k)) for k, no in enumerate(numbers)
        ),
    )
    with db.transaction(conn):
        return dossier_store.save_dossier(conn, draft)


def answer(conn, dossier_id, k):
    """Answer the dossier's k-th audit row 'ok'."""
    with db.transaction(conn):
        dossier_store.answer_infill_audit(conn, dossier_id, FIRST_UNIT_NO + k, "ok", "2026-01-02T00:00:00Z")


def folder(cfg, chapter_id, k=0) -> Path:
    """Return the k-th audit row's folder on the share."""
    return config.abs_path(cfg["paths"]["candidates"]) / rel(chapter_id, k)


def written(cfg):
    """Return every file below the share's infill-audit folder."""
    root = config.abs_path(cfg["paths"]["candidates"]) / "infill-audit"
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())


def picture(path):
    """Return a picture's (mode, pixels as an RGB array)."""
    with Image.open(path) as im:
        return im.mode, np.asarray(im.convert("RGB"))


def paint_with(monkeypatch, *fills, during=None):
    """Make each inpainting fill its whole patch with the next of the gray values `fills`, the last one repeated.

    during() runs at every inpainting. Returns the list the fills used are appended to. Several fills need 1 infilled
    page: infills of different pages run at once, in no fixed order.
    """
    used = []

    def fake(patch, _mask):
        fill = fills[min(len(used), len(fills) - 1)]
        used.append(fill)
        if during is not None:
            during()
        return np.full_like(patch, fill)

    monkeypatch.setattr(inpaint, "for_config", lambda _cfg: fake)
    return used
