"""An infill's audit pictures (SPEC "Conversion", Blanks).

Each unanswered `infill_audit` row of a chapter's newest dossier names a folder below `<paths.candidates>`. `convert`
and `rework` fill it with `before.png` (the source page) and `after.png` (the painted page) from the painting they do.
This module crops the 2 pictures, finds each infill's folder and writes them.
"""

from collections.abc import Mapping, Sequence
from typing import NamedTuple

from PIL import Image

from manga_pipeline import config, db, edit, images
from manga_pipeline.junk import dossier_store

INFILL_AUDIT_PAD = 160  # px of page around the infill's box (matches images.INPAINT_PATCH_PAD)


class Pair(NamedTuple):
    """1 infill's audit pictures: its page before and after painting, RGB crops."""

    before: Image.Image
    after: Image.Image


def crop(ops: Sequence[edit.InfillOp], before: Image.Image, after: Image.Image) -> dict[int, Pair]:
    """Return {`cause.unit`: crops} of 1 page's infill ops, from that page before and after painting, in any mode.

    Each crop is the op's box plus `INFILL_AUDIT_PAD` px, clamped to the page, on white where the page is transparent.
    """
    out: dict[int, Pair] = {}
    for op in ops:
        x0, y0, x1, y1 = op["box"]
        box = (
            max(0, x0 - INFILL_AUDIT_PAD),
            max(0, y0 - INFILL_AUDIT_PAD),
            min(before.width, x1 + INFILL_AUDIT_PAD),
            min(before.height, y1 + INFILL_AUDIT_PAD),
        )
        out[_cause(op)["unit"]] = Pair(_rgb(before.crop(box)), _rgb(after.crop(box)))
    return out


def _cause(op: edit.InfillOp) -> edit.UnitCause:
    cause = op["cause"]
    if cause["kind"] != "unit":
        msg = f"infill on page {op['page']} names no unit: its cause is {cause['reason']}"
        raise ValueError(msg)
    return cause


def _rgb(cut: Image.Image) -> Image.Image:
    flat, _ = images.flatten(cut, alpha="A" in cut.getbands())
    return flat.convert("RGB")


def targets(conn: db.Connection, chapter_id: int) -> dict[int, str]:
    """Return {`cause.unit`: folder below `<paths.candidates>`} of the newest dossier's unanswered `infill_audit` rows.

    The k-th infill op by unit is the k-th row by `unit_no`: both follow the order of the dossier's units. ValueError
    when the ops and the rows do not pair, by count or by decision.
    """
    dossier = dossier_store.latest_for_chapter(conn, chapter_id)
    if dossier is None:
        msg = f"chapter {chapter_id} has no dossier"
        raise ValueError(msg)
    ops = edit.validate_edit(dossier.document["edit"])["ops"]
    causes = sorted((_cause(op) for op in ops if op["op"] == "infill"), key=lambda cause: cause["unit"])
    rows = dossier_store.load_infill_audits(conn, dossier.id)
    if [cause["decision"] for cause in causes] != [row.decision_id for row in rows]:
        msg = f"dossier {dossier.id}: its {len(causes)} infill ops do not pair with its {len(rows)} infill_audit rows"
        raise ValueError(msg)
    return {cause["unit"]: row.images for cause, row in zip(causes, rows, strict=True) if row.answer is None}


def save(cfg: config.Config, pairs: Mapping[int, Pair], folders: Mapping[int, str]) -> None:
    """Write each folder's `before.png` and `after.png` (folders: `targets`' answer), unless it already holds both.

    A folder belongs to 1 unit of 1 dossier; the pictures an earlier attempt at the chapter saved are kept.

    ValueError, with nothing written, for a folder outside `<paths.candidates>` or one whose unit has no crop.
    """
    root = config.abs_path(cfg["paths"]["candidates"]).resolve()
    for unit, rel in folders.items():
        folder = (root / rel).resolve()
        if folder == root or not folder.is_relative_to(root):
            msg = f"infill audit folder {rel!r} is not below {root}"
            raise ValueError(msg)
        if unit not in pairs:
            msg = f"infill audit folder {rel!r}: unit {unit} was not painted"
            raise ValueError(msg)
    for unit, rel in folders.items():
        folder = root / rel
        after = folder / "after.png"
        if after.is_file():  # written last and whole; on the share a machine cannot change another machine's folder
            continue
        folder.mkdir(parents=True, exist_ok=True)
        pairs[unit].before.save(folder / "before.png", "PNG")
        part = folder / "after.png.part"
        pairs[unit].after.save(part, "PNG")
        part.replace(after)
