"""Groups of near-identical questions in a review's listing, and their sheets (SPEC "Junk decisions", review).

Within 1 series and 1 `unit_kind`, signature questions whose keys are near (`images.matches` at `GROUP_DISTANCE` and
`GROUP_ASPECT`) are linked, and the chains form groups (single link). A group of 2 or more is shown on sheets: grids
of its members' unit images, each labelled with its question id, every sheet within the model's image bounds
(`SHEET_LONG_EDGE`, `SHEET_PIXELS`) so it is read without being scaled down. Template/spot and wording questions are
never grouped.
Also the junk commands' scratch folders (`scratch_folder`): 1 per process, swept once `SCRATCH_AGE` old.
"""

import os
import shutil
import time
from collections.abc import Sequence
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from manga_pipeline import config, images
from manga_pipeline.junk import question_store

GROUP_DISTANCE = 10  # keys are near when every tile's pHash is within this many bits ...
GROUP_ASPECT = 0.10  # ... and their aspects within this fraction
SHEET_LONG_EDGE = 1568  # px: the model reads an image this long on its long edge without scaling it down
SHEET_PIXELS = 1_150_000  # nor one of more pixels than this
PER_ROW = 4  # members side by side on a sheet
LABEL_PX = 28  # px of the label row under each member
SCRATCH_AGE = 86400  # s: an earlier call's scratch folder older than this is removed at the next call
FOLDER_PREFIX = "review-"  # a review's sheets folder: <paths.candidates>/review-<review id>


def _parse_sig(r: question_store.QuestionRow) -> images.Signature | None:
    if r.key_kind != "signature":
        return None
    try:
        sig = images.sig_from_str(r.key_value)
    except ValueError:
        return None
    return None if images.unsignable(sig) else sig


def near_groups(rows: Sequence[question_store.QuestionRow]) -> list[list[question_store.QuestionRow]]:
    """Return groups of 2+ near signature questions among `rows`, grouped by `(series_key, meta.unit_kind)`."""
    parent = list(range(len(rows)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    sigs = [_parse_sig(r) for r in rows]
    for i, (a, sa) in enumerate(zip(rows, sigs, strict=True)):
        if sa is None:
            continue
        for j in range(i + 1, len(rows)):
            b, sb = rows[j], sigs[j]
            if sb is None or (a.series_key, a.meta.unit_kind) != (b.series_key, b.meta.unit_kind):
                continue
            if images.matches(sa, sb, GROUP_DISTANCE, GROUP_ASPECT):
                parent[root(j)] = root(i)
    members: dict[int, list[question_store.QuestionRow]] = {}
    for i, r in enumerate(rows):
        members.setdefault(root(i), []).append(r)
    return [g for g in members.values() if len(g) > 1]


def folder(cfg: config.Config, review_id: str) -> Path:
    """Return the folder of a review's sheets, in the candidates folder (Claude may read only there)."""
    return config.abs_path(cfg["paths"]["candidates"]) / f"{FOLDER_PREFIX}{review_id}"


def _cell(cfg: config.Config, row: question_store.QuestionRow, image: str = "unit.png") -> Image.Image:
    """Return a member's image (`unit.png` or `context.png`) in RGB."""
    with Image.open(question_store.folder(cfg, row.folder) / image) as im:
        return im.convert("RGB")


def tile_sheets(items: Sequence[tuple[Image.Image, str]], dest: Path, prefix: str) -> list[Path]:
    """Tile `(image, label)` pairs into contact sheet PNGs (`<prefix>-<m>.png`) within SHEET_LONG_EDGE/SHEET_PIXELS."""
    cols = min(PER_ROW, len(items))
    cell_w = SHEET_LONG_EDGE // PER_ROW
    sheet_w = cols * cell_w
    max_h = min(SHEET_LONG_EDGE, SHEET_PIXELS // sheet_w)
    cell_h = max_h - LABEL_PX
    cells: list[Image.Image] = []
    for im, _ in items:
        scale = min(cell_w / im.width, cell_h / im.height, 1.0)
        cells.append(im.resize((max(1, round(im.width * scale)), max(1, round(im.height * scale)))))
    rows = [list(range(i, min(i + cols, len(items)))) for i in range(0, len(items), cols)]
    pages: list[list[list[int]]] = [[]]
    used = 0
    for row in rows:
        h = max(cells[i].height for i in row) + LABEL_PX
        if pages[-1] and used + h > max_h:
            pages.append([])
            used = 0
        pages[-1].append(row)
        used += h
    font = ImageFont.load_default(size=LABEL_PX - 8)
    dest.mkdir(parents=True, exist_ok=True)
    out: list[Path] = []
    for m, page in enumerate(pages, 1):
        heights = [max(cells[i].height for i in row) + LABEL_PX for row in page]
        sheet = Image.new("RGB", (sheet_w, sum(heights)), "white")
        draw = ImageDraw.Draw(sheet)
        top = 0
        for row, h in zip(page, heights, strict=True):
            for col, i in enumerate(row):
                sheet.paste(cells[i], (col * cell_w, top))
                draw.text((col * cell_w + 4, top + h - LABEL_PX + 4), items[i][1], fill="red", font=font)
            top += h
        path = dest / f"{prefix}-{m}.png"
        images.save_png(sheet, path)
        out.append(path)
    return out


def sheets(
    cfg: config.Config,
    review_id: str,
    name: str,
    members: Sequence[question_store.QuestionRow],
    image: str = "unit.png",
) -> list[Path]:
    """Write the sheets of `members` named `name` (`group-<n>`), `<name>-<m>.png`; return their paths in order."""
    items = [(_cell(cfg, r, image), f"id {r.id}") for r in members]
    return tile_sheets(items, folder(cfg, review_id), name)


def write_sheets(
    cfg: config.Config,
    review_id: str,
    named: Sequence[tuple[str, Sequence[question_store.QuestionRow], str]],
) -> list[tuple[Sequence[question_store.QuestionRow], list[Path]]]:
    """Write sheets for every `(name, members, image)` set of a review, its folder emptied first."""
    shutil.rmtree(folder(cfg, review_id), ignore_errors=True)
    return [(members, sheets(cfg, review_id, name, members, image)) for name, members, image in named]


def remove_all(cfg: config.Config) -> None:
    """Remove every review's sheets: `junk review` runs it at its start and end (1 review in the fleet at a time)."""
    for sheets_folder in config.abs_path(cfg["paths"]["candidates"]).glob(f"{FOLDER_PREFIX}*"):
        shutil.rmtree(sheets_folder, ignore_errors=True)


def scratch_folder(cfg: config.Config, name: str) -> Path:
    """Return this process's scratch folder `<paths.scratch>/<name>/<pid>`, created; sweep folders > `SCRATCH_AGE`."""
    root = config.abs_path(cfg["paths"]["scratch"]) / name
    own = root / str(os.getpid())
    if root.exists():
        for old in root.iterdir():
            try:
                aged = old != own and old.is_dir() and time.time() - old.stat().st_mtime > SCRATCH_AGE
            except OSError:
                continue
            if aged:
                shutil.rmtree(old, ignore_errors=True)
    own.mkdir(parents=True, exist_ok=True)
    return own
