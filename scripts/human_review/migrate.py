"""One-off: the old review tool's marks, translations and recovered images into paths.review (plan human-review, 1a).

    python -m scripts.human_review.migrate OLD_DIR [--config PATH]

OLD_DIR is the old tool's folder (agent-workspace/prolific-review): review_state.json (marks by decision id),
korean_translations.json (by decision id) and recovered/<decision id>/. Each id maps to its unit through its
junk_decision row, history rows included, read in 1 snapshot. A mark records the verdict and decider of the row it was
made on (a unit whose live decision has another verdict then shows "changed since"); an old `flip` or `retire` mark,
a queued command the old tool never ran, becomes a Later mark with its note. When 2 ids map to 1 unit the newest id's
entry is kept and each such pair printed. Copies: the old folder is left as it is.

Run it before the server's first start: the server would write its own marks.json over this one. The recovered folders
are copied first and marks.json is written last, so a failed copy leaves no marks.json and a rerun after removing
the partial targets starts clean.

Exit 2, nothing written: an id with no junk_decision row, an unknown mark, or a target file or folder that exists.
"""

import argparse
import json
import shutil
import sys
import time
from collections.abc import Iterable
from contextlib import closing
from pathlib import Path
from typing import TypeIs

from manga_pipeline import config, db
from scripts.human_review import marks, refresh, server

TRANSLATIONS = "translations.json"
RECOVERED = "recovered"
OLD_MARKS = "review_state.json"
OLD_TRANSLATIONS = "korean_translations.json"
LATER = ("flag", "flip", "retire")  # old actions kept as Later: flag was the old "later"; flip and retire never ran
ROWS = "SELECT id, series_key, kind, md5(key) AS digest, verdict, decider FROM junk_decision WHERE id = ANY(%s)"


class RefusedError(Exception):
    """The migration cannot run (exit 2): nothing is written."""


def _is_obj_dict(value: object) -> TypeIs[dict[object, object]]:
    return isinstance(value, dict)


def _read(path: Path) -> dict[int, object]:
    """Return a JSON object keyed by decision id ({} when the file does not exist); RefusedError for another shape."""
    if not path.exists():
        return {}
    raw: object = json.loads(path.read_bytes())
    if not _is_obj_dict(raw) or not all(isinstance(k, str) and k.isdecimal() for k in raw):
        msg = f"{path}: not an object keyed by decision id"
        raise RefusedError(msg)
    return {int(str(k)): v for k, v in raw.items()}


def _by_unit[T](entries: dict[int, T], units: dict[int, refresh.Unit], what: str) -> dict[str, tuple[int, T]]:
    """Return entries by unit id, the newest decision id's kept where 2 ids map to 1 unit (each such pair printed)."""
    out: dict[str, tuple[int, T]] = {}
    for did in sorted(entries):
        uid = refresh.unit_id(units[did])
        if uid in out:
            sys.stdout.write(f"{what}: decisions {out[uid][0]} and {did} are 1 unit {uid}: {did}'s kept\n")
        out[uid] = (did, entries[did])
    return out


def _mark(did: int, raw: object, row: db.Row, at: str) -> marks.Mark:
    """Return 1 old mark as a unit's mark, on the verdict and decider of the row it was made on."""
    action = raw.get("action") if _is_obj_dict(raw) else None
    note = raw.get("note", "") if _is_obj_dict(raw) else None
    if action not in ("ok", *LATER) or not isinstance(note, str):
        msg = f"decision {did}: not an old mark: {raw}"
        raise RefusedError(msg)
    if action in ("flip", "retire"):
        note = f"old tool: {action} queued, never run. {note}".strip()
    return marks.Mark(
        mark="ok" if action == "ok" else "later",
        verdict=row["verdict"],
        decider=row["decider"],
        at=at,
        note=note,
        decision=did,
    )


def _rows(cfg: config.Config, ids: Iterable[int]) -> dict[int, db.Row]:
    wanted = sorted(set(ids))
    with closing(db.open_connection(cfg)) as conn, db.snapshot(conn):
        rows = {r["id"]: r for r in conn.execute(ROWS, (wanted,))}
    missing = [i for i in wanted if i not in rows]
    if missing:
        msg = f"{len(missing)} decision id(s) have no junk_decision row: {missing[:20]}"
        raise RefusedError(msg)
    return rows


def migrate(cfg: config.Config, old: Path) -> dict[str, int]:
    """Copy old's marks, translations and recovered folders into paths.review by unit; return how many of each."""
    review = server.check_folder(cfg)
    old_marks = _read(old / OLD_MARKS)
    old_translations = _read(old / OLD_TRANSLATIONS)
    old_recovered = (
        {int(p.name): p for p in (old / RECOVERED).iterdir() if p.is_dir() and p.name.isdecimal()}
        if (old / RECOVERED).is_dir()
        else {}
    )
    targets = [review / marks.FILE, review / TRANSLATIONS, review / RECOVERED]
    present = [str(p) for p in targets if p.exists()]
    if present:
        msg = f"already there, not overwritten: {', '.join(present)}"
        raise RefusedError(msg)
    rows = _rows(cfg, [*old_marks, *old_translations, *old_recovered])
    units = {did: (r["series_key"], r["kind"], r["digest"]) for did, r in rows.items()}
    at = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime((old / OLD_MARKS).stat().st_mtime)) if old_marks else ""
    new_marks = {u: _mark(did, raw, rows[did], at) for u, (did, raw) in _by_unit(old_marks, units, "mark").items()}
    new_translations = {u: raw for u, (_, raw) in _by_unit(old_translations, units, "translation").items()}
    new_recovered = {u: path for u, (_, path) in _by_unit(old_recovered, units, "recovered").items()}
    review.mkdir(parents=True, exist_ok=True)
    staging = review / f"{RECOVERED}.part"
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir()
    for uid, path in new_recovered.items():
        shutil.copytree(path, staging / uid)
    staging.replace(review / RECOVERED)
    part = review / f"{TRANSLATIONS}.part"
    part.write_text(json.dumps(new_translations, ensure_ascii=False, indent=1), encoding="utf-8")
    part.replace(review / TRANSLATIONS)
    marks.write(review / marks.FILE, new_marks)
    return {"marks": len(new_marks), "translations": len(new_translations), "recovered": len(new_recovered)}


def main(argv: list[str] | None = None) -> int:
    """Run the migration; exit 2 when refused."""
    parser = argparse.ArgumentParser(description="The old review tool's files into paths.review, by unit.")
    parser.add_argument("old", type=Path, help="the old tool's folder")
    parser.add_argument("--config", help="config file (default: config.yaml)")
    args = parser.parse_args(argv)
    cfg = config.load(args.config)
    try:
        counts = migrate(cfg, args.old)
    except (RefusedError, server.RefusedError) as e:
        sys.stderr.write(f"refused, nothing written: {e}\n")
        return 2
    sys.stdout.write(" ".join(f"{k} {v}" for k, v in counts.items()) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
