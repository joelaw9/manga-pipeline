"""One-off: migrate.py's OK marks into the reviewed tag (plan junk-tags, step 2).

    python -m scripts.human_review.backfill_reviewed [--dry-run] [--config PATH]

Run once on the LXC after migrate.py and the deploy of schema step 0108, with the review tool's server stopped (it
refuses to start while marks.json holds an ok mark). Each `ok` mark in <paths.review>/marks.json whose unit's active
decision holds the verdict the mark was made on gets the reviewed tag on that decision (reviewed.set_reviewed, in place,
no act); the rest are listed and kept as Later, noted "was OK at verdict V". Every ok entry then leaves marks.json: a
tagged one keeps its note alone, if it had one. Other marks are left as they are.

The tags are written in 1 write transaction, which then recounts in its own snapshot, apart from the sort: the ok
marks in marks.json's text must be exactly those tagged and listed, and each tagged decision active with the tag, of
its unit and of the verdict its mark was made on; otherwise it is rolled back and nothing is written. marks.json is
written after the commit; a rerun after a failed write tags nothing more (set_reviewed is idempotent) and writes it.
--dry-run prints the same and writes nothing.

Exit 2, nothing written: paths.review refused (server.check_folder), a marks.json that is no marks file, no database.
"""

import argparse
import json
import sys
from contextlib import closing
from pathlib import Path
from typing import NamedTuple, TypeIs

from manga_pipeline import config, db
from manga_pipeline.junk import store
from scripts.human_review import marks, refresh, reviewed, server

ACTIVE_ROWS = db.sql.SQL("SELECT id, series_key, kind, md5(key) AS digest, verdict FROM junk_decision WHERE ") + (
    store.ACTIVE
)
RECOUNT = (
    db.sql.SQL(
        "SELECT id, series_key, kind, md5(key) AS digest, verdict FROM junk_decision"
        " WHERE id = ANY(%s) AND %s = ANY(tags) AND "
    )
    + store.ACTIVE
)


def _is_obj_dict(value: object) -> TypeIs[dict[object, object]]:
    return isinstance(value, dict)


class RefusedError(Exception):
    """The backfill cannot run (exit 2): nothing is written."""


class Outcome(NamedTuple):
    """The ok marks read, by unit: those tagged (unit -> decision id) and those listed (unit -> why)."""

    read: int
    tagged: dict[str, int]
    listed: dict[str, str]


def _sort(oks: dict[str, marks.Mark], active: list[db.Row]) -> Outcome:
    """Return which ok marks are tagged (their unit's active decision holds the mark's verdict) and which listed."""
    by_unit = {refresh.unit_id((r["series_key"], r["kind"], r["digest"])): r for r in active}
    tagged: dict[str, int] = {}
    listed: dict[str, str] = {}
    for u, m in sorted(oks.items()):
        row = by_unit.get(u)
        if row is None:
            listed[u] = "no active decision"
        elif row["verdict"] != m["verdict"]:
            listed[u] = f"verdict now {row['verdict']}, OK was on {m['verdict']}"
        else:
            tagged[u] = row["id"]
    return Outcome(len(oks), tagged, listed)


def _marks_after(all_marks: dict[str, marks.Mark], outcome: Outcome) -> dict[str, marks.Mark]:
    """Return marks.json after the backfill: no ok mark; a listed one a Later, a tagged one its note alone or gone."""
    out: dict[str, marks.Mark] = {}
    for u, m in all_marks.items():
        if m["mark"] != marks.OK:
            out[u] = m
        elif u in outcome.listed:
            out[u] = {**m, "mark": "later", "note": f"was OK at verdict {m['verdict']}. {m['note']}".strip()}
        elif m["note"]:
            out[u] = {**m, "mark": None}
    return out


def _recount(conn: db.Connection, path: Path, oks: dict[str, marks.Mark], outcome: Outcome) -> str | None:
    """Return what does not add up, else None: counted apart from _sort, from marks.json's text and the database.

    The ok units in the file must be exactly those tagged and listed; each tagged decision active, tagged, of its
    unit and of the verdict its mark was made on.
    """
    raw: object = json.loads(path.read_bytes())
    if not _is_obj_dict(raw):
        return f"{path} is no longer an object"
    in_file = {str(u) for u, m in raw.items() if _is_obj_dict(m) and m.get("mark") == marks.OK}
    if in_file != outcome.tagged.keys() | outcome.listed.keys() or outcome.tagged.keys() & outcome.listed.keys():
        return f"{len(in_file)} ok marks in {path}, {len(outcome.tagged)} tagged + {len(outcome.listed)} listed"
    rows = conn.execute(RECOUNT, (list(outcome.tagged.values()), store.REVIEWED)).fetchall()
    by_id = {r["id"]: r for r in rows}
    for u, did in outcome.tagged.items():
        row = by_id.get(did)
        if row is None or refresh.unit_id((row["series_key"], row["kind"], row["digest"])) != u:
            return f"decision {did} of unit {u}: not active with the tag"
        if row["verdict"] != oks[u]["verdict"]:
            return f"decision {did} of unit {u}: verdict {row['verdict']}, its OK was on {oks[u]['verdict']}"
    return None


def backfill(cfg: config.Config, *, dry_run: bool) -> Outcome:
    """Tag the ok marks' decisions and rewrite marks.json (neither with dry_run); return the outcome."""
    try:
        path = server.check_folder(cfg) / marks.FILE
        all_marks = marks.read(path, old_ok=True)
    except (server.RefusedError, marks.MarksError) as e:
        raise RefusedError(str(e)) from e
    oks = {u: m for u, m in all_marks.items() if m["mark"] == marks.OK}
    if not oks:  # none, or no marks.json: nothing to do
        return Outcome(0, {}, {})
    try:
        conn = db.open_database(cfg, builds=False)
    except db.NoDatabaseError as e:
        raise RefusedError(str(e)) from e
    with closing(conn), db.transaction(conn):
        outcome = _sort(oks, conn.execute(ACTIVE_ROWS).fetchall())
        ids = list(outcome.tagged.values())
        if not dry_run:
            reviewed.set_reviewed(conn, ids, on=True)
            problem = _recount(conn, path, oks, outcome)
            if problem is not None:
                msg = f"recount: {problem}: rolled back, nothing written"
                raise RuntimeError(msg)
    if not dry_run:
        marks.write(path, _marks_after(all_marks, outcome))
    return outcome


def main(argv: list[str] | None = None) -> int:
    """Run the backfill; exit 2 when refused."""
    parser = argparse.ArgumentParser(description="migrate.py's OK marks into the reviewed tag of their decisions.")
    parser.add_argument("--dry-run", action="store_true", help="print what it would do, write nothing")
    parser.add_argument("--config", help="config file (default: config.yaml)")
    args = parser.parse_args(argv)
    cfg = config.load(args.config)
    try:
        outcome = backfill(cfg, dry_run=args.dry_run)
    except RefusedError as e:
        sys.stderr.write(f"refused, nothing written: {e}\n")
        return 2
    for u, why in outcome.listed.items():
        sys.stdout.write(f"listed {u}: {why}\n")
    would = "would be " if args.dry_run else ""
    sys.stdout.write(
        f"{outcome.read} ok marks: {len(outcome.tagged)} {would}tagged reviewed, "
        f"{len(outcome.listed)} {would}listed (kept as Later)\n"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
