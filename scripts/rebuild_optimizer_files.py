"""Rebuild the retired optimizer's library files (origin `bulk`) from their originals (SPEC "Retroactive updates").

ORIGINALS is the folder the optimizer moved its source files to, <run>/<folder>/<file>; a series' `.optimizer.json`
names each file's place there. The folder is only read and linked from: a rebuild's original is a hard link in
<paths.retention>/optimizer/<series id>/<file id><suffix>, purged as any retained file is.

Selected are the named files of origin `bulk` that are confirmed, not busy, of an ok series in scope; with --series, a
file that already had a rebuild (dropped, or put back by `rewrite restore`) is left out. Each selected file, by series
and number, until --limit are queued: its original found and checked (every page decoded), linked, recorded as the
file's `original` and queued with `conversions.rebuild`. Nothing is undone after a refusal: an unused link is purged,
and a later run starts from it. Every file not queued is listed with why. No lock: each file has its own guarded
transactions, as in `rewrite rebuild`.

--dry-run finds and checks every selected file whatever --limit is, but decodes no page, and writes nothing.

Usage, from the project root:
python -m scripts.rebuild_optimizer_files ORIGINALS (--series ID... | --files ID...) --limit N [--dry-run]
    [--config PATH]
Exit 0; 1 when the share, a file operation or the database failed (run it again); 2 bad arguments or config; 4 when a
preflight check fails or the database cannot be opened.
"""

import argparse
import io
import os
import sys
import time
from collections.abc import Iterator, Sequence
from contextlib import closing
from pathlib import Path, PurePosixPath
from typing import NamedTuple

from manga_pipeline import config, conversions, db, errors, names, preflight, rewrite, settings, validation, workflow
from manga_pipeline.convert import record_reader
from manga_pipeline.db import sql

CHECKS = (preflight.WORKFLOW_SETTINGS, preflight.SHARE_FOLDERS_PRESENT, preflight.SHARE_SPACE)
FOLDER = "optimizer"  # below paths.retention: the links, 1 folder per series
_BUSY = rewrite.BUSY.format(p=sql.Identifier("f"))

NAMED = sql.SQL("""SELECT f.id, f.series_id, f.origin, f.state, f.library_path, f.identity, f.source_name,
        s.folder, s.status AS series_status, {scope} AS in_scope, {busy} AS busy,
        EXISTS (SELECT 1 FROM chapter c WHERE c.published_file_id = f.id AND c.status = 'done' AND {linked}) AS rebuilt
    FROM published_file f JOIN series s ON s.id = f.series_id
    WHERE f.id = ANY(%(files)s::bigint[]) OR (f.origin = 'bulk' AND f.series_id = ANY(%(series)s::bigint[]))
    ORDER BY f.series_id, f.comicinfo_number::double precision, f.id""").format(
    scope=workflow.SCOPE, busy=_BUSY, linked=workflow.LINKED.format(c=sql.Identifier("c"))
)
RECORD = sql.SQL("""UPDATE published_file f SET original = %(original)s
    WHERE f.id = %(file)s AND f.origin = 'bulk' AND f.state = 'confirmed' AND f.library_path = %(library_path)s
        AND NOT {busy}""").format(busy=_BUSY)


class NotTakenError(Exception):
    """Why a file is not rebuilt (its text)."""


class Request(NamedTuple):
    """What a run was asked for: the originals' folder, the named series or files, and how many to queue."""

    originals: Path
    series: Sequence[int]
    files: Sequence[int]
    limit: int
    dry_run: bool


def original_place(record: record_reader.Record, source_name: str) -> str:
    """Return the place below ORIGINALS of the 1 original of the record's chapter file named source_name.

    NotTakenError when the record has no such chapter, it was merged from several files, or its source has no place.
    """
    chapters = [c for c in record["chapters"] if PurePosixPath(c["file"]).stem == source_name]
    if len(chapters) != 1:
        msg = f"its record holds {len(chapters)} chapters of the file {source_name!r}"
        raise NotTakenError(msg)
    chapter = chapters[0]
    if len(chapter["sources"]) != 1:
        msg = f"merged from {len(chapter['sources'])} originals"
        raise NotTakenError(msg)
    sources = [
        s
        for s in record["sources"]
        if s["file"] == chapter["sources"][0]
        and s["fate"] == record_reader.CHAPTER
        and s.get("output") == chapter["output"]
    ]
    if len(sources) != 1:
        msg = f"its record names {len(sources)} sources for it"
        raise NotTakenError(msg)
    run, folder = sources[0].get("trash_run"), sources[0].get("trash_folder")
    if not run or not folder:
        msg = "its record names no place of its original"
        raise NotTakenError(msg)
    return f"{run}/{folder}/{sources[0]['file']}"


def not_selected(row: db.Row, *, by_series: bool) -> str | None:
    """Return why a named file is not selected, None when it is."""
    reasons = (
        (row["origin"] != "bulk", f"origin {row['origin']}: not a file of the optimizer"),
        (row["state"] != "confirmed", "not confirmed yet"),
        (not row["in_scope"], "its series is out of scope"),
        (row["series_status"] != "ok", f"its series is {row['series_status']}"),
        (row["busy"], "busy (a rebuild or another change is open)"),
        (
            by_series and row["rebuilt"],
            "it had a rebuild that was dropped or put back: name it with --files to take it again",
        ),
    )
    return next((why for holds, why in reasons if holds), None)


class Rebuilder:
    """1 run over the named files."""

    def __init__(self, cfg: config.Config, conn: db.Connection, request: Request) -> None:
        """Take the run's configuration, connection and request; a series' record is read once."""
        self.cfg = cfg
        self.conn = conn
        self.request = request
        self.records: dict[int, record_reader.Record | str] = {}
        self.queued = 0
        self.takeable = 0
        self.listed = 0

    def run(self) -> Iterator[str]:
        """Take the files in order; yield 1 line per file as it is known, then the counts."""
        started = time.monotonic()
        rows = self.conn.execute(
            NAMED,
            {
                **workflow.scope_params(self.cfg),
                "files": list(self.request.files),
                "series": list(self.request.series),
            },
        ).fetchall()
        for missing in sorted(set(self.request.files) - {r["id"] for r in rows}):
            self.listed += 1
            yield f"file {missing}: no such published file"
        for empty in sorted(set(self.request.series) - {r["series_id"] for r in rows}):
            yield f"series {empty}: no bulk file"
        left = 0
        for row in rows:
            if (why := not_selected(row, by_series=bool(self.request.series))) is not None:
                self.listed += 1
                yield f"file {row['id']}: {why}"
            elif not self.request.dry_run and self.queued >= self.request.limit:
                left += 1
            else:
                yield self._take(row)
        yield self._summary(left, time.monotonic() - started)

    def _summary(self, left: int, seconds: float) -> str:
        opened = db.one_row(self.conn, sql.SQL("SELECT count(*) FROM chapter WHERE {}").format(conversions.OPEN))[0]
        did = f"dry run: {self.takeable} to queue" if self.request.dry_run else f"{self.queued} queued"
        return (
            f"{did}, {self.listed} listed, {left} left by --limit, in {seconds:.0f} s; "
            f"{opened} conversions and rebuilds open, export and intake queue their own below "
            f"{self.cfg['export']['rewrites_open']}"
        )

    def _take(self, row: db.Row) -> str:
        """Check 1 selected file and queue its rebuild; return its line."""
        try:
            with workflow.share_errors():
                original = self._checked_original(row)
                if self.request.dry_run:
                    self.takeable += 1
                    return f"file {row['id']}: would be rebuilt from {original}"
                self._record(row, self._link(row, original))
        except NotTakenError as e:
            self.listed += 1
            return f"file {row['id']}: {e}"
        queued, listed = conversions.rebuild(self.cfg, self.conn, [row["id"]])
        self.queued += len(queued)
        self.listed += len(listed)
        return (queued or listed)[0]

    def _checked_original(self, row: db.Row) -> Path:
        """Return the file's original once a rebuild can take it, the cheapest checks first; NotTakenError else."""
        try:
            original = config.confined_below(
                self.request.originals, original_place(self._record_of(row), row["source_name"])
            )
        except config.PathError as e:
            raise NotTakenError(str(e)) from None
        if names.number_key(names.read_identity(row["identity"])[3]) is None:
            msg = "its name gives no chapter number: discover would hold it"
            raise NotTakenError(msg)
        if not errors.exists(original):
            msg = f"its original {original} is missing"
            raise NotTakenError(msg)
        if (why := conversions.identity_problem(original, row)) is not None:
            raise NotTakenError(why)
        if not self.request.dry_run:
            verdict = validation.check(original, validation.chapter_key(row["identity"]), ())
            if verdict.kind != "ok":
                msg = f"its original does not pass validation: {verdict.reason}"
                raise NotTakenError(msg)
        return original

    def _record_of(self, row: db.Row) -> record_reader.Record:
        """Return the record of the file's series; NotTakenError when the series has none that loads."""
        series_id = row["series_id"]
        if series_id not in self.records:
            self.records[series_id] = self._load(row["folder"])
        found = self.records[series_id]
        if isinstance(found, str):
            raise NotTakenError(found)
        return found

    def _load(self, folder: str | None) -> record_reader.Record | str:
        if folder is None:
            return "its series has no folder"
        try:
            return record_reader.load(config.to_local(self.cfg, folder))
        except FileNotFoundError as e:
            if errors.dropped_share(e):
                raise
            return f"its series has no {record_reader.RECORD_NAME}"
        except record_reader.RecordError as e:
            return f"its series' record cannot be used: {e}"

    def _link(self, row: db.Row, original: Path) -> Path:
        """Hard-link the original into retention; return the link (one already made for the file is kept)."""
        folder = config.abs_path(self.cfg["paths"]["retention"]) / FOLDER / str(row["series_id"])
        folder.mkdir(parents=True, exist_ok=True)
        link = folder / f"{row['id']}{original.suffix}"
        os.utime(original)  # 1 inode with the link: set first, so that no purge sees the link past its period
        try:
            os.link(original, link)
        except FileExistsError:
            if not link.samefile(original):
                msg = f"another file is at its link's place, {link}"
                raise NotTakenError(msg) from None
        return link

    def _record(self, row: db.Row, link: Path) -> None:
        """Record the link as the file's original; NotTakenError when the file changed since it was selected."""
        params = {
            "original": config.to_stored(self.cfg, link),
            "file": row["id"],
            "library_path": row["library_path"],
        }
        with db.transaction(self.conn):
            changed = self.conn.execute(RECORD, params).rowcount
        if not changed:
            msg = "changed since it was selected: name it again"
            raise NotTakenError(msg)


def _positive(text: str) -> int:
    value = int(text)
    if value < 1:
        msg = f"{value} is not at least 1"
        raise argparse.ArgumentTypeError(msg)
    return value


def parse(argv: Sequence[str] | None) -> tuple[Request, str | None]:
    """Return the command line's request and config path; SystemExit 2 for bad arguments."""
    parser = argparse.ArgumentParser(description="Rebuild the retired optimizer's files from their originals.")
    parser.add_argument("originals", type=Path, help="the folder of the originals, <run>/<folder>/<file>")
    chosen = parser.add_mutually_exclusive_group(required=True)
    chosen.add_argument("--series", type=int, nargs="+", default=[], metavar="ID", help="every file of these series")
    chosen.add_argument("--files", type=int, nargs="+", default=[], metavar="ID", help="these published files")
    parser.add_argument("--limit", type=_positive, required=True, metavar="N", help="queue at most N files")
    parser.add_argument("--dry-run", action="store_true", help="list what would be queued; decode and write nothing")
    parser.add_argument("--config", help="config file (default: config.yaml)")
    args = parser.parse_args(argv)
    originals: Path = args.originals
    if not originals.is_dir():
        parser.error(f"{originals} is not a folder")
    return Request(originals, args.series, args.files, args.limit, args.dry_run), args.config


def main(argv: Sequence[str] | None = None) -> int:
    """Rebuild the named files; print 1 line per file and the counts."""
    for stream in (sys.stdout, sys.stderr):  # series and file names print on any console, redirected or not
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(encoding="utf-8")
    request, config_path = parse(argv)
    try:
        cfg = settings.load(config.load_machine(config_path))
        preflight.run(cfg, CHECKS)
        with closing(db.open_database(cfg, builds=False)) as conn:
            for line in Rebuilder(cfg, conn, request).run():
                sys.stdout.write(f"{line}\n")
                sys.stdout.flush()
    except config.ConfigError as e:
        sys.stderr.write(f"error: {e}\n")
        return 2
    except (preflight.PreflightError, db.CannotConnectError, db.NoDatabaseError, db.SchemaError) as e:
        sys.stderr.write(f"error: {e}\n")
        return 4
    except (workflow.Unreachable, OSError, db.Error) as e:
        sys.stderr.write(f"error: stopped, run it again: {e}\n")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
