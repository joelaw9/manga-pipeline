"""Retroactive rewrites of published files (SPEC "Retroactive updates"): compare, comicinfo, publish, finish, restore.

`export`'s comparison, a rewrite chapter's comicinfo and publish (which only queues the rewrite on its file's row; its
convert, for a cover, is rewrite_covers'), `finish` (the file acts, recorded step by step on the row), and the progress
restore once Kavita has re-read the file.

A rewrite never re-encodes pages (except junk rework, which re-encodes only modified pages in their own format), and the
library never lacks the chapter's file. Only `export` (1 at a time fleet-wide: its run lock) acts on a queued row.
"""

import hashlib
import json
import logging
import os
import zipfile
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Literal, NamedTuple

from manga_pipeline import (
    archive,
    baseline,
    chapter_names,
    comicinfo,
    config,
    db,
    errors,
    handled,
    names,
    preflight,
    retention,
    rewrite_covers,
    volumes,
    workflow,
)
from manga_pipeline.clients import http
from manga_pipeline.clients import kavita as kavita_client
from manga_pipeline.db import sql
from manga_pipeline.metadata import covers as cover_images
from manga_pipeline.metadata import naming, platforms, rewrite_plan
from manga_pipeline.stages import comicinfo as comicinfo_stage
from manga_pipeline.stages import convert, publish

if TYPE_CHECKING:
    from manga_pipeline.replies import Json

log = logging.getLogger(__name__)

# The modules whose code decides a published file's volume: a change to them compares every series again.
_CODE_MODULES = ("metadata/naming.py", "chapter_names.py", "names.py", "volumes.py", "metadata/platforms.py",
                 "metadata/episodes.py", "metadata/rewrite_plan.py", "comicinfo.py")  # fmt: skip
CODE = hashlib.sha256(b"".join((Path(__file__).parent / m).read_bytes() for m in _CODE_MODULES)).hexdigest()
# Elements the comicinfo stage writes from the series (new on a rewrite; Genre and Tags the old file's own when the
# series' records give neither); every other element of the old file is its
# own chapter's and is kept, Notes, PageCount and BlackAndWhite included (SPEC "Retroactive updates").
SERIES_LEVEL = (comicinfo_stage.OWN - {"Notes", "PageCount", "BlackAndWhite"}) | {"Series", "LocalizedSeries", "Volume"}
# Columns of a queued rewrite on its published_file row, cleared together.
PENDING = workflow.FILE_PENDING
CARRY = workflow.FILE_CARRY
PROGRESS = CARRY[:-1]
# Open rewrite chapters and better copies (both name their file): the cap export.rewrites_open counts them. A chapter
# that replaces an adopted file is counted apart, with the adopted files' conversions (SPEC "State").
OPEN_REWRITES = sql.SQL("published_file_id IS NOT NULL AND status NOT IN ('done', 'needs_human') AND NOT {}").format(
    workflow.REPLACES_ADOPTED.format(c=sql.Identifier("chapter"))
)
# A published file busy with a change, {p} its alias (fill it with sql.Identifier(alias)).
BUSY = workflow.FILE_BUSY
# A series a rename must leave alone, {s} its alias (SPEC "Retroactive updates", Series names): a file with a rewrite
# or copy queued, a wait for Kavita, a cover refresh due or a failed rewrite (BUSY's file part), or a chapter claimed or
# at publish or confirm not done. An open conversion or rewrite chapter before publish does not count: its
# ComicInfo.xml is built at the comicinfo stage from the series row, so it takes the new name.
RENAME_BUSY = sql.SQL("""(EXISTS (SELECT 1 FROM published_file f WHERE f.series_id = {s}.id
        AND (f.pending_path IS NOT NULL OR f.indexed_since IS NOT NULL OR f.pending_error IS NOT NULL
            OR f.carry_cover IS TRUE))
    OR EXISTS (SELECT 1 FROM chapter c WHERE c.series_id = {s}.id
        AND (c.status = 'claimed' OR (c.stage IN ('publish', 'confirm') AND c.status <> 'done'))))""")
# finish's file acts, each recorded in published_file.pending_step once done
STEP_DATED, STEP_RETAINED, STEP_RENAMED, STEP_OLD_REMOVED, STEP_PARTS_REMOVED = 1, 2, 3, 4, 5
# The columns of a file version (previous_values' "before"): what a restore writes back.
# junk_chapter is no column of publish.ROW_VALUES: stored previous versions may hold it, and a restore writes it back.
VERSION = tuple(
    dict.fromkeys(
        (
            *publish.ROW_VALUES,
            "junk_chapter",
            "library_path",
            "size",
            "comicinfo_volume",
            "volume_source",
            "comicinfo_title",
            "cover_state",
            "unedited",
            "original",
            "joined_parts",
            "replaced",
        )
    )
)
# What a replace by a download chapter leaves that a rewrite, a join or a series rename changes (previous_values'
# "after"): a restore is refused once one differs. cover_volume: rewrite_covers.cover_volume of cover_state.
COMPARED = ("comicinfo_series", "comicinfo_title", "comicinfo_volume", "cover_volume", "joined_parts")


def past_rename(pending_path: str | None, pending_step: int | None) -> bool:
    """Whether a queued rewrite has renamed its file in: `rewrite drop` is refused, `rewrite retry` finishes it."""
    return pending_path is not None and pending_step is not None and pending_step >= STEP_RENAMED


def _set_null(columns: Iterable[str]) -> sql.Composed:
    """`column = NULL, ...` of columns, an SQL SET list."""
    return sql.SQL(", ").join(sql.SQL("{} = NULL").format(sql.Identifier(c)) for c in columns)


def compared(file: db.Row) -> dict[str, object]:
    """Return a published file's COMPARED values (a stale:V cover and a volume:V cover are the same volume's)."""
    return {c: rewrite_covers.cover_volume(file["cover_state"]) if c == "cover_volume" else file[c] for c in COMPARED}


def is_restore(row: db.Row) -> bool:
    """Return whether a row's queued replace is a restore (`rewrite restore`)."""
    return bool(row["pending_copy"] and row["pending_copy"].get("restore"))


def is_rework_copy(row: db.Row) -> bool:
    """Return whether a row's queued replace is a junk rework (never imports `rework`)."""
    return bool(row["pending_copy"] and row["pending_copy"].get("rework"))


# --- the comparison


def open_count(conn: db.Connection) -> int:
    """Return how many rewrite / better-copy chapters are currently open (under export.rewrites_open)."""
    return db.one_row(conn, sql.SQL("SELECT count(*) FROM chapter WHERE {}").format(OPEN_REWRITES))[0]


def in_flight_count(conn: db.Connection) -> int:
    """Return open rewrite/copy chapters plus files with a pending rewrite in 1 query (single MVCC snapshot)."""
    return db.one_row(
        conn,
        sql.SQL(
            "SELECT (SELECT count(*) FROM chapter WHERE {})"
            " + (SELECT count(*) FROM published_file WHERE pending_path IS NOT NULL)"
        ).format(OPEN_REWRITES),
    )[0]


def _overrides_stat(cfg: config.Config) -> str:
    """Return a deterministic JSON fingerprint of every *.yaml file in paths.naming_overrides."""
    folder = config.abs_path(cfg["paths"]["naming_overrides"])
    stats: dict[str, list[int]] = {}
    with workflow.share_errors():
        try:
            it = os.scandir(folder)
        except FileNotFoundError as e:
            if errors.dropped_share(e):
                raise
            return json.dumps(stats, sort_keys=True)
        with it:
            for entry in it:
                if not entry.name.endswith(".yaml"):
                    continue
                try:
                    if entry.is_file():
                        st = entry.stat()
                        stats[entry.name[:-5]] = [st.st_mtime_ns, st.st_ctime_ns, st.st_size]
                except FileNotFoundError as e:
                    if errors.dropped_share(e):
                        raise
    return json.dumps(stats, sort_keys=True)


_STAT_LEN = 3


def _parse_overrides_stat(text: str) -> dict[str, tuple[int, int, int]] | None:
    """Parse stored `naming_overrides_stat` JSON into `{rules_key: (mtime_ns, ctime_ns, size)}`, or None if invalid."""
    try:
        raw: Json = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(raw, dict):
        return None
    parsed: dict[str, tuple[int, int, int]] = {}
    for key, val in raw.items():
        if not isinstance(val, list) or len(val) != _STAT_LEN:
            return None
        mtime_ns, ctime_ns, size = val
        if type(mtime_ns) is not int or type(ctime_ns) is not int or type(size) is not int:
            return None
        parsed[key] = (mtime_ns, ctime_ns, size)
    return parsed


def _mark_global_dirty(ctx: workflow.Context) -> None:
    """Mark affected `series_naming` rows dirty in 1 transaction when naming code or override files changed."""
    conn = ctx.conn
    overrides_stat = _overrides_stat(ctx.cfg)
    old_code = db.meta_get(conn, "naming_code")
    old_raw = db.meta_get(conn, "naming_overrides_stat")
    if old_code == CODE and old_raw == overrides_stat:
        return
    with db.transaction(conn):
        db.meta_set(conn, "naming_code", CODE)
        db.meta_set(conn, "naming_overrides_stat", overrides_stat)
        old_map = None if old_raw is None else _parse_overrides_stat(old_raw)
        new_map = _parse_overrides_stat(overrides_stat)
        if old_code != CODE or old_map is None or new_map is None:
            conn.execute("UPDATE series_naming SET dirty = true, dirty_seq = dirty_seq + 1")
            return
        changed_keys = sorted(k for k in old_map.keys() | new_map.keys() if old_map.get(k) != new_map.get(k))
        if changed_keys:
            conn.execute(
                """UPDATE series_naming sn SET dirty = true, dirty_seq = sn.dirty_seq + 1
                FROM series s WHERE sn.series_id = s.id AND s.rules_key = ANY(%s)""",
                (changed_keys,),
            )


def compare(ctx: workflow.Context) -> None:
    """Compare every in-scope ok series with a Kavita id and its baseline taken whose naming inputs changed.

    Queue a rewrite chapter for each published file whose volume or cover should change, while fewer than
    export.rewrites_open are open (OPEN_REWRITES: chapters replacing adopted files have their own count), and record
    the cover images wanted. A series compared whole stores the hash it was compared with; one cut short, or whose
    files' covers could not be read, is compared again next run.
    """
    _mark_global_dirty(ctx)
    conn, cap = ctx.conn, ctx.cfg["export"]["rewrites_open"]
    candidates = conn.execute(
        sql.SQL("""SELECT s.* FROM series s
        LEFT JOIN series_naming sn ON sn.series_id = s.id
        WHERE s.status = 'ok' AND s.kavita_series_id IS NOT NULL AND {scope}
            AND (sn.series_id IS NULL OR sn.dirty)
        ORDER BY s.id""").format(scope=workflow.SCOPE),
        workflow.scope_params(ctx.cfg),
    ).fetchall()
    room = cap - open_count(conn)
    for series in candidates:
        ctx.beat()
        if baseline.needed(series):
            continue
        if room <= 0:
            log.info("%s: %d rewrites open (export.rewrites_open): the comparison waits", ctx.part, cap)
            return
        if not rewrite_covers.fill_states(ctx, series):  # outside the lock: it may read many files once
            continue
        if _compare_series(ctx, series, cap):
            room = cap - open_count(conn)


class _Snapshot(NamedTuple):
    series: db.Row
    digest: str
    seq: int | None
    unchanged: bool
    todo: dict[int, "Change"]
    wants: set[str]


def _snapshot_compare(ctx: workflow.Context, series: db.Row) -> _Snapshot | None:
    """Warm overrides outside the DB snapshot, then read the series, dirty_seq, _hash and (if changed) _plan lock-free.

    None when the series' rules key changed since its override file was read, or it is no longer ok with a Kavita id:
    it stays dirty, compared next run (or once it is ok again).
    """
    conn, sid = ctx.conn, series["id"]
    with workflow.share_errors():
        volumes.override_file(config.abs_path(ctx.cfg["paths"]["naming_overrides"]), series["rules_key"])
    with db.snapshot(conn):
        warmed, series = series["rules_key"], db.one_row(conn, "SELECT * FROM series WHERE id = %s", (sid,))
        if series["rules_key"] != warmed or series["status"] != "ok" or series["kavita_series_id"] is None:
            return None
        sn = conn.execute("SELECT naming_hash, dirty_seq FROM series_naming WHERE series_id = %s", (sid,)).fetchone()
        seq = None if sn is None else sn["dirty_seq"]
        stored = None if sn is None else sn["naming_hash"]
        digest = _hash(ctx, series)
        if sn is not None and digest == stored:
            return _Snapshot(series, digest, seq, unchanged=True, todo={}, wants=set())
        todo, wants, _, _ = _plan(ctx, series)
        return _Snapshot(series, digest, seq, unchanged=False, todo=todo, wants=wants)


def _commit_compare(ctx: workflow.Context, snap: _Snapshot, cap: int) -> int:
    """Commit a snapshot's comparison under WRITE_LOCK, aborting cleanly if concurrently dirtied or out of room."""
    conn, sid = ctx.conn, snap.series["id"]
    with db.transaction(conn):
        current = conn.execute("SELECT dirty_seq FROM series_naming WHERE series_id = %s", (sid,)).fetchone()
        if (None if current is None else current[0]) != snap.seq:
            return 0
        if snap.unchanged:
            conn.execute("UPDATE series_naming SET dirty = false WHERE series_id = %s", (sid,))
            return 0
        room = max(0, cap - open_count(conn))
        if room <= 0:
            return 0  # out of room under WRITE_LOCK: dirty stays true so the next run compares again
        if snap.wants:
            conn.execute(
                """INSERT INTO volume_cover_wanted (series_id, volume)
                SELECT %s, v FROM unnest(%s::bigint[]) AS v ON CONFLICT DO NOTHING""",
                (sid, [int(v) for v in sorted(snap.wants)]),  # a wanted volume is whole (_plan)
            )
        made = _queue(ctx, snap.series, snap.todo, room)
        if made >= room and len(snap.todo) > room:
            return made  # cut short: dirty stays true so the next run compares again
        conn.execute(
            """INSERT INTO series_naming (series_id, naming_hash, compared_at, dirty, dirty_seq)
            VALUES (%s, %s, %s, false, 1)
            ON CONFLICT (series_id) DO UPDATE SET naming_hash = excluded.naming_hash,
                compared_at = excluded.compared_at, dirty = false""",
            (sid, snap.digest, db.now(conn)),
        )
        return made


def _compare_series(ctx: workflow.Context, series: db.Row, cap: int) -> int:
    """Compare 1 dirty series lock-free in a snapshot, then commit under WRITE_LOCK if still current."""
    conn = ctx.conn
    try:
        snap = _snapshot_compare(ctx, series)
    except volumes.OverrideError as e:  # the series' own file: a person must fix it, as at comicinfo
        with db.transaction(conn):
            workflow.needs_human(conn, "series", series["id"], f"{e} (comparing its published files)")
        log.warning("%s: series %s (%s): %s", ctx.part, series["id"], series["name"], e)
        return 0
    except volumes.VolumeError as e:  # a download's volume: its chapter is held at comicinfo; compared again
        log.warning("%s: series %s (%s): not compared: %s", ctx.part, series["id"], series["name"], e)
        return 0
    if snap is None:
        log.info(
            "%s: series %s (%s): changed since it was read: compared next run", ctx.part, series["id"], series["name"]
        )
        return 0
    made = _commit_compare(ctx, snap, cap)
    if made:
        log.info("%s: series %s (%s): %d rewrite(s) queued", ctx.part, series["id"], series["name"], made)
    return made


def _queue(ctx: workflow.Context, series: db.Row, todo: dict[int, "Change"], room: int) -> int:
    """Queue a rewrite chapter for todo's files ({file id: Change}) in order until room are made; how many were."""
    made = 0
    for file_id, change in todo.items():
        if made >= room:
            break
        made += _queue_chapter(ctx, series, file_id, change)
    return made


type CoverChange = tuple[Literal["drop"]] | tuple[Literal["insert"], str, db.Row]
"""A file's cover change: ("drop",), or ("insert", volume, its series_volume_cover row)."""


class Change(NamedTuple):
    """The change a rewrite chapter makes to 1 published file (_plan).

    Its volume and volume source, its cover (None, ("insert", volume, its series_volume_cover row) or ("drop",)), its
    title ("" = untitled) and the unedited values it keeps afterwards (rewrite_plan.edit_changes).
    """

    volume: float | None
    source: str | None
    cover: CoverChange | None
    title: str
    unedited: naming.Unedited | None


def _plan(ctx: workflow.Context, series: db.Row) -> tuple[dict[int, Change], set[str], bool, dict[int, db.Row]]:
    """Return (todo, wants, unknown, files) of 1 series.

    todo: {published file id: Change} of the files whose volume, cover or (by a hand edit) title should change, in id
    order; wants: the volumes whose cover image intake should fetch (that file's cover is then left for later); unknown:
    some file's cover is not known yet (covers are then left out). VolumeError as naming.resolve raises it.

    An adopted file (origin library) is never changed: it keeps the volume and cover it holds. For choosing a volume's
    cover file, one still to be converted counts at the volume its conversion will publish it in, and holds that
    volume's cover where it is until then; one never to be converted (never_converted) is no volume's cover file.
    """
    conn, sid = ctx.conn, series["id"]
    rows, overrides, mangadex, platform = chapter_names.inputs(ctx, series)
    basis = series["naming_basis"]
    files = {r["id"]: r for r in conn.execute("SELECT * FROM published_file WHERE series_id = %s", (sid,))}
    adopted = {i for i, f in files.items() if f["origin"] == "library"}
    edits, unedited = chapter_names.edits(conn, sid), {i: f["unedited"] for i, f in files.items()}
    held = rewrite_plan.held(rows, edits, unedited)
    edited = {i: e for i, e in rewrite_plan.edit_changes(rows, edits, unedited).items() if i not in adopted}
    resolved = {
        i: v for i, v in rewrite_plan.changes(basis, rows, overrides, mangadex, platform).items() if i not in held
    }
    moved: dict[int, tuple[float | None, str | None]] = {i: v for i, v in resolved.items() if i not in adopted}
    moved.update({i: (v, source) for i, (v, source, _, _) in edited.items() if i in held})
    states = {i: f["cover_state"] for i, f in files.items()}
    unknown = any(s is None for s in states.values())
    cover: dict[int, CoverChange] = {}
    wants: set[str] = set()
    if not unknown:
        taken = {
            r[0]
            for r in conn.execute(
                """SELECT v.volume FROM volume_cover v JOIN chapter c ON c.id = v.chapter_id
                WHERE c.series_id = %s AND c.status <> 'done'""",
                (sid,),
            )
        }
        images: dict[str, db.Row] = {
            names.fmt_num(r["volume"]): r
            for r in conn.execute("SELECT volume, path, sha256 FROM series_volume_cover WHERE series_id = %s", (sid,))
        }
        given_up: set[str] = {
            names.fmt_num(r[0])
            for r in conn.execute(
                "SELECT volume FROM volume_cover_wanted WHERE series_id = %s AND attempts >= %s",
                (sid, ctx.cfg["workflow"]["attempt_limit"]),
            )
        }
        records = {
            r["kind"]: r["payload"]
            for r in conn.execute(
                "SELECT kind, payload FROM fetched WHERE series_id = %s AND source = 'mangadex' AND kind = ANY(%s)",
                (sid, ["manga", "covers"]),
            )
        }
        shas = {v: r["sha256"] for v, r in images.items()}
        never = never_converted(conn, sid)
        pending = adopted - never  # adopted files still to be converted
        now = rewrite_plan.moved_rows(rows, moved | {i: v for i, v in resolved.items() if i in pending})
        covered = naming.covered_volumes(basis, now, overrides or {}, mangadex)
        kept = rewrite_plan.Kept(taken, pending, never)
        acts = rewrite_plan.cover_changes(now, covered, states=states, images=shas, kept=kept)
        for fid, act in acts.items():
            if fid in adopted:
                continue
            if act[0] == "drop":
                cover[fid] = ("drop",)
            elif (v := names.fmt_num(number := act[1])) in images:
                cover[fid] = ("insert", v, images[v])
            else:
                if (
                    v not in given_up
                    and number == int(number)
                    and records.get("manga")
                    and cover_images.volume_choice(records["manga"], records.get("covers") or [], number)
                ):
                    wants.add(v)
                if rewrite_covers.cover_volume(states[fid]) is not None:  # another volume's cover: dropped meanwhile
                    cover[fid] = ("drop",)
    todo: dict[int, Change] = {}
    for fid in sorted(set(moved) | set(cover) | set(edited)):
        current = (names.to_volume(files[fid]["comicinfo_volume"]), files[fid]["volume_source"])
        title, kept = edited.get(fid, (None, None, files[fid]["comicinfo_title"] or "", files[fid]["unedited"]))[2:]
        volume, source = moved.get(fid, current)
        todo[fid] = Change(volume, source, cover.get(fid), title, kept)
    return todo, wants, unknown, files


def never_converted(conn: db.Connection, series_id: int) -> set[int]:
    """Return the series' adopted files never to be converted: a done chapter, no open chapter or queued replace.

    A dropped or given-up conversion, or a restore (conversions.CANDIDATE never takes them again); an open chapter
    (such as a dropped adopted file's rebuild) or a queued replace (pending_path, before the file's origin changes)
    means the file is still being converted.
    """
    return {
        r[0]
        for r in conn.execute(
            """SELECT DISTINCT p.id FROM published_file p JOIN chapter c ON c.published_file_id = p.id
            WHERE p.series_id = %s AND p.origin = 'library' AND p.pending_path IS NULL AND c.status = 'done'
                AND NOT EXISTS (SELECT 1 FROM chapter o WHERE o.published_file_id = p.id AND o.status <> 'done')""",
            (series_id,),
        )
    }


def _hash(ctx: workflow.Context, series: db.Row) -> str:
    """Return the hash of the series' naming inputs. VolumeError for a malformed override file.

    The inputs: its basis, override file, hand edits, stored MangaDex aggregate, cover list and platform list, its
    stored cover images, the cover images wanted and whether each reached workflow.attempt_limit, the naming code, its
    published files' rows, its open downloads and the covers they took, its open rewrites, and its adopted files never
    to be converted.
    """
    conn, sid = ctx.conn, series["id"]
    overrides = volumes.override_file(config.abs_path(ctx.cfg["paths"]["naming_overrides"]), series["rules_key"])
    fetched = conn.execute(
        """SELECT source, kind, payload_hash FROM fetched WHERE series_id = %s
            AND ((source = 'mangadex' AND kind IN ('aggregate', 'covers', 'manga')) OR kind = %s)
        ORDER BY source, kind""",
        (sid, platforms.KIND),
    ).fetchall()
    files = conn.execute(
        """SELECT id, identity, library_path, state, comicinfo_volume, comicinfo_number, comicinfo_title,
            comicinfo_date, kind, volume_source, source_name, pending_path, indexed_since, pending_error, cover_state,
            pending_cover, carry_cover, unedited, origin
        FROM published_file
        WHERE series_id = %s
        ORDER BY id""",
        (sid,),
    ).fetchall()
    downloads = conn.execute(  # the rows chapter_names reads: claims coming and going change nothing
        sql.SQL(
            """SELECT id, identity, number, download_path, download_comicinfo, redownload, naming_kind,
                comicinfo_number, comicinfo_volume, comicinfo_title, comicinfo_date, naming_volume_source
            FROM chapter
            WHERE {open} ORDER BY id"""
        ).format(open=chapter_names.OPEN_WHERE),
        {"series": sid, "open": list(chapter_names.OPEN)},
    ).fetchall()
    rewrites = conn.execute(  # a file skipped for its open rewrite is compared again once that chapter ends
        "SELECT id FROM chapter WHERE series_id = %s AND published_file_id IS NOT NULL AND status <> 'done'"
        " ORDER BY id",
        (sid,),
    ).fetchall()
    images = conn.execute(
        "SELECT volume, sha256 FROM series_volume_cover WHERE series_id = %s ORDER BY volume", (sid,)
    ).fetchall()
    wanted = conn.execute(
        "SELECT volume, attempts >= %s FROM volume_cover_wanted WHERE series_id = %s ORDER BY volume",
        (ctx.cfg["workflow"]["attempt_limit"], sid),
    ).fetchall()
    taken = conn.execute(
        """SELECT v.volume FROM volume_cover v JOIN chapter c ON c.id = v.chapter_id
        WHERE c.series_id = %s AND c.status <> 'done' ORDER BY v.volume""",
        (sid,),
    ).fetchall()
    inputs: list[object] = [series["naming_basis"], overrides, [tuple(r) for r in fetched], CODE]
    inputs += [[tuple(r) for r in files], [tuple(r) for r in downloads], [tuple(r) for r in rewrites]]
    edits = conn.execute(
        "SELECT season, side, number, title, volume FROM naming_edit WHERE series_id = %s ORDER BY side, season,"
        " number",
        (sid,),
    ).fetchall()
    inputs += [
        [tuple(r) for r in images],
        [tuple(r) for r in wanted],
        [tuple(r) for r in taken],
        [tuple(r) for r in edits],
        sorted(never_converted(conn, sid)),
    ]
    return hashlib.sha256(json.dumps(inputs, sort_keys=True, default=str).encode()).hexdigest()


def _queue_chapter(ctx: workflow.Context, series: db.Row, file_id: int, change: Change) -> int:
    """Make 1 rewrite chapter for a confirmed published file with no open chapter and nothing queued or awaited.

    It starts at convert when its cover changes (an insert's cover handed over as a volume_cover row), else at
    comicinfo; it carries the file's title and unedited values afterwards (title "" = untitled). Returns 1 when made,
    else 0.
    """
    conn = ctx.conn
    row = conn.execute(
        sql.SQL("SELECT * FROM published_file p WHERE p.id = %s AND p.state = 'confirmed' AND NOT {}").format(
            BUSY.format(p=sql.Identifier("p"))
        ),
        (file_id,),
    ).fetchone()
    if row is None:
        return 0
    target = _target(row, change.volume, change.title)
    now = db.now(conn)
    made = conn.execute(
        """INSERT INTO chapter (series_id, kind, identity, source, stage, status, published_file_id, library_path,
            comicinfo_series, comicinfo_volume, comicinfo_number, comicinfo_title, comicinfo_date, naming_kind,
            naming_volume_source, naming_unedited, discovered_at, updated_at)
        VALUES (%s, 'rewrite', %s, %s, %s, 'ready', %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (published_file_id) WHERE published_file_id IS NOT NULL AND status != 'done' DO NOTHING
        RETURNING id""",
        (
            series["id"],
            row["identity"],
            row["source"],
            "comicinfo" if change.cover is None else "convert",
            file_id,
            target,
            series["comicinfo_series"],
            None if change.volume is None else names.fmt_num(change.volume),
            row["comicinfo_number"],
            change.title or None,
            row["comicinfo_date"],
            row["kind"],
            change.source,
            None if change.unedited is None else json.dumps(change.unedited),
            now,
            now,
        ),
    ).fetchone()
    if made is None:
        return 0
    if change.cover is not None and change.cover[0] == "insert":
        conn.execute(
            "INSERT INTO volume_cover (chapter_id, path, sha256, volume) VALUES (%s, %s, %s, %s)",
            (made["id"], change.cover[2]["path"], change.cover[2]["sha256"], change.cover[1]),
        )
    log.info(
        "%s: %s: volume %s -> %s (%s)%s%s%s", ctx.part, row["library_path"], row["comicinfo_volume"],
        None if change.volume is None else names.fmt_num(change.volume), change.source,
        f", title {change.title!r}" if change.title != (row["comicinfo_title"] or "") else "",
        f", renamed {target}" if target != row["library_path"] else "", _cover_text(change.cover),
    )  # fmt: skip
    return 1


def _cover_text(cover: CoverChange | None) -> str:
    return (
        "" if cover is None else f", insert volume {cover[1]}'s cover" if cover[0] == "insert" else ", drop its cover"
    )


def _target(row: db.Row, volume: float | None, title: str) -> str:
    """Return the stored path the rewritten file takes.

    A pipeline file is named for its new volume and title; a bulk file keeps its name.
    """
    if row["origin"] != "pipeline":
        return row["library_path"]
    return names.renamed(row["library_path"], float(row["comicinfo_number"]), title, volume)


# --- the rewrite chapter's stages


def comicinfo_run(ctx: workflow.Context, chapter: db.Row) -> workflow.Done | workflow.NeedsHuman:
    """Copy the library file to staging with a new ComicInfo.xml; every other member copied byte for byte.

    The new ComicInfo.xml holds the series-level fields now, the new volume, the old file's own fields and pages.
    """
    conn = ctx.conn
    series = db.one_row(conn, "SELECT * FROM series WHERE id = %s", (chapter["series_id"],))
    file = db.one_row(conn, "SELECT * FROM published_file WHERE id = %s", (chapter["published_file_id"],))
    # the cover changed at convert
    converted: rewrite_covers.RewriteResult | None = (
        None if chapter["convert_result"] is None else rewrite_covers.read_result(chapter["convert_result"])
    )
    source = config.to_local(ctx.cfg, file["library_path"])  # unchanged until finish: a rerun reads the same
    with zipfile.ZipFile(source) as z:
        old = archive.read_comicinfo_zip(z)
        if old is None:
            return workflow.NeedsHuman(f"{source} holds no ComicInfo.xml")
        non_cover = (
            sum(1 for n in archive.archive_pages(z.namelist()) if not rewrite_covers.is_cover(n)) if converted else 0
        )
    try:
        fields = file_fields(ctx, series, old, chapter["comicinfo_volume"])
    except volumes.VolumeError as e:
        return workflow.NeedsHuman(str(e))
    if (chapter["comicinfo_title"] or "") != (file["comicinfo_title"] or ""):  # a hand edit, or its removal
        fields["Title"] = chapter["comicinfo_title"] or f"Chapter {names.fmt_num(float(file['comicinfo_number']))}"
    pages = comicinfo.read_pages(old)
    if converted:
        pages = rewrite_covers.shift_pages(pages, converted)
        fields["PageCount"] = non_cover + (1 if converted["inserted_index"] is not None else 0)
    xml = comicinfo.build(fields, pages)
    workflow.holds_claim(ctx, chapter)
    if converted:  # convert's staged file: append ComicInfo.xml (or replace if one is already present)
        staged = config.to_local(ctx.cfg, chapter["staged_path"])
        size = archive.append_member(staged, archive.COMICINFO, xml)
    else:
        staged = config.abs_path(ctx.cfg["paths"]["staging"]) / convert.staged_name(conn, chapter)
        size = copy_replacing(source, staged, xml)

    def record(c: db.Connection) -> None:
        c.execute(
            "UPDATE chapter SET staged_path = %s, staged_size = %s WHERE id = %s",
            (config.to_stored(ctx.cfg, staged), size, chapter["id"]),
        )

    return workflow.Done(record)


def file_fields(ctx: workflow.Context, series: db.Row, old: bytes, volume: str | None) -> dict[str, str | int | None]:
    """Return the ComicInfo.xml fields of a published file rewritten from its old ComicInfo.xml (old).

    The series-level fields now, the old file's own fields, its links after the series' links, the series' name and
    localized name, and volume. VolumeError from the series' override file.
    """
    own = comicinfo.valid_fields(old)
    kept = {k: v for k, v in own.items() if k not in SERIES_LEVEL}
    elements = comicinfo_stage.series_fields(ctx, series, None, None, own)
    old_links = (own.get("Web") or "").split()
    links = (elements["Web"] or "").split()
    fields: dict[str, str | int | None] = {**elements, **kept}
    fields["Web"] = " ".join([*links, *(u for u in old_links if u not in links)])
    fields["Series"] = series["comicinfo_series"]
    if series["localized_name"]:
        fields["LocalizedSeries"] = series["localized_name"]
    fields.pop("Volume", None)
    if volume is not None:
        fields["Volume"] = volume
    return fields


COVER_REFRESH_MAX_WAIT = timedelta(hours=1)
COVER_REFRESH_PREFIX = "rewrite.cover_refresh_deferred."


def page_count(cbz: Path) -> int:
    """How many pages a CBZ holds (its member list only)."""
    return _archive_pages_info(cbz, hash_cover=False)[0]


def _archive_pages_info(cbz: Path, *, hash_cover: bool, allow_unreadable: bool = False) -> tuple[int, int, str | None]:
    """Return (page count, non-cover page count, Kavita cover member sha1 or None) in 1 ZipFile open."""
    with zipfile.ZipFile(cbz) as z:
        pages = archive.archive_pages(z.namelist())
        non_cover = sum(1 for n in pages if not rewrite_covers.is_cover(n))
        if not hash_cover or not pages:
            return len(pages), non_cover, None
        target = next((n for n in pages if archive.is_cover_name(n)), pages[0])
        try:
            digest = archive.sha1(z.read(target))
        except archive.UNREADABLE:
            if allow_unreadable:
                return len(pages), non_cover, None
            raise
        return len(pages), non_cover, digest


def _keep_copy_download(cfg: config.Config, file: db.Row, chapter: db.Row) -> str | None:
    """Keep a copy's download in retention; touch and unlink in place when a rebuild link shares the original inode."""
    dl_stored = chapter["download_path"]
    dl = config.to_local(cfg, dl_stored)
    orig_stored = file["original"]
    if (
        cfg["export"]["retention_days"] > 0
        and file["origin"] != "library"
        and orig_stored is not None
        and not workflow.unusable_here(orig_stored)
        and workflow.is_linked(chapter)
    ):
        orig = config.to_local(cfg, orig_stored)
        if errors.exists(orig) and (not errors.exists(dl) or dl.samefile(orig)):
            os.utime(orig)
            dl.unlink(missing_ok=True)
            return str(orig_stored)
    kept = retention.kept(cfg, dl, chapter["content_digest"])
    return None if kept is None else config.to_stored(cfg, kept)


def copy_replacing(
    source: Path,
    dest: Path,
    xml: bytes | None,
    *,
    omit: Collection[str] = (),
    replace: Mapping[str, bytes] | None = None,
) -> int:
    """Write dest: source's members in order, with ComicInfo.xml replaced by `xml` (or omitted when None).

    Strips any non-junk ComicInfo.xml at any depth. The members named in `omit` are left out (a page removal's or strip
    cut's omitted members); the members named in `replace` are written in place under their own names with the given
    bytes (a strip cut's rebuilt boundary slices). Every other member's bytes are copied unchanged, checked by CRC
    against the source. Returns dest's size.
    """
    replaced = dict(replace) if replace else {}
    overlap = set(replaced) & set(omit)
    if overlap:
        msg = f"members both omitted and replaced: {sorted(overlap)}"
        raise ValueError(msg)
    if any(archive.same_member(k, archive.COMICINFO) for k in replaced):
        msg = f"replace must not name {archive.COMICINFO}"
        raise ValueError(msg)
    with zipfile.ZipFile(source) as z:
        members: list[tuple[str, bytes, int | None]] = []
        seen: set[str] = set()
        for i in z.infolist():
            if archive.same_member(i.filename, archive.COMICINFO) or i.filename in omit:
                continue
            if i.filename in replaced:
                seen.add(i.filename)
                members.append((i.filename, replaced[i.filename], None))
            else:
                members.append((i.filename, z.read(i), i.CRC))
    missing = set(replaced) - seen
    if missing:
        msg = f"{source}: replace member(s) not found: {sorted(missing)}"
        raise ValueError(msg)
    out = [(n, d) for n, d, _ in members]
    if xml is not None:
        out.append((archive.COMICINFO, xml))
    size = archive.write(dest, out)
    try:
        archive.verify_crcs(
            dest,
            ((n, crc) for n, _, crc in members if crc is not None),
            f"{dest}: a copied member's CRC differs from {source}'s",
        )
    except RuntimeError:
        dest.unlink()
        raise
    return size


def _assert_target_free(conn: db.Connection, series_id: int, library_path: str, file_id: int, target: Path) -> None:
    clash = publish.path_clash(conn, series_id, library_path, file_id)
    if clash == "library":
        msg = f"{target} is already in the library"
        raise RuntimeError(msg)
    if clash == "queued":
        msg = f"{target} is queued for another file"
        raise RuntimeError(msg)


class _PublishPages(NamedTuple):
    read: int
    old_pages: int
    new_pages: int
    old_cover: str | None
    new_cover: str | None


def _publish_pages(
    paths: tuple[Path, Path],
    files: Sequence[kavita_client.SeriesFile],
    converted: rewrite_covers.RewriteResult | None,
    *,
    joined: bool,
    copy: bool,
) -> _PublishPages:
    old, staged = paths
    if joined:
        read, old_pages = _read_pages(files)
        new_pages, _, _ = _archive_pages_info(staged, hash_cover=False)
        return _PublishPages(read, old_pages, new_pages, None, None)
    read = files[0]["pages_read"]
    old_pages, old_non_cover, old_cover = _archive_pages_info(old, hash_cover=copy, allow_unreadable=True)
    if copy:
        new_pages, _, new_cover = _archive_pages_info(staged, hash_cover=True)
        return _PublishPages(read, old_pages, new_pages, old_cover, new_cover)
    new_pages = (
        old_non_cover + (1 if converted["inserted_index"] is not None else 0) if converted is not None else old_pages
    )
    return _PublishPages(read, old_pages, new_pages, old_cover, None)


def kavita_listed_files(
    ctx: workflow.Context,
    kavita_series_id: int,
    stored_paths: Sequence[str],
) -> list[kavita_client.SeriesFile]:
    """Return Kavita's file entries for `stored_paths`, raising `RuntimeError` if any is missing."""
    listed = {f["path"]: f for f in ctx.kavita.series_files(kavita_series_id)}
    seen = [listed.get(config.to_local(ctx.cfg, p)) for p in stored_paths]
    if any(s is None for s in seen):
        missing = ", ".join(p for p, s in zip(stored_paths, seen, strict=True) if s is None)
        msg = f"Kavita does not list {missing} in series {kavita_series_id}"
        raise RuntimeError(msg)
    return [s for s in seen if s is not None]


def publish_run(ctx: workflow.Context, chapter: db.Row) -> workflow.Done | workflow.NeedsHuman:
    """Queue the rewrite, or a better copy's replacement, on its file's row with the API key's user's progress.

    The chapter is then done (SPEC "Retroactive updates"). A copy also queues its values (publish.row_values), puts its
    download aside the retention way and is recorded as a handled chapter `published`. A join (SPEC "Split chapters")
    queues its other files and the progress of the run: the pages of the parts read in full from the first, plus those
    read in the first part not read in full, over the run's pages. A publish run again finds its rewrite queued or
    finished and is done.
    """
    conn = ctx.conn
    file = db.one_row(conn, "SELECT * FROM published_file WHERE id = %s", (chapter["published_file_id"],))
    if (file["pending_path"] == chapter["library_path"] and file["pending_staged"] == chapter["staged_path"]) or file[
        "indexed_since"
    ] is not None:
        return workflow.Done()  # queued, or finished, by an earlier run of this stage
    series = db.one_row(conn, "SELECT * FROM series WHERE id = %s", (chapter["series_id"],))
    old = config.to_local(ctx.cfg, file["library_path"])
    joined = list(chapter["join_parts"] or [])
    paths = [file["library_path"], *(_path_of(conn, i) for i in joined)]
    files = kavita_listed_files(ctx, series["kavita_series_id"], paths)
    staged = config.to_local(ctx.cfg, chapter["staged_path"])
    target = config.to_local(ctx.cfg, chapter["library_path"])
    publish.require_staged_file(staged, chapter["staged_size"])
    copy = chapter["kind"] == "download"  # a better copy (SPEC "Library copies")
    converted: rewrite_covers.RewriteResult | None = (
        None if copy or chapter["convert_result"] is None else rewrite_covers.read_result(chapter["convert_result"])
    )
    clash = publish.path_clash(conn, file["series_id"], chapter["library_path"], file["id"])
    if clash == "library" or (target != old and errors.exists(target)):
        return workflow.NeedsHuman(f"{target} is already in the library; a library file is never overwritten")
    if clash == "queued":
        return workflow.NeedsHuman(f"{target} is queued for another file; a library file is never overwritten")
    pg = _publish_pages((old, staged), files, converted, joined=bool(joined), copy=copy)
    read, old_pages, new_pages, old_cover, new_cover = pg
    if joined:
        cover, shift, pending_copy = None, 0, None
    elif copy:
        values = publish.row_values(conn, chapter)
        cover, shift = values["cover_state"], copy_shift(read, old_pages, new_pages)
        # a conversion or rebuild is the file's own copy again: it leaves the row's `replaced` and `take_chapter`
        replaced: dict[str, object] = {}
        if not workflow.is_linked(chapter):
            replaced["replaced"] = True
            if file["take_chapter"] is not None and file["take_chapter"] == chapter["suwayomi_chapter_id"]:
                replaced["take_chapter"] = None
        workflow.holds_claim(ctx, chapter)
        original = _keep_copy_download(ctx.cfg, file, chapter)
        pending_copy = json.dumps(
            {"values": {**values, **replaced}, "digest": chapter["content_digest"], "original": original}
        )
    else:
        cover, shift = converted["cover_state"] if converted else None, new_pages - old_pages
        pending_copy = None

    def record(c: db.Connection) -> None:
        _assert_target_free(c, file["series_id"], chapter["library_path"], file["id"], target)
        now = cover and rewrite_covers.current_state(c, chapter["id"], chapter["series_id"], cover)
        cover_changed = old_cover is None or new_cover is None or old_cover != new_cover
        carry_cover = (
            (cover_changed or now != file["cover_state"])
            if copy
            else (bool(converted) and converted["cover_state"] != file["cover_state"])
        )
        queue_pending(
            c,
            file["id"],
            Pending(
                path=chapter["library_path"],
                staged=chapter["staged_path"],
                size=chapter["staged_size"],
                volume=chapter["comicinfo_volume"],
                volume_source=chapter["naming_volume_source"],
                cover=now,
                pages_read=read,
                old_pages=files[0]["pages"] if not joined else old_pages,
                new_pages=new_pages,
                page_shift=shift,
                kavita_modified=max((f["modified"] for f in files), key=datetime.fromisoformat),
                carry_cover=carry_cover,
                copy=pending_copy,
                title=chapter["comicinfo_title"],
                unedited=_json(_unedited(chapter, file)),
                parts=joined or None,
            ),
        )
        if copy:
            handled.record(c, chapter["series_id"], chapter["identity"], "published", chapter["content_digest"])

    return workflow.Done(record)


@dataclass(frozen=True)
class Pending:
    """The pending_* and carry_* columns written onto a published_file row when queuing a rewrite or restore."""

    path: str
    staged: str
    size: int
    volume: str | None
    volume_source: str | None
    cover: str | None
    pages_read: int
    old_pages: int
    new_pages: int
    page_shift: int
    kavita_modified: str
    carry_cover: bool
    copy: str | None
    title: str | None
    unedited: str | None
    parts: list[int] | None = None
    removed: list[int] | None = None
    junk: float | None = None


def queue_pending(conn: db.Connection, file_id: int, pending: Pending) -> None:
    """Queue a rewrite, better copy, join, restore, page removal or strip cut on `file_id`; in caller's transaction."""
    db.require_transaction(conn, "queue_pending")
    db.one_row(
        conn,
        """UPDATE published_file SET pending_path = %s, pending_staged = %s, pending_size = %s,
            pending_volume = %s, pending_volume_source = %s, pending_cover = %s, pending_step = 0,
            pending_attempts = 0, carry_pages_read = %s, carry_old_pages = %s, carry_new_pages = %s,
            carry_page_shift = %s, carry_kavita_modified = %s, carry_cover = %s, pending_copy = %s,
            pending_title = %s, pending_unedited = %s, pending_parts = %s, pending_removed = %s, pending_junk = %s
        WHERE id = %s AND pending_path IS NULL RETURNING id""",
        (
            pending.path,
            pending.staged,
            pending.size,
            pending.volume,
            pending.volume_source,
            pending.cover,
            pending.pages_read,
            pending.old_pages,
            pending.new_pages,
            pending.page_shift,
            pending.kavita_modified,
            pending.carry_cover,
            pending.copy,
            pending.title,
            pending.unedited,
            pending.parts,
            pending.removed,
            pending.junk,
            file_id,
        ),
    )


def _path_of(conn: db.Connection, file_id: int) -> str:
    return db.one_row(conn, "SELECT library_path FROM published_file WHERE id = %s", (file_id,))[0]


def _read_pages(files: Sequence[kavita_client.SeriesFile]) -> tuple[int, int]:
    """Return (pages read, pages) of a run's files in order.

    Pages read: the parts read in full from the first, plus the pages read in the first part not read in full.
    """
    read = 0
    for f in files:
        if f["pages_read"] < f["pages"]:
            read += f["pages_read"]
            break
        read += f["pages"]
    return read, sum(f["pages"] for f in files)


def _unedited(chapter: db.Row, file: db.Row) -> object:
    """Return the hand-edit record the file keeps.

    A copy and a join onto a joined file keep the file's; a first join has none (the joined chapter has no edit of
    its own); a rewrite's is its chapter's.
    """
    if chapter["kind"] == "download" or (chapter["join_parts"] and file["joined_parts"]):
        return file["unedited"]
    return None if chapter["join_parts"] else chapter["naming_unedited"]


def _json(value: object) -> str | None:
    return None if value is None else json.dumps(value)


# --- finishing queued rewrites


def copy_shift(read: int, old_pages: int, new_pages: int) -> int:
    """Return the page shift a better copy's progress takes.

    The pages read scaled to its page count, as a shift from the read page (the restore clamps it).
    """
    return round(read * new_pages / old_pages) - read if old_pages else 0


def finish_all(ctx: workflow.Context) -> set[int]:
    """Finish every queued rewrite that has failed fewer than workflow.attempt_limit times.

    A row whose act fails records its error and 1 attempt and resumes at its next step on the next run; the others go
    on (a share error ends the run). At the limit it waits for `rewrite retry` (or, before its rename, `rewrite drop`).
    Returns the published_file ids finished in this run.
    """
    rows = ctx.conn.execute(
        sql.SQL("""SELECT p.* FROM published_file p JOIN series s ON s.id = p.series_id
        WHERE p.pending_path IS NOT NULL AND p.pending_attempts < %(limit)s AND {scope} ORDER BY p.id""").format(
            scope=workflow.SCOPE
        ),
        {**workflow.scope_params(ctx.cfg), "limit": ctx.cfg["workflow"]["attempt_limit"]},
    ).fetchall()
    finished: set[int] = set()
    for row in rows:
        ctx.beat()
        try:
            with workflow.share_errors():
                finish(ctx, row)
        except workflow.Unreachable:
            raise
        except Exception as e:  # noqa: BLE001  # this row's problem: recorded on its row as 1 attempt; the run goes on
            with db.transaction(ctx.conn):
                ctx.conn.execute(
                    """UPDATE published_file SET pending_error = %s, pending_attempts = pending_attempts + 1
                    WHERE id = %s""",
                    (f"{type(e).__name__}: {e}", row["id"]),
                )
            log.warning("%s: rewrite of %s failed: %s", ctx.part, row["library_path"], e)
        else:
            finished.add(int(row["id"]))
    return finished


def _place_staged(staged: Path, target: Path, old: Path) -> None:
    if target == old:
        staged.replace(target)
        archive.fsync_dir(target.parent)
        return
    try:
        archive.place_new(staged, target)
    except FileExistsError as e:
        msg = f"{target} is already in the library; a library file is never overwritten"
        raise FileExistsError(msg) from e


def finish(ctx: workflow.Context, row: db.Row) -> None:
    """Do the file acts of 1 queued rewrite, each recorded on the row once done (pending_step).

    So a retry starts at the next: 1 the staged file's time set to now; 2 the old file hard-linked into retention
    (pending_previous names the link); 3 the staged file placed at the target (hard-linked for a rename, replaced for
    a same-name rewrite); 4 a renamed file's old name removed;
    5 the row takes the new path, size and volume (a better copy's original and previous too).

    A restore's staged file is a hard link to the previous version, made here while it is missing before the rename
    (_restore_renamed tells a crash after the rename apart).
    """
    cfg, conn = ctx.cfg, ctx.conn
    staged = config.to_local(cfg, row["pending_staged"])
    target = config.to_local(cfg, row["pending_path"])
    old = config.to_local(cfg, row["library_path"])
    step = row["pending_step"]
    if step < STEP_RENAMED and not errors.exists(staged):
        resumed = _staged_gone(ctx, row, step)
        if resumed is None:
            return
        step = resumed
    if step < STEP_DATED:
        os.utime(staged)  # the rename keeps it: Kavita skips a file it judges unchanged by its date
        step = record_step(conn, row["id"], STEP_DATED)
    if step < STEP_RETAINED:
        kept = retention.put_library(cfg, old)
        with db.transaction(conn):  # a crash before the step's record makes another link, and records that one
            conn.execute(
                "UPDATE published_file SET pending_previous = %s WHERE id = %s",
                (None if kept is None else config.to_stored(cfg, kept), row["id"]),
            )
        step = record_step(conn, row["id"], STEP_RETAINED)
    if step < STEP_RENAMED:
        _place_staged(staged, target, old)
        step = record_step(conn, row["id"], STEP_RENAMED)
    if step < STEP_OLD_REMOVED:
        if target != old and errors.exists(old):
            old.unlink()
            archive.fsync_dir(old.parent)
        step = record_step(conn, row["id"], STEP_OLD_REMOVED)
    if row["pending_parts"] and step < STEP_PARTS_REMOVED:
        _remove_parts(cfg, conn, row["pending_parts"])
        step = record_step(conn, row["id"], STEP_PARTS_REMOVED)
    _settle(conn, row)
    log.info("%s: rewrote %s as %s", ctx.part, row["library_path"], row["pending_path"])


def _remove_parts(cfg: config.Config, conn: db.Connection, members: Sequence[int]) -> None:
    """Put a join's other files in retention and remove them; each act repeated safely (a file already gone skipped)."""
    for member in members:
        path = config.to_local(cfg, _path_of(conn, member))
        if errors.exists(path):
            retention.put_library(cfg, path)
            path.unlink()
            archive.fsync_dir(path.parent)


def _staged_gone(ctx: workflow.Context, row: db.Row, step: int) -> int | None:
    """Go on with a queued rewrite whose staged file is missing before its rename; return its step, None once dropped.

    Renamed in before a crash recorded it: STEP_RENAMED is recorded. A restore not renamed in makes its staged link
    (again); a better copy or conversion raises FileNotFoundError (recorded on the row without silently dropping its
    handled record); a metadata or cover rewrite or a page removal not renamed in is given up.
    """
    cfg, conn = ctx.cfg, ctx.conn
    staged = config.to_local(cfg, row["pending_staged"])
    target = config.to_local(cfg, row["pending_path"])
    old = config.to_local(cfg, row["library_path"])
    if is_restore(row):
        if step >= STEP_RETAINED and _restore_renamed(cfg, row, target, old):
            return record_step(conn, row["id"], STEP_RENAMED)
        _link_previous(cfg, row["pending_copy"]["previous"], staged)
        return step
    # a removal or rework keeps its name and may hold no ComicInfo Volume the row names: told apart by inode
    renamed = _restore_renamed if (row["pending_removed"] is not None or is_rework_copy(row)) else _renamed
    if step >= STEP_RETAINED and renamed(cfg, row, target, old):
        return record_step(conn, row["id"], STEP_RENAMED)
    if row["pending_copy"] is not None:
        msg = f"staged file {row['pending_staged']} is gone"
        raise FileNotFoundError(msg)
    _clear(conn, row["id"])
    log.warning("%s: rewrite of %s dropped: its staged file is gone", ctx.part, row["library_path"])
    return None


def _renamed(cfg: config.Config, row: db.Row, target: Path, old: Path) -> bool:
    """Return whether a queued rewrite whose staged file is gone was renamed over its target before a crash recorded it.

    It was when a new name holds a file of the queued size, or the same name holds the rewritten file (is_new) and is
    not still the hard-linked previous version (pending_previous).
    """
    if target != old:
        return errors.exists(target) and target.stat().st_size == row["pending_size"]
    if row["pending_previous"] is not None:
        kept = config.to_local(cfg, row["pending_previous"])
        if errors.exists(kept) and errors.exists(target) and target.samefile(kept):
            return False
    return is_new(target, row)


def _restore_renamed(cfg: config.Config, row: db.Row, target: Path, old: Path) -> bool:
    """Return whether a restore whose staged link is gone after its retention act was renamed over its target.

    A new name: when it holds a file of the queued size, as for any rewrite (_renamed). The same name: when the target
    is not the file the retention act linked (pending_previous: compared by inode, no file read) and has the queued
    size; RuntimeError when that link is unknown or gone: a person must look.
    """
    if target != old:
        return _renamed(cfg, row, target, old)
    if not errors.exists(target):
        return False
    kept = None if row["pending_previous"] is None else config.to_local(cfg, row["pending_previous"])
    if kept is None or not errors.exists(kept):
        msg = f"cannot tell whether the rename ran: check {target} by hand"
        raise RuntimeError(msg)
    return not target.samefile(kept) and target.stat().st_size == row["pending_size"]


def _link_previous(cfg: config.Config, previous: str, staged: Path) -> None:
    """Make a restore's staged file: a hard link to the previous version. RuntimeError when it is gone."""
    source = config.to_local(cfg, previous)
    if not errors.exists(source):
        msg = f"its previous version {previous} is gone"
        raise RuntimeError(msg)
    os.link(source, staged)


def _version(conn: db.Connection, file_id: int) -> dict[str, object]:
    """Return a published file's VERSION values as stored now."""
    file = db.one_row(conn, "SELECT * FROM published_file WHERE id = %s", (file_id,))
    return {c: file[c] for c in VERSION}


def _record_previous(conn: db.Connection, file: db.Row, before: dict[str, object]) -> None:
    """Record previous_values once a replace has written the row: its previous, the replaced version, COMPARED now."""
    values = {"previous": file["previous"], "before": before, "after": compared(file)}
    conn.execute("UPDATE published_file SET previous_values = %s WHERE id = %s", (json.dumps(values), file["id"]))


def _settle(conn: db.Connection, row: db.Row) -> None:
    """Do finish's last act: the row takes the new path, size, volume, title and cover (a better copy's values too).

    Its pending fields are cleared; the series is due a scan. A join's row then becomes chapter N (_joined); a better
    copy's holds no parts, and records its original and the old file's retention link as its previous version, with
    that version's row (previous_values; SPEC "Retroactive updates"). A page removal or strip cut is a replace too: its
    previous version and row are recorded, its pages_out loses any omitted members, its junk grows by pending_junk when
    set (decided units from --decide), and the rest of the row stays. A restore settles apart (_settle_restore).
    """
    if is_restore(row):
        _settle_restore(conn, row)
        return
    with db.transaction(conn):
        replace = bool(row["pending_copy"]) or row["pending_removed"] is not None
        before = _version(conn, row["id"]) if replace else None
        if row["pending_parts"]:
            _joined(conn, row)
        extra_sets: sql.Composable = sql.SQL("")
        extra_params: list[object] = []
        if is_rework_copy(row):  # rework: junk_dossier, junk, pages_out, optional reshaped, and junk_chapter = NULL
            values = row["pending_copy"]["values"]
            extra_sets = sql.SQL(", junk_dossier = %s, junk = %s, pages_out = %s, junk_chapter = NULL")
            extra_params = [values["junk_dossier"], values["junk"], values["pages_out"]]
            if "reshaped" in values:
                extra_sets += sql.SQL(", reshaped = %s")
                extra_params.append(values["reshaped"])
        elif row["pending_copy"]:  # a better copy: the row describes it now (SPEC "Retroactive updates")
            skip = ("size", "cover_state", "comicinfo_volume", "volume_source", "comicinfo_title")
            values = {k: v for k, v in row["pending_copy"]["values"].items() if k not in skip}
            # Its original always: a stored pending_copy may carry none, and the replaced file's is not this copy's.
            values["original"] = row["pending_copy"].get("original")
            # A stored pending_copy may carry junk_chapter and lack junk_dossier: both are set in the 1 dict.
            values["junk_chapter"] = None
            values.setdefault("junk_dossier", None)
            extra_sets = sql.SQL(", joined_parts = NULL, ") + sql.SQL(", ").join(
                sql.SQL("{} = %s").format(sql.Identifier(c)) for c in values
            )
            extra_params = list(values.values())
        elif row["pending_removed"] is not None:  # a page removal or strip cut: fewer pages; --decide adds to junk
            extra_sets = sql.SQL(", pages_out = pages_out - %s")
            extra_params = [len(row["pending_removed"])]
            if row["pending_junk"]:
                extra_sets += sql.SQL(", junk = junk + %s")
                extra_params.append(row["pending_junk"])
        updated = db.one_row(
            conn,
            sql.SQL("""UPDATE published_file SET library_path = pending_path, size = pending_size,
                comicinfo_volume = pending_volume, volume_source = pending_volume_source,
                comicinfo_title = pending_title, unedited = pending_unedited,
                cover_state = coalesce(pending_cover, cover_state),
                previous = CASE WHEN pending_copy IS NOT NULL OR pending_removed IS NOT NULL THEN pending_previous
                    ELSE previous END,
                {}, pending_error = NULL, pending_attempts = 0,
                indexed_since = %s, wait_charges = 0{}
            WHERE id = %s RETURNING *""").format(_set_null(PENDING), extra_sets),
            (db.now(conn), *extra_params, row["id"]),
        )
        if before is not None:
            _record_previous(conn, updated, before)
        conn.execute("UPDATE series SET scan_due = 1 WHERE id = %s", (row["series_id"],))


def _settle_restore(conn: db.Connection, row: db.Row) -> None:
    """Do a restore's last act: the row takes the restored version's values (SPEC "Retroactive updates").

    In 1 transaction: its VERSION values as stored, NULL and JSON included, but its path and size, the queued ones,
    and its cover, the queued one (a stale:V a cover refresh set meanwhile kept); the version it undoes becomes its
    previous version. Its pending fields and error, and its chosen copy (take_chapter), are cleared; the series is
    due a scan.
    """
    with db.transaction(conn):
        undone = _version(conn, row["id"])
        # a stored version may lack junk_chapter, junk_dossier and replaced
        values = {"junk_chapter": None, "junk_dossier": None, "replaced": False} | row["pending_copy"]["values"]
        kept = [c for c in VERSION if c not in ("library_path", "size", "cover_state", "unedited")]
        updated = db.one_row(
            conn,
            sql.SQL("""UPDATE published_file SET {kept}, unedited = %s, library_path = pending_path,
                size = pending_size, cover_state = pending_cover, previous = pending_previous,
                {pending}, pending_error = NULL, pending_attempts = 0, wait_charges = 0, indexed_since = %s,
                take_chapter = NULL
            WHERE id = %s RETURNING *""").format(
                kept=sql.SQL(", ").join(sql.SQL("{} = %s").format(sql.Identifier(c)) for c in kept),
                pending=_set_null(PENDING),
            ),
            (*(values[c] for c in kept), _json(values["unedited"]), db.now(conn), row["id"]),
        )
        _record_previous(conn, updated, undone)
        conn.execute("UPDATE series SET scan_due = 1 WHERE id = %s", (row["series_id"],))


def _number(file: db.Row) -> tuple[int, str]:
    """Return (N, decimal part) of a published file's number, from its identity."""
    number = names.number_key(names.read_identity(file["identity"])[3])
    if number is None:
        msg = f"published file {file['id']} has no number"
        raise ValueError(msg)
    return number


def _joined(conn: db.Connection, row: db.Row) -> None:
    """Make a join's first file chapter N, inside _settle's transaction.

    Its identity and number N; page count, reshaped count, junk, strip length and page hashes the files' sums (none
    when a file has none), its median width the smallest, its bits per pixel the page-weighted mean; replaced when
    a file is; the parts it holds; no original and no junk chapter (its pages come from several downloads). The
    chapters naming the other files name it; their rows go.
    """
    ids = [row["id"], *row["pending_parts"]]
    files = conn.execute("SELECT * FROM published_file WHERE id = ANY(%s)", (ids,)).fetchall()
    first = next(f for f in files if f["id"] == row["id"])
    whole = _number(first)[0]
    top = max(int(_number(f)[1]) for f in files if f["id"] != row["id"])  # the other files are parts N.j
    conn.execute(
        """UPDATE published_file f SET identity = %(identity)s, comicinfo_number = %(whole)s, joined_parts = %(top)s,
            pages_in = s.pages_in, reshaped = s.reshaped, junk = s.junk, strip_length = s.strip_length,
            median_page_width = s.width, replaced = s.replaced,
            page_phashes = s.phashes, bpp = s.bpp, pages_out = NULL, original = NULL,
            junk_dossier = NULL, junk_chapter = NULL
        FROM (SELECT
                bool_or(replaced) AS replaced,
                CASE WHEN bool_and(pages_in IS NOT NULL) THEN sum(pages_in) END AS pages_in,
                CASE WHEN bool_and(reshaped IS NOT NULL) THEN sum(reshaped) END AS reshaped,
                CASE WHEN bool_and(junk IS NOT NULL) THEN sum(junk) END AS junk,
                CASE WHEN bool_and(strip_length IS NOT NULL) THEN sum(strip_length) END AS strip_length,
                CASE WHEN bool_and(median_page_width IS NOT NULL) THEN min(median_page_width) END AS width,
                CASE WHEN bool_and(page_phashes IS NOT NULL) THEN (
                    SELECT jsonb_agg(h ORDER BY o.ord, h.n)::text
                    FROM unnest(%(ids)s::bigint[]) WITH ORDINALITY o(id, ord)
                    JOIN published_file g ON g.id = o.id,
                    jsonb_array_elements_text(g.page_phashes::jsonb) WITH ORDINALITY h(h, n)) END AS phashes,
                CASE WHEN bool_and(bpp IS NOT NULL AND pages_in IS NOT NULL)
                    THEN sum(bpp * pages_in) / nullif(sum(pages_in), 0) END AS bpp
            FROM published_file WHERE id = ANY(%(ids)s)) s
        WHERE f.id = %(first)s""",
        {
            "identity": names.renumbered(first["identity"], str(whole)),
            "whole": str(whole),
            "top": top,
            "ids": ids,
            "first": row["id"],
        },
    )
    conn.execute("DELETE FROM offer WHERE published_file_id = %s", (row["id"],))
    conn.execute(
        "UPDATE chapter SET published_file_id = %s WHERE published_file_id = ANY(%s)", (row["id"], row["pending_parts"])
    )
    conn.execute("DELETE FROM published_file WHERE id = ANY(%s)", (row["pending_parts"],))


def is_new(path: Path, row: db.Row) -> bool:
    """Return whether a same-name target already holds the rewritten file (a crash after the rename).

    It does when its size and its ComicInfo Volume are the queued ones, and its Title too when the rewrite changes it.
    """
    if not errors.exists(path) or path.stat().st_size != row["pending_size"]:
        return False
    xml = archive.read_comicinfo(path)
    if xml is None:
        return False
    fields = comicinfo.read_all(xml)
    if (row["pending_title"] or "") != (row["comicinfo_title"] or ""):
        want = row["pending_title"] or f"Chapter {names.fmt_num(float(row['comicinfo_number']))}"
        if fields.get("Title") != want:
            return False
    return (fields.get("Volume") or None) == row["pending_volume"]


def record_step(conn: db.Connection, file_id: int, step: int) -> int:
    """Record finish's act `step` done on the file (`pending_step`) and return it."""
    with db.transaction(conn):
        conn.execute("UPDATE published_file SET pending_step = %s WHERE id = %s", (step, file_id))
    return step


def _give_up_copy(conn: db.Connection, row: db.Row) -> None:
    """Give up a better copy's queued replacement (`rewrite drop`).

    The copy's handled record says dropped, not published; its download stays in retention. Inside the caller's
    transaction. A restore made no handled record: nothing to give up.
    """
    if row["pending_copy"] is None or is_restore(row) or is_rework_copy(row):
        return
    values = row["pending_copy"]["values"]
    conn.execute(
        """UPDATE handled_chapter SET outcome = 'dropped' WHERE id = (
            SELECT id FROM handled_chapter WHERE series_id = %s AND identity = %s AND content_digest IS NOT DISTINCT
                FROM %s AND outcome = 'published' ORDER BY id DESC LIMIT 1)""",
        (values["series_id"], values["identity"], row["pending_copy"]["digest"]),
    )


def _clear(conn: db.Connection, file_id: int) -> None:
    with db.transaction(conn):
        _give_up_copy(conn, db.one_row(conn, "SELECT * FROM published_file WHERE id = %s", (file_id,)))
        conn.execute(
            sql.SQL("""UPDATE published_file SET {}, pending_error = NULL,
                pending_attempts = 0 WHERE id = %s""").format(_set_null((*PENDING, *CARRY))),
            (file_id,),
        )


def drop(conn: db.Connection, file_id: int, limit: int) -> db.Row:
    """`rewrite drop FILE_ID`: clear a stuck rewrite, with its progress carry.

    Stuck: its attempts at workflow.attempt_limit, or its progress wait failed. The caller removes the staged file it
    names; the next comparison of its series starts again. A failed wait keeps its cover refresh due (carry_cover): the
    file stays busy until refresh_covers runs. workflow.Refused otherwise: a rewrite export is still working on, or one
    past its rename (`rewrite retry` finishes it).
    """
    with db.transaction(conn):
        row = conn.execute("SELECT * FROM published_file WHERE id = %s", (file_id,)).fetchone()
        if row is None or not (
            (row["pending_path"] is not None and row["pending_attempts"] >= limit)
            or (row["indexed_since"] is not None and row["pending_error"] is not None)
        ):
            msg = f"published file {file_id} has no stuck rewrite"
            raise workflow.Refused(msg)
        if past_rename(row["pending_path"], row["pending_step"]):
            msg = f"published file {file_id}'s rewrite has renamed its file in: rewrite retry {file_id} finishes it"
            raise workflow.Refused(msg)
        _give_up_copy(conn, row)
        conn.execute(
            sql.SQL("""UPDATE published_file SET {},
                pending_error = NULL, pending_attempts = 0, indexed_since = NULL, wait_charges = 0
                WHERE id = %s""").format(_set_null((*PENDING, *(CARRY if row["pending_path"] else PROGRESS)))),
            (file_id,),
        )
    return row


def retry(conn: db.Connection, file_id: int) -> db.Row:
    """`rewrite retry FILE_ID`: a failed rewrite tries again from its next step, or its progress wait starts again.

    workflow.Refused when the row holds no error.
    """
    with db.transaction(conn):
        row = conn.execute("SELECT * FROM published_file WHERE id = %s", (file_id,)).fetchone()
        if row is None or row["pending_error"] is None:
            msg = f"published file {file_id} has no failed rewrite"
            raise workflow.Refused(msg)
        conn.execute(
            """UPDATE published_file SET pending_error = NULL, pending_attempts = 0, wait_charges = 0,
                indexed_since = CASE WHEN indexed_since IS NULL THEN NULL ELSE %s END WHERE id = %s""",
            (db.now(conn), file_id),
        )
    return row


# --- the progress restore


def restore_all(ctx: workflow.Context, *, skip: Collection[int] = ()) -> None:
    """Restore progress for every rewritten file Kavita has re-read and end its wait; then refresh the covers.

    Re-read: listed at its size, its chapter modified after the snapshot. The API key's user's progress is restored
    where Kavita lost it. `skip`: published_file ids finished in this run (before the run's scan request).
    """
    rows = ctx.conn.execute(
        sql.SQL("""SELECT p.*, s.kavita_series_id AS kid FROM published_file p JOIN series s ON s.id = p.series_id
        WHERE p.indexed_since IS NOT NULL AND p.pending_error IS NULL AND s.kavita_series_id IS NOT NULL AND {scope}
        ORDER BY p.id""").format(scope=workflow.SCOPE),
        workflow.scope_params(ctx.cfg),
    ).fetchall()
    listed: dict[int, dict[Path, kavita_client.SeriesFile]] = {}
    for row in rows:
        if row["id"] in skip:
            continue
        if row["kid"] not in listed:
            try:
                listed[row["kid"]] = {f["path"]: f for f in ctx.kavita.series_files(row["kid"])}
            except workflow.Unreachable:
                raise
            except (http.HttpError, http.HttpTimeoutError, kavita_client.ReplyError, ValueError) as e:
                log.warning("%s: Kavita series %s: files not read: %s", ctx.part, row["kid"], e)
                listed[row["kid"]] = {}
        seen = listed[row["kid"]].get(config.to_local(ctx.cfg, row["library_path"]))
        if seen is None or seen["bytes"] != row["size"] or not _later(seen["modified"], row["carry_kavita_modified"]):
            continue
        try:
            _restore(ctx, row, seen)
        except workflow.Unreachable:
            raise
        except Exception as e:  # noqa: BLE001  # this row's problem: logged, tried again next run; the run goes on
            log.warning("%s: %s: progress not restored: %s", ctx.part, row["library_path"], e)
            continue
        with db.transaction(ctx.conn):  # carry_cover stays: refresh_covers ends it
            ctx.conn.execute(
                sql.SQL("""UPDATE published_file SET {}, indexed_since = NULL,
                    wait_charges = 0 WHERE id = %s""").format(_set_null(PROGRESS)),
                (row["id"],),
            )
    refresh_covers(ctx)


def refresh_covers(ctx: workflow.Context) -> None:
    """Ask Kavita to regenerate the cover images of each series holding a re-read file whose cover a rewrite changed.

    A library scan keeps a re-read chapter's old one. 1 request per series per run; a request that fails is logged and
    asked again by the next run. Defers per series while `s.status = 'ok'` and active replacement chapters or non-stuck
    rewrites remain in flight, up to COVER_REFRESH_MAX_WAIT.
    """
    rows = ctx.conn.execute(
        sql.SQL("""SELECT s.id AS series_id, s.kavita_series_id AS kid, array_agg(p.id) AS ids,
            (s.status = 'ok' AND (
                EXISTS (
                    SELECT 1 FROM chapter c
                    WHERE c.series_id = s.id AND c.published_file_id IS NOT NULL
                        AND c.status IN ('ready', 'claimed')
                )
                OR EXISTS (
                    SELECT 1 FROM published_file q
                    WHERE q.series_id = s.id AND (
                        (q.pending_path IS NOT NULL AND q.pending_attempts < %(limit)s)
                        OR (q.indexed_since IS NOT NULL AND q.pending_error IS NULL)
                    )
                )
            )) AS active_work
        FROM published_file p
        JOIN series s ON s.id = p.series_id
        WHERE p.carry_cover AND p.indexed_since IS NULL AND p.pending_path IS NULL
            AND s.kavita_series_id IS NOT NULL AND {scope}
        GROUP BY s.id, s.kavita_series_id
        ORDER BY s.kavita_series_id""").format(scope=workflow.SCOPE),
        {**workflow.scope_params(ctx.cfg), "limit": ctx.cfg["workflow"]["attempt_limit"]},
    ).fetchall()
    if not rows:
        return
    now = db.now(ctx.conn)
    cutoff = workflow.after(now, -COVER_REFRESH_MAX_WAIT)
    for row in rows:
        key = f"{COVER_REFRESH_PREFIX}{row['series_id']}"
        if row["active_work"]:
            since = db.meta_get(ctx.conn, key)
            if since is None:
                with db.transaction(ctx.conn):
                    db.meta_set(ctx.conn, key, now)
                continue
            if since > cutoff:
                continue
        try:
            ctx.kavita.refresh_covers(ctx.cfg["kavita"]["library_id"], row["kid"])
        except workflow.Unreachable:
            raise
        except (http.HttpError, http.HttpTimeoutError, kavita_client.ReplyError) as e:
            log.warning("%s: Kavita series %s: cover images not refreshed: %s", ctx.part, row["kid"], e)
            continue
        with db.transaction(ctx.conn):
            ctx.conn.execute("UPDATE published_file SET carry_cover = NULL WHERE id = ANY(%s)", (list(row["ids"]),))
            db.meta_delete(ctx.conn, key)
        log.info("%s: Kavita series %s: cover images refreshed (%d file(s))", ctx.part, row["kid"], len(row["ids"]))


def _later(now: str, before: str | None) -> bool:
    return before is None or datetime.fromisoformat(now) > datetime.fromisoformat(before)


def _restore(ctx: workflow.Context, row: db.Row, seen: kavita_client.SeriesFile) -> None:
    """Write the carried progress, only when higher than what Kavita now holds.

    Unread stays unread; fully read is marked read; else the pages read, shifted by an added or dropped cover, at least
    1, at most the new page count (written lower too when Kavita still holds exactly the snapshot's page: a same-name
    file keeps it unshifted).
    """
    read, old_pages = row["carry_pages_read"] or 0, row["carry_old_pages"] or 0
    if read <= 0:
        return
    if read >= old_pages:
        if seen["pages_read"] < seen["pages"]:
            ctx.kavita.mark_read(row["kid"], [seen["chapter_id"]])
            log.info("%s: %s: marked read again", ctx.part, row["library_path"])
        return
    want = min(max(read + (row["carry_page_shift"] or 0), 1), row["carry_new_pages"] or seen["pages"])
    if want > seen["pages_read"] or (want != read and seen["pages_read"] == read):
        ctx.kavita.save_progress(row["kid"], seen["volume_id"], seen["chapter_id"], want)
        log.info("%s: %s: progress %d page(s) restored", ctx.part, row["library_path"], want)


# The in-scope rewritten files a repeated library scan request charges: still not re-read, waiting since %(since)s or
# before (p: published_file, s: its series). touch_waiting and charge_waits take the same files.
CHARGED = sql.SQL("""s.id = p.series_id AND p.indexed_since IS NOT NULL AND p.pending_error IS NULL
    AND p.indexed_since <= %(since)s AND {scope}""").format(scope=workflow.SCOPE)


def touch_waiting(ctx: workflow.Context, waited_since: str) -> int:
    """Set to now the modified time of each file the next charge_waits(waited_since) charges; return how many.

    A scan that read the old file as it was replaced can leave Kavita judging the new one unchanged by its date (local
    library kavita-scanning.md). A share error, or a missing file while the share is not mounted, raises Unreachable;
    a file missing from a mounted share, or refusing the touch, is logged and left to its charge.
    """
    rows = ctx.conn.execute(
        sql.SQL("SELECT p.library_path FROM published_file p, series s WHERE {} ORDER BY p.id").format(CHARGED),
        {**workflow.scope_params(ctx.cfg), "since": waited_since},
    ).fetchall()
    touched = 0
    for row in rows:
        local = config.to_local(ctx.cfg, row["library_path"])
        try:
            with workflow.share_errors():
                os.utime(local)
        except FileNotFoundError:  # a dropped SMB share is Unreachable already (share_errors)
            with workflow.share_errors():
                present = preflight.share_present(ctx.cfg)
            if not present:
                raise workflow.Unreachable(workflow.SHARE, "share not mounted") from None
            log.warning("%s: %s: not touched before the scan request: missing", ctx.part, row["library_path"])
            continue
        except OSError as e:
            log.warning("%s: %s: not touched before the scan request: %s", ctx.part, row["library_path"], e)
            continue
        touched += 1
    return touched


def charge_waits(ctx: workflow.Context, waited_since: str, at: str) -> int:
    """Add 1 charge to each in-scope rewritten file still not re-read whose wait began at or before waited_since.

    A charge is a repeated library scan request; at workflow.attempt_limit charges its row records the error. Inside
    the caller's transaction; returns how many were charged.
    """
    limit = ctx.cfg["workflow"]["attempt_limit"]
    error = f"not re-read by Kavita after {limit} library scan requests (at {at})"
    return ctx.conn.execute(
        sql.SQL("""UPDATE published_file p SET wait_charges = p.wait_charges + 1,
            pending_error = CASE WHEN p.wait_charges + 1 >= %(limit)s THEN %(error)s ELSE p.pending_error END
        FROM series s WHERE {}""").format(CHARGED),
        {**workflow.scope_params(ctx.cfg), "limit": limit, "error": error, "since": waited_since},
    ).rowcount


def waiting(ctx: workflow.Context) -> int:
    """How many in-scope rewritten files wait for Kavita to re-read them."""
    return db.one_row(
        ctx.conn,
        sql.SQL("""SELECT count(*) FROM published_file p JOIN series s ON s.id = p.series_id
        WHERE p.indexed_since IS NOT NULL AND p.pending_error IS NULL AND {scope}""").format(scope=workflow.SCOPE),
        workflow.scope_params(ctx.cfg),
    )[0]


# --- series diff


type Diff = tuple[
    list[tuple[str, str | None, str | None, str, str | None, str | None]],
    list[str],
    bool,
    list[tuple[str, str | None, str | None]],
    list[tuple[str, str | None, float | None]],
]
"""diff's (queued, wants, unknown, apart, edits)."""


def diff(ctx: workflow.Context, series: db.Row) -> Diff:
    """Return what the comparison of 1 series would do and the differences it leaves; reads no library file.

    (rewrites the comparison would queue: [(path, old volume, new volume, new path, cover, new title or None)], cover
    images it would want: [volume], whether some file's cover is not known yet (covers then left out), differences not
    applied: [(path, stored volume, sources' volume)], the series' hand edits: [(chapter, title, volume)]). VolumeError
    for a malformed override file.
    """
    rows, overrides, mangadex, platform = chapter_names.inputs(ctx, series)
    basis = series["naming_basis"]
    todo, wants, unknown, files = _plan(ctx, series)
    busy = {
        r[0]
        for r in ctx.conn.execute(
            sql.SQL("SELECT p.id FROM published_file p WHERE p.series_id = %s AND {}").format(
                BUSY.format(p=sql.Identifier("p"))
            ),
            (series["id"],),
        )
    }
    # what the comparison would queue now: confirmed files with nothing open, queued or awaited
    queued = [
        (
            files[i]["library_path"],
            files[i]["comicinfo_volume"],
            None if v is None else names.fmt_num(v),
            _target(files[i], v, title),
            _cover_text(cover).removeprefix(", ") or None,
            title if title != (files[i]["comicinfo_title"] or "") else None,
        )
        for i, (v, _, cover, title, _) in todo.items()
        if files[i]["state"] == "confirmed" and i not in busy
    ]
    edits = chapter_names.edits(ctx.conn, series["id"])
    held = rewrite_plan.held(rows, edits, {i: f["unedited"] for i, f in files.items()})
    apart = [
        (files[i]["library_path"], names.fmt_num(a), None if b is None else names.fmt_num(b))
        for i, (a, b) in sorted(rewrite_plan.differences(basis, rows, overrides, mangadex, platform).items())
        if i not in held
    ]
    order = sorted(edits, key=lambda k: (k[0], k[1] or 0, k[2]))
    listed = [(naming.edit_token(*key), edits[key].title, edits[key].volume) for key in order]
    return queued, sorted(wants), unknown, apart, listed
