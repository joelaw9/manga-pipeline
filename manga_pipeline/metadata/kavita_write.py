"""Series fields to Kavita (SPEC "Metadata"): written through its API when they change.

Export writes a series' fields through the Kavita API, locked, when the data, the tag rules or the field merge they
come from changed; writes only the fields that differ; uploads its cover when it changed.

A locked Kavita field is overwritten only when it holds the value the pipeline last wrote, or, for a field the pipeline
never wrote, a value `series_import` records. Any other locked value is a person's edit: kept, and reported once. Each
field is recorded as soon as Kavita accepts it (a list after its add step too), so a write that fails partway never
makes the pipeline's own value look like a person's.

Kavita fails an update that changes genres and tags together, or removes and adds several entries of one list, so each
list has its own updates: add, then prune. Lists are compared by Kavita's own name key.
"""

import hashlib
import json
import logging
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Literal, TypedDict

from manga_pipeline import config, db, errors, volumes, workflow
from manga_pipeline.clients import http
from manga_pipeline.clients import kavita as kavita_client
from manga_pipeline.db import sql
from manga_pipeline.kavita_match import normalize
from manga_pipeline.metadata import ids, merge, tags
from manga_pipeline.replies.kavita import Person, Tag

log = logging.getLogger(__name__)
FINGERPRINT = "metadata.tag_fingerprint"  # meta: the tag rules' fingerprint the last export run worked with
INCOMPLETE = ""  # series_written.inputs of a write that has not finished: still due
type _Value = str | int | list[str]  # a field's value as written: a scalar, or a list's comparison key (_key)
# The scalar fields (summary, status, age rating, language) are written by _write_scalars, 1 by 1.
# field: (Kavita's list key, its lock key); each entry {id, title}
LISTS: dict[str, tuple[Literal["genres", "tags"], Literal["genresLocked", "tagsLocked"]]] = {
    "genres": ("genres", "genresLocked"),
    "tags": ("tags", "tagsLocked"),
}
# People are only added: Kavita keeps the people its scans read from the files whatever a metadata update sends
# (seen on Kavita 0.9.1), so a list never matches the sources' exactly and is never guarded or pruned.
# (Kavita's people key, its lock key, the field's names), in the order written; each entry {id, name}
PEOPLE: tuple[
    tuple[
        Literal["writers", "pencillers"],
        Literal["writerLocked", "pencillerLocked"],
        Callable[[merge.SeriesFields], tuple[str, ...]],
    ],
    ...,
] = (
    ("writers", "writerLocked", lambda f: f.writers),
    ("pencillers", "pencillerLocked", lambda f: f.pencillers),
)
IMPORTED = {"summary": "summary", "genres": "genres", "tags": "tags"}  # our field: its name in series_import.fields
COVER = "cover"  # the name a kept hand-uploaded cover is reported under


# The code that makes and writes the fields: a change to it rewrites every series' fields (only what differs)
CODE = hashlib.sha256(Path(merge.__file__).read_bytes() + Path(__file__).read_bytes()).hexdigest()


class _State(TypedDict):
    """What the pipeline wrote to a Kavita series: {field: value}, the fields a person's locked edit keeps, cover."""

    written: dict[str, _Value]
    kept: set[str]
    cover: str | None  # sha256


MIN_DUPLICATE_GROUP = 2


def _read_exemptions(
    ctx: workflow.Context, candidates: set[int], rules_keys: dict[int, str]
) -> tuple[set[int], set[int]]:
    """Return (exempt, unreadable): the candidates marked not_duplicates: true, and those with a malformed override."""
    overrides = config.abs_path(ctx.cfg["paths"]["naming_overrides"])
    exempt: set[int] = set()
    unreadable: set[int] = set()
    for sid in candidates:
        if (rk := rules_keys.get(sid)) is None:
            continue
        try:
            if volumes.not_duplicates(overrides, rk):
                exempt.add(sid)
        except volumes.OverrideError as e:
            log.warning("series %s: malformed override file: Duplicate tags of its group left as they are: %s", sid, e)
            unreadable.add(sid)
    return exempt, unreadable


def _flagged_before(conn: db.Connection, series_ids: set[int]) -> set[int]:
    """Return the series among series_ids whose recorded tags hold the Duplicate tag (a partial write's too)."""
    rows = conn.execute(
        "SELECT series_id FROM series_written WHERE series_id = ANY(%s) AND written -> 'tags' ? %s",
        (sorted(series_ids), normalize(merge.DUPLICATE_TAG)),
    )
    return {r[0] for r in rows}


def duplicate_series(ctx: workflow.Context) -> set[int]:
    """Return the ids of live Kavita-held series currently in a duplicate group (merge.find_duplicates)."""
    lib_id = ctx.cfg["kavita"]["library_id"]
    rows = ctx.conn.execute(
        """SELECT id, kavita_series_id, kavita_library_id, name, rules_key FROM series
        WHERE kavita_library_id = %s AND kavita_series_id IS NOT NULL""",
        (lib_id,),
    ).fetchall()
    if len(rows) < MIN_DUPLICATE_GROUP:
        return set()
    live = {s["id"]: s for s in ctx.kavita.series_in_library(lib_id)}
    rows = [r for r in rows if r["kavita_series_id"] in live]
    if len(rows) < MIN_DUPLICATE_GROUP:
        return set()
    by_series: dict[int, list[tuple[str, str, str]]] = {}
    for r in ctx.conn.execute(
        """SELECT series_id, source, origin, source_id FROM series_source_id
        WHERE source = ANY(%s)""",
        (list(merge.DUPLICATE_SOURCES),),
    ):
        by_series.setdefault(r["series_id"], []).append((r["source"], r["origin"], r["source_id"]))
    entries: list[merge.DuplicateEntry] = []
    rules_keys: dict[int, str] = {}
    for r in rows:
        sid = r["id"]
        if r["rules_key"]:
            rules_keys[sid] = r["rules_key"]
        agreed, _ = ids.resolve(by_series.get(sid, ()))
        entries.append(
            {
                "series_id": sid,
                "library_id": r["kavita_library_id"],
                "name": live[r["kavita_series_id"]]["name"] or r["name"] or "",
                "ids": agreed,
            }
        )
    candidates = merge.find_duplicates(entries)
    if not candidates:
        return set()
    exempt, unreadable = _read_exemptions(ctx, candidates, rules_keys)
    found = merge.find_duplicates(entries, exempt) if exempt else candidates
    if not unreadable:
        return found
    # A malformed file's series may or may not be exempt: every series whose tag depends on it keeps its last one.
    # Exempting more only removes duplicates, so those are the ones a duplicate with every malformed file exempt is not.
    held = found - merge.find_duplicates(entries, exempt | unreadable)
    return (found - held) | _flagged_before(ctx.conn, held)


def inputs(version: int, rules: tags.Rules, *, duplicate: bool = False) -> str:
    """Return what a series' written fields come from: its data version, duplicate flag, tag rules and this code."""
    return f"{version}:{int(duplicate)}:{rules.fingerprint}:{CODE}"


def due(ctx: workflow.Context, rules: tags.Rules, *, duplicates: set[int]) -> list[int]:
    """Return the ids of the in-scope Kavita series with a completed check whose fields or cover need writing.

    Their written fields, duplicate status or cover are out of date, or written to another Kavita series (Kavita
    recreated it).
    """
    rows = ctx.conn.execute(
        sql.SQL("""SELECT s.id FROM series s JOIN series_check k ON k.series_id = s.id
        LEFT JOIN series_written w ON w.series_id = s.id LEFT JOIN series_cover c ON c.series_id = s.id
        WHERE s.status = 'ok' AND s.kavita_series_id IS NOT NULL AND k.data_version > 0 AND NOT k.urgent AND {scope}
            AND (w.series_id IS NULL
                OR w.inputs <> k.data_version || ':' || CASE WHEN s.id = ANY(%(dups)s) THEN '1' ELSE '0' END
                    || ':' || %(tags)s || ':' || %(merge)s
                OR w.kavita_series_id <> s.kavita_series_id OR c.sha256 IS DISTINCT FROM w.cover_sha256)
        ORDER BY s.id""").format(scope=workflow.SCOPE),
        {**workflow.scope_params(ctx.cfg), "dups": sorted(duplicates), "tags": rules.fingerprint, "merge": CODE},
    ).fetchall()
    return [r[0] for r in rows]


def run(
    ctx: workflow.Context,
    *,
    on_threshold: Callable[[], None] | None = None,
    threshold: int = 5,
) -> int | None:
    """Write every due series' fields and return how many series failed (None if the series list failed).

    A series Kavita refuses, or whose cover file cannot be read, is logged and stays due; an error reply to the
    duplicate check's series list leaves every series due. When `failed` reaches `threshold`, `on_threshold` is
    invoked inside the loop without aborting so higher-ID healthy series are never starved. Kavita unreachable ends
    the step (and the run, as everything after it needs Kavita).
    """
    rules = tags.load()
    previous = db.meta_get(ctx.conn, FINGERPRINT)
    if previous != rules.fingerprint:
        log.info("%s: tag rules changed: every series' fields are worked out again", ctx.part)
        with db.transaction(ctx.conn):
            db.meta_set(ctx.conn, FINGERPRINT, rules.fingerprint)
    try:
        duplicates = duplicate_series(ctx)
    except http.HttpError as e:
        log.warning("%s: series fields not written this run: Kavita's series list failed: %s", ctx.part, e)
        return None
    failed = 0
    for series_id in due(ctx, rules, duplicates=duplicates):
        ctx.beat()
        try:
            write(ctx, series_id, rules, duplicate=series_id in duplicates)
        except (http.HttpError, kavita_client.CoverError, kavita_client.ReplyError, OSError) as e:
            if errors.is_share_error(e):
                raise  # the share: the run's problem
            log.warning("series %s: fields not written: %s", series_id, e)
            failed += 1
            if on_threshold is not None and failed == threshold:
                on_threshold()
    return failed


def write(ctx: workflow.Context, series_id: int, rules: tags.Rules, *, duplicate: bool) -> None:
    """Write 1 series' fields to its Kavita series: scalars, lists, people, links and ids, then its cover.

    Nothing is written when Kavita no longer holds the series: its inputs and current cover are recorded, so it is due
    again only when one of them changes. What was written is recorded as it goes, and the series' inputs once all of
    it is.
    """
    conn, kv = ctx.conn, ctx.kavita
    series = db.one_row(conn, "SELECT * FROM series WHERE id = %s", (series_id,))
    kid = series["kavita_series_id"]
    # The version first: a check that commits before the fields are read only makes them newer than it says
    version = db.one_row(conn, "SELECT data_version FROM series_check WHERE series_id = %s", (series_id,))[0]
    state = _state(conn, series_id, kid)
    if kv.series(kid) is None:
        log.info("series %s (%s): not written: Kavita no longer holds series %s", series_id, series["name"], kid)
        cover = conn.execute("SELECT sha256 FROM series_cover WHERE series_id = %s", (series_id,)).fetchone()
        state["cover"] = cover[0] if cover else None
        _record(conn, series_id, kid, inputs(version, rules, duplicate=duplicate), state)
        return
    fields = merge.stored(conn, series_id, rules)
    imported = conn.execute("SELECT * FROM series_import WHERE series_id = %s", (series_id,)).fetchone()

    def record(*, final: bool = False) -> None:
        _record(conn, series_id, kid, inputs(version, rules, duplicate=duplicate) if final else INCOMPLETE, state)

    guard = _Guard(series, state, imported)
    if _write_scalars(kv, kid, fields, guard):
        record()
    list_values: dict[str, tuple[str, ...] | None] = {
        "genres": fields.genres or None,
        "tags": _tag_values(kv, kid, fields.tags, duplicate=duplicate),
    }
    _write_lists(kv, kid, list_values, guard, record)
    for key, lock, names_of in PEOPLE:
        _add_people(kv, kid, key, lock, names_of(fields))
    links_and_ids(kv, kid, fields)
    state["cover"] = _cover(ctx, kid, guard, record)
    record(final=True)
    log.info("series %s (%s): fields written to Kavita", series_id, series["name"])


def _state(conn: db.Connection, series_id: int, kid: int) -> _State:
    """Return what the pipeline wrote to Kavita series kid before.

    {"written": {field: value}, "kept": {field a person's locked edit keeps}, "cover": sha256 or None}; nothing when it
    wrote to a Kavita series that is gone.
    """
    before = conn.execute("SELECT * FROM series_written WHERE series_id = %s", (series_id,)).fetchone()
    if before is None or before["kavita_series_id"] != kid:
        return {"written": {}, "kept": set(), "cover": None}
    return {"written": dict(before["written"]), "kept": set(before["kept"]), "cover": before["cover_sha256"]}


def _write_scalars(kv: kavita_client.Kavita, kid: int, fields: merge.SeriesFields, guard: "_Guard") -> bool:
    """Write the scalar fields that differ from Kavita's or are unlocked, in 1 update, where the guard lets them.

    Each one written goes in the guard's state. In order: summary, status, age rating, language. Returns whether
    Kavita or the guard's recorded `written`/`kept` state changed.
    """
    written_before = dict(guard.state["written"])
    kept_before = set(guard.state["kept"])
    meta = kv.metadata(kid)
    changed = False
    if _scalar_due(guard, "summary", fields.summary, meta.get("summary"), locked=meta.get("summaryLocked")):
        meta["summary"], meta["summaryLocked"] = fields.summary, True
        changed = True
    if _scalar_due(
        guard, "status", fields.status, meta.get("publicationStatus"), locked=meta.get("publicationStatusLocked")
    ):
        meta["publicationStatus"], meta["publicationStatusLocked"] = fields.status, True
        changed = True
    if _scalar_due(
        guard, "age_rating", fields.age_rating_kavita, meta.get("ageRating"), locked=meta.get("ageRatingLocked")
    ):
        meta["ageRating"], meta["ageRatingLocked"] = fields.age_rating_kavita, True
        changed = True
    if _scalar_due(guard, "language", fields.language, meta.get("language"), locked=meta.get("languageLocked")):
        meta["language"], meta["languageLocked"] = fields.language, True
        changed = True
    if changed:
        kv.update_metadata(meta)
    return changed or guard.state["written"] != written_before or guard.state["kept"] != kept_before


def _tag_values(
    kv: kavita_client.Kavita, kid: int, raw_tags: tuple[str, ...], *, duplicate: bool
) -> tuple[str, ...] | None:
    """Return the tag list to write (None to skip), preserving non-Duplicate Kavita tags when sources give none."""
    dup_key = normalize(merge.DUPLICATE_TAG)
    if raw_tags:
        if duplicate and dup_key not in {normalize(t) for t in raw_tags}:
            return (*raw_tags, merge.DUPLICATE_TAG)
        return raw_tags
    held_tags: list[Tag] = kv.metadata(kid).get("tags") or []
    has_dup = dup_key in {normalize(t["title"]) for t in held_tags}
    if duplicate:
        kept = tuple(t["title"] for t in held_tags)
        return kept if has_dup else (*kept, merge.DUPLICATE_TAG)
    if not has_dup:
        return None
    return tuple(t["title"] for t in held_tags if normalize(t["title"]) != dup_key)


def _write_lists(
    kv: kavita_client.Kavita,
    kid: int,
    list_values: Mapping[str, tuple[str, ...] | None],
    guard: "_Guard",
    record: Callable[[], None],
) -> None:
    """Write each list field the sources give, where the guard lets it (_set_list).

    Recorded after its add step and once it is whole. A source that gives nothing never clears a list.
    """
    written = guard.state["written"]
    for name, (key, lock) in LISTS.items():
        values = list_values.get(name)
        if values is None:
            continue
        meta = kv.metadata(kid)
        if not guard.may(name, locked=meta.get(lock), current=_list_key(meta.get(key)), ours=_key(values)):
            continue

        def added(key_now: list[str], name: str = name) -> None:
            written[name] = key_now  # what Kavita holds once the add step went through
            record()

        _set_list(kv, kid, name, values, added_step=added)
        written[name] = _key(values)
        record()


class _Guard:
    """Whether a field may be written over Kavita's value; a person's locked edit is reported once."""

    def __init__(self, series: db.Row, state: _State, imported: db.Row | None) -> None:
        self.series, self.state, self.imported = series, state, imported

    def may(self, name: str, *, locked: bool | None, current: _Value | None, ours: _Value) -> bool:
        if not locked or current == ours or self._ours(name, current):
            self.state["kept"].discard(name)
            return True
        if name not in self.state["kept"]:
            log.warning(
                "series %s (%s): %s locked by hand at %r: kept", self.series["id"], self.series["name"], name, current
            )
            self.state["kept"].add(name)
        return False

    def _ours(self, name: str, current: _Value | None) -> bool:
        """Whether a locked value is one the pipeline wrote; for a field it never wrote, one series_import records."""
        written = self.state["written"]
        if name in written:
            return written[name] == current
        if self.imported is None:
            return False
        if name == "status":  # series_import does not tell an imported status lock from a person's
            return bool(self.imported["fields"]) or (
                self.imported["status"] is not None and self.imported["status"] == current
            )
        return IMPORTED.get(name) in (self.imported["fields"] or [])

    def held_cover(self) -> str | None:
        """Return the sha256 of the cover Kavita holds from the pipeline, or before its first upload the one imported.

        The imported one is series_import's. None: neither.
        """
        return self.state["cover"] or (self.imported["cover_sha256"] if self.imported else None)


def _scalar(value: str | int | None) -> str | int | None:
    return value if value not in ("", None) else None


def _scalar_due(
    guard: _Guard, name: str, value: str | int | None, current: str | int | None, *, locked: bool | None
) -> bool:
    """Return whether a scalar field's value is to be written over Kavita's (current, locked or not).

    Not when the sources give none or the guard keeps Kavita's; a value the guard lets is recorded as written, and is
    written when it differs from Kavita's or Kavita's is unlocked.
    """
    if value is None or not guard.may(name, locked=locked, current=_scalar(current), ours=value):
        return False
    guard.state["written"][name] = value
    return current != value or not locked


def _key(values: Iterable[str]) -> list[str]:
    """Return a list's comparison key: its entries under Kavita's name normalising, sorted."""
    return sorted({normalize(v) for v in values})


def _list_key(entries: Iterable[Tag] | None) -> list[str]:
    return _key(v["title"] for v in entries or [])


def _set_list(
    kv: kavita_client.Kavita,
    kid: int,
    name: str,
    values: tuple[str, ...],
    *,
    added_step: Callable[[list[str]], None],
) -> None:
    """Add the missing entries of list field name (LISTS) in the sources' spelling, then drop the others; lock it.

    2 updates of this list alone. added_step(key) is told what Kavita holds after the add step, before the prune can
    fail.
    """
    key, lock = LISTS[name]
    wanted = {normalize(v) for v in values}
    meta = kv.metadata(kid)
    held: list[Tag] = meta.get(key) or []
    have = {normalize(v["title"]) for v in held}
    added = [v for v in dict.fromkeys(values) if normalize(v) not in have]
    if added or (values and not meta.get(lock)):
        entries: list[Tag] = held + [{"id": 0, "title": v} for v in added]
        meta[key] = entries
        meta[lock] = True
        kv.update_metadata(meta)
        added_step(_key(v["title"] for v in entries))  # entries is non-empty: added or values is non-empty
    if have - wanted:
        meta = kv.metadata(kid)
        now: list[Tag] = meta.get(key) or []
        meta[key], meta[lock] = [v for v in now if normalize(v["title"]) in wanted], True
        kv.update_metadata(meta)


def _add_people(
    kv: kavita_client.Kavita,
    kid: int,
    key: Literal["writers", "pencillers"],
    lock: Literal["writerLocked", "pencillerLocked"],
    names: tuple[str, ...],
) -> None:
    """Add the sources' people Kavita lacks (by its name key), locked."""
    meta = kv.metadata(kid)
    held: list[Person] = meta.get(key) or []
    have = {normalize(p["name"]) for p in held}
    added = [n for n in dict.fromkeys(names) if normalize(n) not in have]
    if added or (names and not meta.get(lock)):
        meta[key], meta[lock] = held + [{"id": 0, "name": n} for n in added], True
        kv.update_metadata(meta)


def wrong_links(links: list[str], fields: merge.SeriesFields) -> list[str]:
    """Return the links (Kavita's) to a source's page for another id than the one fields write for that source.

    Every AniList link when the AniList id is 0 (no AniList page is the series'). A source fields give no link for
    keeps its links.
    """
    wanted = dict(pair for u in fields.links if (pair := ids.link_id(u)))
    if fields.kavita_ids["aniListId"] == 0:
        wanted["anilist"] = ""
    return [u for u in links if (pair := ids.link_id(u)) and pair[0] in wanted and pair[1] != wanted[pair[0]]]


def links_and_ids(kv: kavita_client.Kavita, kid: int, fields: merge.SeriesFields) -> None:
    """Write the web links, then the provider ids.

    Links: each source's link added when Kavita holds none to it; a link to a source's page for another id than the
    one written for that source removed (every AniList link when the AniList id is 0), each removal logged. Provider
    ids: set when known and different; 0 (an AniList id with no record) only over an id Kavita holds.
    """
    meta = kv.metadata(kid)
    links = [u.strip() for u in (meta.get("webLinks") or "").split(",") if u.strip()]
    removed = wrong_links(links, fields)
    kept = [u for u in links if u not in removed]
    have = {ids.link_id(u) or u for u in kept}
    added = [u for u in fields.links if (ids.link_id(u) or u) not in have]
    if added or removed:
        for url in removed:
            log.info("Kavita series %s: web link %s removed: not the series' id at that source", kid, url)
        meta["webLinks"] = ",".join(kept + added)
        kv.update_metadata(meta)
    kv.invalidate_series(kid)  # the ids are compared with, and resent from, the series as Kavita holds it now
    series = kv.series(kid)
    if series is None:
        return
    changes = {
        k: v for k, v in fields.kavita_ids.items() if v is not None and series.get(k) != v and (v or series.get(k))
    }
    if changes:
        kv.update_series(series, **changes)


def _cover(ctx: workflow.Context, kid: int, guard: _Guard, record: Callable[[], None]) -> str | None:
    """Upload the series' cover when Kavita does not hold it from the pipeline; return the sha256 Kavita now holds.

    A cover uploaded to Kavita before the pipeline's first upload, and not series_import's, is a person's: kept.
    (Kavita names every upload alike, so a person's upload after the pipeline's is not told apart.)
    """
    series, state = guard.series, guard.state
    row = ctx.conn.execute("SELECT path, sha256 FROM series_cover WHERE series_id = %s", (series["id"],)).fetchone()
    if row is None:
        return state["cover"]
    held = guard.held_cover()
    uploaded = ctx.kavita.has_uploaded_cover(kid)
    if uploaded and (held is None or COVER in state["kept"]):
        guard.may(COVER, locked=True, current="a cover uploaded by hand", ours=row["sha256"])
        return row["sha256"]  # settled: the person's cover stays, and the series is not due again for it
    if held == row["sha256"] and uploaded:
        return held
    data = config.confined_stored(ctx.cfg, "covers", row["path"]).read_bytes()
    state["cover"] = row["sha256"]  # recorded first: a verification that fails must not make it a person's cover
    record()
    ctx.kavita.upload_cover(kid, data)
    state["kept"].discard(COVER)
    log.info("series %s: cover uploaded to Kavita", series["id"])
    return row["sha256"]


def _record(conn: db.Connection, series_id: int, kid: int, inputs_text: str, state: _State) -> None:
    with db.transaction(conn):
        conn.execute(
            """INSERT INTO series_written (series_id, kavita_series_id, inputs, written, kept, cover_sha256, written_at)
            VALUES (%(id)s, %(kid)s, %(inputs)s, %(written)s, %(kept)s, %(cover)s, %(now)s)
            ON CONFLICT (series_id) DO UPDATE SET kavita_series_id = excluded.kavita_series_id,
                inputs = excluded.inputs, written = excluded.written, kept = excluded.kept,
                cover_sha256 = excluded.cover_sha256, written_at = excluded.written_at""",
            {
                "id": series_id,
                "kid": kid,
                "inputs": inputs_text,
                "written": json.dumps(state["written"]),
                "kept": json.dumps(sorted(state["kept"])),
                "cover": state["cover"],
                "now": db.now(conn),
            },
        )
