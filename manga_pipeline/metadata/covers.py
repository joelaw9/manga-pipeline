"""A series' cover (SPEC "Metadata checks", Covers) and its volumes' covers (SPEC "Metadata", Volume covers).

A series' cover is picked at each check by the old metadata tool's rule (`mangadex-en-vol1-v1`), stored
content-addressed under `<paths.covers>/series/`, recorded in `series_cover`. A covered volume's cover is MangaDex's
cover of exactly that volume (the bulk converter's `volume_covers`), stored under `<paths.covers>/volume/`, recorded
in `series_volume_cover`.
"""

import hashlib
import io
import logging
import time
from collections.abc import Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from http import HTTPStatus
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from manga_pipeline import config, db, errors, images, names, workflow
from manga_pipeline.clients import http
from manga_pipeline.db import sql
from manga_pipeline.metadata import sources
from manga_pipeline.metadata.records import Records
from manga_pipeline.replies.sources import MangaDexCover, MangaDexManga
from manga_pipeline.replies.suwayomi import Manga

log = logging.getLogger(__name__)
WIDE_ENOUGH = 1500  # px: a Suwayomi thumbnail this wide is the cover
FOLDER = "series"  # below paths.covers
VOLUME_FOLDER = "volume"  # below paths.covers: covered volumes' covers
UNNAMED_KEEP_S = 24 * 3600
type Candidate = tuple[str, bytes, tuple[int, str]]  # an image's (source url, bytes, (width, file extension))


class NotAnImageError(ValueError):
    """MangaDex served something other than an image for a cover file (an error page)."""


@dataclass(frozen=True)
class Cover:
    """A series' picked cover: where it came from, its stored path and its sha256."""

    source_url: str
    path: str  # stored form
    sha256: str


def pick(
    ctx: workflow.Context,
    clients: sources.Sources,
    manga_rows: Sequence[Manga],
    records: Records,
    *,
    series: db.Row | None = None,
) -> Cover | None:
    """Return the series' cover, written under paths.covers, or None when no source beats Kavita's current cover.

    Rule (SPEC "Metadata checks", Covers, A3):
    1. A Suwayomi thumbnail at least WIDE_ENOUGH (1500 px) wide wins immediately.
    2. Else MangaDex's chosen cover wins when at least as wide as Suwayomi's widest thumbnail.
    3. Else the widest of AniList and Suwayomi wins only when strictly wider than Kavita's current uploaded cover
       (0 when the series is not in Kavita yet or Kavita holds only a scan-generated cover).
    """
    series_id = None if series is None else series["id"]
    kavita_series_id = None if series is None else series["kavita_series_id"]
    stored = _stored_cover(ctx.conn, series_id)
    thumbnails: list[Candidate] = []
    for m in manga_rows:
        found = _image(f"suwayomi:manga/{m['id']}/thumbnail", ctx.suwayomi.thumbnail(m["id"]))
        if found is not None:
            thumbnails.append(found)
            if found[2][0] >= WIDE_ENOUGH:
                return _write(ctx.cfg, *found)
    sw_width = max((t[2][0] for t in thumbnails), default=0)
    if (md_cover := _mangadex_cover(ctx, clients, stored, records, min_width=sw_width)) is not None:
        return md_cover
    choices = list(thumbnails)
    if (al_choice := _anilist_candidate(ctx, clients, stored, records)) is not None:
        choices.append(al_choice)
    if not choices:
        return None
    best = max(choices, key=lambda c: c[2][0])
    if best[2][0] <= _kavita_cover_width(ctx, series_id, kavita_series_id, stored):
        return None
    return _write(ctx.cfg, *best)


def _mangadex_cover(
    ctx: workflow.Context, clients: sources.Sources, stored: db.Row | None, records: Records, *, min_width: int
) -> Cover | None:
    manga = records["mangadex"]
    if manga is None:
        return None
    md_file = mangadex_choice(manga, records["mangadex_covers"] or [])
    if not md_file:
        return None
    md_url = f"mangadex:{manga['id']}/{md_file}"
    if (cached := _cached_candidate(ctx.cfg, stored, md_url)) is not None:
        if cached[2][0] >= min_width and stored is not None:
            return Cover(stored["source_url"], stored["path"], stored["sha256"])
        return None
    found = _image(md_url, sources.gone(lambda: clients.mangadex.cover_image(manga["id"], md_file)))
    if found is None or found[2][0] < min_width:
        return None
    return _write(ctx.cfg, *found)


def _anilist_candidate(
    ctx: workflow.Context, clients: sources.Sources, stored: db.Row | None, records: Records
) -> Candidate | None:
    media = records["anilist"]
    url = ((media or {}).get("coverImage") or {}).get("extraLarge")
    if not url:
        return None
    cached = _cached_candidate(ctx.cfg, stored, url)
    return cached if cached is not None else _image(url, sources.gone(lambda: clients.anilist.cover_image(url)))


def _stored_cover(conn: db.Connection, series_id: int | None) -> db.Row | None:
    if series_id is None:
        return None
    return conn.execute(
        "SELECT source_url, path, sha256 FROM series_cover WHERE series_id = %s", (series_id,)
    ).fetchone()


def _stored_width(cfg: config.Config, stored: db.Row | None) -> int | None:
    """Return the pre-upscale width of our stored cover file on disk, or None if missing/unreadable."""
    if stored is None:
        return None
    cached = _cached_candidate(cfg, stored, stored["source_url"])
    return None if cached is None else cached[2][0]


def _pipeline_uploaded(
    conn: db.Connection, series_id: int | None, kavita_series_id: int, stored: db.Row | None
) -> bool:
    """Return whether series_written confirms stored is the current pipeline upload for kavita_series_id."""
    if series_id is None or stored is None:
        return False
    written = conn.execute(
        "SELECT kavita_series_id, inputs, cover_sha256, kept FROM series_written WHERE series_id = %s",
        (series_id,),
    ).fetchone()
    return (
        written is not None
        and written["kavita_series_id"] == kavita_series_id
        and written["inputs"] != ""
        and written["cover_sha256"] == stored["sha256"]
        and "cover" not in (written["kept"] or ())
    )


def _kavita_cover_width(
    ctx: workflow.Context, series_id: int | None, kavita_series_id: int | None, stored: db.Row | None
) -> int:
    """Return the width of Kavita's current uploaded cover, or 0 when none / scan-generated.

    Uses our stored cover's pre-upscale width only when series_written confirms it is the current pipeline upload
    (Kavita upscales uploaded covers to its Cover Image Size), otherwise measures Kavita's served cover image once.
    """
    if kavita_series_id is None:
        return 0
    kseries = ctx.kavita.series(kavita_series_id) or {}
    if not (kseries.get("coverImage") or "").startswith(f"series{int(kavita_series_id)}."):
        return 0
    raw = ctx.kavita.series_cover(kavita_series_id)
    if raw is None:
        return 0
    if (
        _pipeline_uploaded(ctx.conn, series_id, kavita_series_id, stored)
        and (width := _stored_width(ctx.cfg, stored)) is not None
    ):
        return width
    found = _image(f"kavita:series/{kavita_series_id}/cover", raw)
    return 0 if found is None else found[2][0]


def _cached_candidate(cfg: config.Config, stored: db.Row | None, expected_url: str) -> Candidate | None:
    if stored is None or stored["source_url"] != expected_url:
        return None
    local = config.confined_stored(cfg, "covers", stored["path"])
    try:
        data = local.read_bytes()
    except FileNotFoundError as e:
        if errors.dropped_share(e):
            raise
        return None
    if hashlib.sha256(data).hexdigest() != stored["sha256"]:
        return None
    return _image(expected_url, data)


def mangadex_choice(manga: MangaDexManga, covers: Sequence[MangaDexCover]) -> str | None:
    """Return the MangaDex cover file name to use as the series' cover.

    English volume 1, the lowest English volume, volume 1 in the original language, volume 1 in any language, else the
    series' main cover; None when it has none.
    """

    def volume(c: MangaDexCover) -> float:
        try:
            return float(c.get("volume") or "")
        except ValueError:
            return float("inf")

    english = sorted((c for c in covers if c.get("locale") == "en"), key=volume)
    first = [c for c in covers if volume(c) == 1]
    original = (manga.get("attributes") or {}).get("originalLanguage")
    for choices in (
        [c for c in english if volume(c) == 1],
        english,
        [c for c in first if c.get("locale") == original],
        first,
    ):
        if choices:
            return choices[0]["fileName"]
    main = [
        art["fileName"]
        for r in manga.get("relationships") or []
        if r.get("type") == "cover_art" and (art := r.get("attributes"))
    ]
    return main[0] if main else None


def _image(source_url: str, data: bytes | None) -> Candidate | None:
    """Return (source url, bytes, (width, file extension)) of a candidate image, or None.

    None for no bytes or bytes that are not an image Pillow reads (an error page served as the image): that candidate
    is skipped.
    """
    if not data:
        return None
    try:
        with Image.open(io.BytesIO(data)) as image:
            found = (image.width, (image.format or "").lower().replace("jpeg", "jpg"))
    except (UnidentifiedImageError, Image.DecompressionBombError) as e:
        log.warning("cover from %s skipped: not an image (%s)", source_url, e)
        return None
    return (source_url, data, found) if found[1] else None


def _write(cfg: config.Config, source_url: str, data: bytes, size: tuple[int, str]) -> Cover:
    ext = size[1]
    sha256 = hashlib.sha256(data).hexdigest()
    path = config.abs_path(cfg["paths"]["covers"]) / FOLDER / f"{sha256}.{ext}"
    _put(path, data)
    return Cover(source_url, config.to_stored(cfg, path), sha256)


def store(conn: db.Connection, series_id: int, cover: Cover) -> None:
    """Record the series' cover; inside the caller's transaction."""
    db.require_transaction(conn, "store")
    conn.execute(
        """INSERT INTO series_cover (series_id, source_url, path, sha256) VALUES (%s, %s, %s, %s)
        ON CONFLICT (series_id) DO UPDATE SET source_url = excluded.source_url, path = excluded.path,
            sha256 = excluded.sha256""",
        (series_id, cover.source_url, cover.path, cover.sha256),
    )


def _mangadex_records(conn: db.Connection, series_id: int) -> tuple[MangaDexManga | None, Sequence[MangaDexCover]]:
    records = {
        r["kind"]: r["payload"]
        for r in conn.execute(
            """SELECT kind, payload FROM fetched
            WHERE series_id = %s AND source = 'mangadex' AND kind IN ('manga', 'covers')""",
            (series_id,),
        )
    }
    return records.get("manga"), records.get("covers") or []


def volume_cover(
    ctx: workflow.Context,
    series_id: int,
    volume: float,
    mangadex: tuple[MangaDexManga | None, Sequence[MangaDexCover]] | None = None,
) -> tuple[str, str] | None:
    """Return (path relative to paths.covers, sha256) of the series' cover of `volume`.

    Fetched and stored the first time, again when its file is missing or holds other bytes, and again when MangaDex's
    choice for the volume is another file than the stored one's (SPEC "Retroactive updates": a new image replaces the
    stored one, and the published files holding the old one are marked stale); None when MangaDex has no cover of that
    volume or the series has no MangaDex record, and nothing is stored.
    """
    row = ctx.conn.execute(
        "SELECT source_url, path, sha256 FROM series_volume_cover WHERE series_id = %s AND volume = %s",
        (series_id, volume),
    ).fetchone()
    root = config.abs_path(ctx.cfg["paths"]["covers"])
    stored = row if row is not None and _holds(config.confined_below(root, row["path"]), row["sha256"]) else None
    manga, covers = _mangadex_records(ctx.conn, series_id) if mangadex is None else mangadex
    choices = volume_choices(manga, covers, volume) if manga else []
    urls = [f"{sources.MANGADEX_UPLOADS}/covers/{manga['id']}/{f}" for f in choices] if manga else []
    if stored is not None and (not urls or stored["source_url"] in urls):  # still 1 of MangaDex's best: it stays
        return stored["path"], stored["sha256"]
    if not choices or not manga:
        return None
    # a missing stored file is fetched again as the same file while it is still among the best: no tie flips it
    k = urls.index(row["source_url"]) if row is not None and row["source_url"] in urls else 0
    file_name, url = choices[k], urls[k]
    data = sources.gone(lambda: ctx.sources.mangadex.cover_image(manga["id"], file_name))
    if data is None:  # MangaDex no longer serves the file: no new cover
        return (stored["path"], stored["sha256"]) if stored is not None else None
    image = _image(url, data)
    if image is None:  # an error page served as the image: fails the attempt, a later run tries again
        msg = f"the volume {volume} cover from {url} is not an image"
        raise NotAnImageError(msg)
    _, data, (_, ext) = image
    sha256 = hashlib.sha256(data).hexdigest()
    rel = f"{VOLUME_FOLDER}/{sha256}.{ext}"
    _put(root / rel, data, sha256)
    with db.transaction(ctx.conn):
        ctx.conn.execute(
            """INSERT INTO series_volume_cover (series_id, volume, source_url, path, sha256)
            VALUES (%s, %s, %s, %s, %s)
            ON CONFLICT (series_id, volume) DO UPDATE SET source_url = excluded.source_url, path = excluded.path,
                sha256 = excluded.sha256""",
            (series_id, volume, url, rel, sha256),
        )
        if row is not None and row["sha256"] != sha256:  # a new image: the files holding the old one take it
            held, stale = f"volume:{names.fmt_num(volume)}", f"stale:{names.fmt_num(volume)}"
            # a file's previous version too (previous_values' before): a restore puts its cover state back
            ctx.conn.execute(
                """UPDATE published_file SET
                    cover_state = CASE WHEN cover_state = %(held)s THEN %(stale)s ELSE cover_state END,
                    pending_cover = CASE WHEN pending_cover = %(held)s THEN %(stale)s ELSE pending_cover END,
                    previous_values = CASE WHEN previous_values #>> '{before,cover_state}' = %(held)s
                        THEN jsonb_set(previous_values, '{before,cover_state}', to_jsonb(%(stale)s::text))
                        ELSE previous_values END
                WHERE series_id = %(series)s AND (%(held)s IN (cover_state, pending_cover)
                    OR previous_values #>> '{before,cover_state}' = %(held)s)""",
                {"held": held, "stale": stale, "series": series_id},
            )
            log.info("%s: series %s volume %s cover: a new image at MangaDex (%s)", ctx.part, series_id, volume, url)
    return rel, sha256


def refresh_volumes(ctx: workflow.Context, series_id: int) -> None:
    """Fetch each stored volume cover image of the series again, where MangaDex's choice no longer includes its file.

    Where MangaDex's best choice for the volume no longer includes the stored file (volume_cover), after the series'
    check stored its cover list. A file MangaDex refuses (4xx) or serves as no image is logged and asked for again by
    the next check; MangaDex unreachable, timing out or failing on its side ends the refresh and leaves the series'
    check due now (among the capped checks, not urgent).
    """
    volumes = [
        volume
        for (volume,) in ctx.conn.execute(
            "SELECT volume FROM series_volume_cover WHERE series_id = %s ORDER BY volume", (series_id,)
        ).fetchall()
    ]
    if not volumes:
        return
    mangadex = _mangadex_records(ctx.conn, series_id)
    for volume in volumes:
        try:
            volume_cover(ctx, series_id, volume, mangadex)
        except (NotAnImageError, errors.Unreachable, http.HttpTimeoutError, http.HttpError) as e:
            log.warning("%s: series %s volume %s cover not refreshed: %s", ctx.part, series_id, volume, e)
            if isinstance(e, NotAnImageError) or (
                isinstance(e, http.HttpError) and e.status < HTTPStatus.INTERNAL_SERVER_ERROR
            ):
                continue
            with db.transaction(ctx.conn):  # MangaDex down: the next intake checks the series again
                ctx.conn.execute(
                    "UPDATE series_check SET next_check_at = checked_at WHERE series_id = %s", (series_id,)
                )
            return


def fetch_wanted(ctx: workflow.Context) -> None:
    """Fetch the volume cover images the retroactive comparison wants (SPEC "Retroactive updates").

    Each row below workflow.attempt_limit attempts, of an in-scope ok series, goes once it is fetched or MangaDex has
    none; a fetch whose answer is wrong counts 1 attempt and records its error. A share or database error, or MangaDex
    down, timing out or failing on its side (5xx), is raised: the caller's problem, no attempt spent.
    """
    rows = ctx.conn.execute(
        sql.SQL("""SELECT w.series_id, w.volume FROM volume_cover_wanted w JOIN series s ON s.id = w.series_id
        WHERE w.attempts < %(limit)s AND s.status = 'ok' AND {scope} ORDER BY w.series_id, w.volume""").format(
            scope=workflow.SCOPE
        ),
        {**workflow.scope_params(ctx.cfg), "limit": ctx.cfg["workflow"]["attempt_limit"]},
    ).fetchall()
    cached: dict[int, tuple[MangaDexManga | None, Sequence[MangaDexCover]]] = {}
    for r in rows:
        sid = r["series_id"]
        if sid not in cached:
            cached[sid] = _mangadex_records(ctx.conn, sid)
        try:
            found = volume_cover(ctx, sid, r["volume"], cached[sid])
        except Exception as e:
            if (
                isinstance(e, (db.Error, errors.Unreachable, http.HttpTimeoutError))
                or (isinstance(e, http.HttpError) and e.status >= HTTPStatus.INTERNAL_SERVER_ERROR)
                or errors.is_share_error(e)
            ):
                raise
            with db.transaction(ctx.conn):
                ctx.conn.execute(
                    """UPDATE volume_cover_wanted SET attempts = attempts + 1, last_error = %s
                    WHERE series_id = %s AND volume = %s""",
                    (f"{type(e).__name__}: {e}", r["series_id"], r["volume"]),
                )
            log.warning("%s: series %s volume %s cover not fetched: %s", ctx.part, r["series_id"], r["volume"], e)
            continue
        with db.transaction(ctx.conn):
            ctx.conn.execute(
                "DELETE FROM volume_cover_wanted WHERE series_id = %s AND volume = %s", (r["series_id"], r["volume"])
            )
        log.info(
            "%s: series %s volume %s cover %s", ctx.part, r["series_id"], r["volume"],
            "fetched" if found else "not on MangaDex",
        )  # fmt: skip


def store_volume_image(cfg: config.Config, data: bytes) -> tuple[str, str]:
    """Store a volume cover image content-addressed under VOLUME_FOLDER; return (path below paths.covers, sha256).

    Stored as a fetched one is (a better copy taking its file's own cover page: SPEC "Retroactive updates").
    """
    sha256 = hashlib.sha256(data).hexdigest()
    rel = f"{VOLUME_FOLDER}/{sha256}{images.EXTENSION[images.detect(data)]}"
    _put(config.abs_path(cfg["paths"]["covers"]) / rel, data, sha256)
    return rel, sha256


def volume_choice(manga: MangaDexManga, covers: Sequence[MangaDexCover], volume: float) -> str | None:
    """Return the MangaDex cover file name of exactly `volume`.

    English, else the manga's original language, else any locale (the first listed wins a tie); None when MangaDex has
    none of that volume.
    """
    choices = volume_choices(manga, covers, volume)
    return choices[0] if choices else None


def volume_choices(manga: MangaDexManga, covers: Sequence[MangaDexCover], volume: float) -> list[str]:
    """Return the MangaDex cover file names of exactly `volume` at the best rank, in list order.

    The rank: English, else the manga's original language, else any locale. [] when MangaDex has none of that volume.
    MangaDex lists a volume's covers in no fixed order: a stored file still among them is kept, so a tie never flips
    the image.
    """
    original = (manga.get("attributes") or {}).get("originalLanguage")
    ranked = [
        (0 if c.get("locale") == "en" else 1 if c.get("locale") == original else 2, c["fileName"])
        for c in covers
        if names.to_volume(c.get("volume")) == volume and c.get("fileName")
    ]
    best = min((rank for rank, _ in ranked), default=None)
    return [f for rank, f in ranked if rank == best]


def _holds(path: Path, sha256: str) -> bool:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest() == sha256
    except FileNotFoundError as e:
        if errors.dropped_share(e):
            raise
        return False


def _put(path: Path, data: bytes, sha256: str | None = None) -> None:
    """Write the content-addressed file unless it is there; with sha256, also when it holds other bytes."""
    if not path.exists() or (sha256 is not None and not _holds(path, sha256)):
        path.parent.mkdir(exist_ok=True)
        part = path.with_name(path.name + ".part")
        part.write_bytes(data)
        part.replace(path)


def clean(ctx: workflow.Context) -> None:
    """Delete a cover file no series, volume cover or chapter names, once it is a day old.

    Under paths.covers/series one that no series names, and under paths.covers/volume one that no series volume cover
    nor chapter names (a check or validate that did not complete, a dropped chapter or a state reset may have left
    one).
    """
    covers = config.abs_path(ctx.cfg["paths"]["covers"])
    series = {row[0] for row in ctx.conn.execute("SELECT path FROM series_cover")}
    volume = {
        config.to_stored(ctx.cfg, config.confined_below(covers, row[0]))
        for row in ctx.conn.execute("SELECT path FROM series_volume_cover UNION SELECT path FROM volume_cover")
    }
    for folder, named in ((FOLDER, series), (VOLUME_FOLDER, volume)):
        _clean(ctx, covers / folder, named)


def _clean(ctx: workflow.Context, root: Path, named: AbstractSet[str]) -> None:
    if not root.is_dir():
        return
    cutoff = time.time() - UNNAMED_KEEP_S
    for entry in root.iterdir():
        if config.to_stored(ctx.cfg, entry) in named:
            continue
        try:
            if entry.stat().st_mtime >= cutoff:
                continue
            entry.unlink()
        except FileNotFoundError as e:
            if errors.dropped_share(e):
                raise
            continue
        except OSError as e:
            if errors.dropped_share(e):
                raise
            log.warning("intake: cannot delete %s: %s", entry, e)
            continue
        log.info("intake: deleted %s: a cover no series names", entry)
