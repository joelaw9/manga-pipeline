"""Rerunnable read-only-source converter from legacy junk_* tables to the redesign knowledge tables (Phase 2.3).

Precondition: target tables (`act_row`, `decision_key`, `decision`, `act`, `sighting`, `repeating_key`, `embedding`)
must be empty before first conversion (rerun on an already-converted database is idempotent when the source matches).

Implements Decisions 2.1-2.7 of `agent-workspace/junk-redesign/phase2/plan.md`:
- Drops global rows (D36/D60), `frame`, `cut`, `probe` (D35/D37), `band` without usable `unit.png`, and unsignable
  `block`/`piece`/`page` rows.
- Re-signs `band` rows from `decided/<images>/unit.png` via `images.signature(im)`.
- Maps `mixed_note IS NOT NULL` to `nature = 'contains junk'` (no wording key per D72); drops `'blanked'` tag (D35).
- Extracts normalized wording keys + `INTEGER` width-normalized `unit_height` from `info.json` + `unit.png` header for
  non-`contains junk` signature decisions (skipping text containing NUL bytes).
- Encodes `logo` as `found_by = 'spot'` and `badge` as `found_by = 'search'` with `infill: false` (Decision 2.7).
- Resolves final-key collisions across all active `signature`/`template` keys before inserting.
- Runs in 3 strict phases: (1) read legacy rows outside any write transaction, (2) SMB I/O outside any DB transaction,
  (3) 1 atomic write transaction with targeted `ON CONFLICT` clauses, server-side SQL for `sighting` / `embedding`,
  and a 0-keyless-decision check.
"""

import hashlib
import json
import logging
import stat
import time
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, LiteralString, NamedTuple

from PIL import Image, UnidentifiedImageError

from manga_pipeline import db, errors, images
from manga_pipeline.db import sql
from manga_pipeline.junk import badges, keys, marks, ocr

if TYPE_CHECKING:
    from manga_pipeline.replies import Json

log = logging.getLogger(__name__)

NATURE_RANK: dict[str, int] = {"content": 2, "contains junk": 1, "junk": 0}
DECIDER_RANK: dict[str, int] = {"human": 3, "claude": 2, "import": 1, "ml": 0}
CONVERTIBLE_SIG_KINDS = ("block", "piece", "page")
KEPT_TAGS = ("no-train", "reviewed")
NO_TRAIN = "no-train"
REVIEWED = "reviewed"
DEFAULT_IO_WORKERS = 16
NORMALIZED_WIDTH = ocr.WIDTH
_DROP_BY_KIND: dict[str, str] = {"frame": "frame", "cut": "legacy_cut", "probe": "probe"}


def _check_positive(name: str, value: int) -> None:
    if isinstance(value, bool) or value <= 0:
        msg = f"{name} must be a positive integer, got {value!r}"
        raise ValueError(msg)


def normalize_height(rows: int, canvas_width: int) -> int:
    """Scale a unit's row height to `NORMALIZED_WIDTH` px width (minimum 1, banker's rounding via `round`)."""
    _check_positive("rows", rows)
    _check_positive("canvas_width", canvas_width)
    return max(1, round(rows * NORMALIZED_WIDTH / canvas_width))


class ConflictRecord(NamedTuple):
    """1 active final-key collision between decisions with differing natures."""

    series_key: str
    key_kind: str
    key_md5: str
    winner_id: int
    winner_nature: str
    winner_determiner: str
    loser_id: int
    loser_nature: str
    loser_determiner: str


class ConversionReport(NamedTuple):
    """Counts and timings returned by `convert`."""

    inserted: dict[str, int]
    changed: int
    converted_decisions: int
    dropped: dict[str, int]
    band_resigned: int
    wordings_added: int
    wordings_nul_skipped: int
    info_unreadable: int
    folders_missing: int
    collisions: int
    conflicts: tuple[ConflictRecord, ...]
    watermarks_dropped: int
    disk_s: float
    db_s: float
    total_s: float


class _LegacyAct(NamedTuple):
    id: int
    command: str
    at: str
    undoes: int | None


class _LegacyDecision(NamedTuple):
    id: int
    series_key: str
    kind: str
    key: str
    verdict: str
    decider: str
    decided_at: str
    source: str | None
    superseded_by: int | None
    written_by: int | None
    retired_by: int | None
    images: str | None
    tags: tuple[str, ...]
    mixed_note: str | None


class _FolderNeed(NamedTuple):
    need_band_sig: bool
    need_wording: bool


class _FolderData(NamedTuple):
    band_sig: str | None
    band_drop: str | None
    band_size: tuple[int, int] | None
    wording: str | None
    unit_height: int | None
    wording_nul: bool
    info_unreadable: bool
    folder_missing: bool


@dataclass
class _DraftDecision:
    id: int
    series_key: str
    nature: str
    determiner: str
    tags: list[str]
    command: str | None
    found_by: str | None
    images: str | None
    decided_at: str
    written_by: int | None
    retired_by: int | None
    superseded_by: int | None
    geometry: str | None
    key_kind: str
    key_value: str
    wording: str | None
    unit_height: int | None
    was_legacy_active: bool
    was_band_resigned: bool


def _read_info_text(path: Path) -> tuple[str, bool]:
    """Read `text` from a `decided/<images>/info.json` file; return `(text, unreadable)`."""
    try:
        raw: Json = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as e:
        if errors.dropped_share(e):
            raise
        return "", False
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as e:
        if isinstance(e, OSError) and errors.is_share_error(e):
            raise
        log.warning("convert_decisions: unreadable %s: %s", path, e)
        return "", True
    if not isinstance(raw, dict):
        return "", True
    text = raw.get("text")
    return (text, False) if isinstance(text, str) else ("", False)


def _key_md5(value: str) -> str:
    return hashlib.md5(value.encode("utf-8"), usedforsecurity=False).hexdigest()


def read_band_sig(unit_path: Path) -> tuple[str | None, str | None, tuple[int, int] | None]:
    """Read a legacy band's `unit.png` and return `(sig_text, drop_reason, image_size)`."""
    try:
        with Image.open(unit_path) as im:
            band_size = im.size
            sig = images.signature(im)
    except FileNotFoundError as e:
        if errors.dropped_share(e):
            raise
        return None, "band_missing_image", None
    except (OSError, UnidentifiedImageError, ValueError) as e:
        if isinstance(e, OSError) and errors.is_share_error(e):
            raise
        log.warning("convert_decisions: unreadable band image %s: %s", unit_path, e)
        return None, "band_missing_image", None
    if images.unsignable(sig):
        return None, "band_unsignable", band_size
    return images.sig_to_str(sig), None, band_size


def _read_unit_size(unit_path: Path) -> tuple[int, int] | None:
    try:
        with Image.open(unit_path) as im:
            return im.size
    except FileNotFoundError as e:
        if errors.dropped_share(e):
            raise
        return None
    except (OSError, UnidentifiedImageError, ValueError) as e:
        if isinstance(e, OSError) and errors.is_share_error(e):
            raise
        log.warning("convert_decisions: unreadable unit header %s: %s", unit_path, e)
        return None


def _read_wording(folder_path: Path, known_size: tuple[int, int] | None) -> tuple[str | None, int | None, bool, bool]:
    text, unreadable = _read_info_text(folder_path / "info.json")
    if "\x00" in text:
        return None, None, True, unreadable
    cand = keys.wording_key(text)
    if cand is None:
        return None, None, False, unreadable
    size = _read_unit_size(folder_path / "unit.png") if known_size is None else known_size
    if size is not None and size[0] > 0 and size[1] > 0:
        return cand, normalize_height(size[1], size[0]), False, unreadable
    return None, None, False, unreadable


def _load_folder(decided_root: Path, folder: str, need: _FolderNeed) -> _FolderData:
    folder_path = decided_root / folder
    try:
        folder_path.stat()
    except FileNotFoundError as e:
        if errors.dropped_share(e):
            raise
        band_drop = "band_missing_image" if need.need_band_sig else None
        return _FolderData(
            band_sig=None,
            band_drop=band_drop,
            band_size=None,
            wording=None,
            unit_height=None,
            wording_nul=False,
            info_unreadable=False,
            folder_missing=True,
        )
    except OSError as e:
        if errors.is_share_error(e):
            raise
        log.warning("convert_decisions: unreadable folder %s: %s", folder_path, e)
        band_drop = "band_missing_image" if need.need_band_sig else None
        return _FolderData(
            band_sig=None,
            band_drop=band_drop,
            band_size=None,
            wording=None,
            unit_height=None,
            wording_nul=False,
            info_unreadable=True,
            folder_missing=False,
        )
    band_sig: str | None = None
    band_drop = None
    band_size: tuple[int, int] | None = None
    if need.need_band_sig:
        band_sig, band_drop, band_size = read_band_sig(folder_path / "unit.png")
    wording: str | None = None
    unit_height: int | None = None
    wording_nul = False
    info_unreadable = False
    if need.need_wording and not (need.need_band_sig and band_drop == "band_missing_image"):
        wording, unit_height, wording_nul, info_unreadable = _read_wording(folder_path, band_size)
    return _FolderData(
        band_sig=band_sig,
        band_drop=band_drop,
        band_size=band_size,
        wording=wording,
        unit_height=unit_height,
        wording_nul=wording_nul,
        info_unreadable=info_unreadable,
        folder_missing=False,
    )


def _initial_drop_reason(row: _LegacyDecision) -> str | None:
    if not row.series_key:
        return "global"
    if row.kind in _DROP_BY_KIND:
        return _DROP_BY_KIND[row.kind]
    if row.kind == "band":
        return "band_no_image" if row.images is None else None
    if row.kind in CONVERTIBLE_SIG_KINDS:
        return "unsignable" if images.unsignable(images.sig_from_str(row.key)) else None
    if row.kind in ("logo", "badge"):
        return None
    msg = f"unknown legacy junk_decision kind {row.kind!r} (id={row.id})"
    raise ValueError(msg)


def _read_legacy(
    conn: db.Connection,
) -> tuple[list[_LegacyAct], list[_LegacyDecision], list[tuple[int, int, str]], list[tuple[str, str]]]:
    with db.snapshot(conn):
        acts = [
            _LegacyAct(int(r[0]), str(r[1]), str(r[2]), None if r[3] is None else int(r[3]))
            for r in conn.execute("SELECT id, command, at, undoes FROM junk_act ORDER BY id")
        ]
        decisions = [
            _LegacyDecision(
                id=int(r[0]),
                series_key=str(r[1]),
                kind=str(r[2]),
                key=str(r[3]),
                verdict=str(r[4]),
                decider=str(r[5]),
                decided_at=str(r[6]),
                source=None if r[7] is None else str(r[7]),
                superseded_by=None if r[8] is None else int(r[8]),
                written_by=None if r[9] is None else int(r[9]),
                retired_by=None if r[10] is None else int(r[10]),
                images=None if r[11] is None else str(r[11]),
                tags=tuple(str(t) for t in (r[12] or ())),
                mixed_note=None if r[13] is None else str(r[13]),
            )
            for r in conn.execute(
                """SELECT id, series_key, kind, key, verdict, decider, decided_at, source,
                    superseded_by, written_by, retired_by, images, tags, mixed_note
                FROM junk_decision ORDER BY id"""
            )
        ]
        act_rows = [
            (int(r[0]), int(r[1]), str(r[2]))
            for r in conn.execute("SELECT act, decision, change FROM junk_act_row ORDER BY act, decision, change")
        ]
        watermarks = [
            (str(r[0]), str(r[1]))
            for r in conn.execute("SELECT series_key, key FROM junk_watermark ORDER BY series_key, key")
        ]
    return acts, decisions, act_rows, watermarks


def _folder_needs(candidates: Iterable[_LegacyDecision]) -> dict[str, _FolderNeed]:
    band_folders: set[str] = set()
    wording_folders: set[str] = set()
    for row in candidates:
        if row.images is None:
            continue
        if row.kind == "band":
            band_folders.add(row.images)
        if row.kind in (*CONVERTIBLE_SIG_KINDS, "band") and row.mixed_note is None:
            wording_folders.add(row.images)
    return {
        folder: _FolderNeed(folder in band_folders, folder in wording_folders)
        for folder in sorted(band_folders | wording_folders)
    }


def _check_decided_root(decided_root: Path) -> None:
    st = decided_root.stat()
    if not stat.S_ISDIR(st.st_mode):
        msg = f"decided_root is not a directory: {decided_root}"
        raise NotADirectoryError(msg)


def _check_decided_populated(decided_root: Path, needs: Iterable[str]) -> None:
    needed = list(needs)
    if not needed:
        return
    for folder in needed:
        try:
            (decided_root / folder).stat()
        except FileNotFoundError as e:
            if errors.dropped_share(e):
                raise
        except OSError as e:
            if errors.is_share_error(e):
                raise
        else:
            return
    msg = f"none of {len(needed)} needed folders exist under {decided_root}"
    raise FileNotFoundError(msg)


def _fetch_folders(decided_root: Path, needs: dict[str, _FolderNeed], io_workers: int) -> dict[str, _FolderData]:
    if not needs:
        return {}
    items = list(needs.items())
    if io_workers <= 1 or len(items) == 1:
        return {folder: _load_folder(decided_root, folder, need) for folder, need in items}

    pool = ThreadPoolExecutor(max_workers=io_workers)
    try:
        futures = [pool.submit(_load_folder, decided_root, folder, need) for folder, need in items]
        results = [f.result() for f in futures]
    except BaseException:
        pool.shutdown(wait=True, cancel_futures=True)
        raise
    else:
        pool.shutdown(wait=True)
    return {folder: data for (folder, _), data in zip(items, results, strict=True)}


def _nature_and_tags(row: _LegacyDecision) -> tuple[str, list[str]]:
    if row.mixed_note is not None:
        nature = "contains junk"
    elif row.verdict == "junk":
        nature = "junk"
    else:
        nature = "content"
    if row.decider == "ml" and nature != "junk":
        msg = f"legacy ml decision {row.id} has nature {nature!r}; ml decisions must be 'junk'"
        raise ValueError(msg)
    tags = [t for t in KEPT_TAGS if t in row.tags and not (t == NO_TRAIN and row.decider == "ml")]
    return nature, tags


def _encode_template(row: _LegacyDecision) -> tuple[str, str, str | None]:
    if row.kind == "logo":
        marks.Template.from_key(row.key)
        return "spot", row.key, None
    badge = badges.Badge.from_key(row.key)
    png_b64 = row.key.split("|", 1)[0]
    geom = {
        "kind": "paint",
        "fill": list(badge.fill) if badge.fill is not None else None,
        "shape": badge.shape,
        "infill": False,
    }
    return "search", f"{png_b64}|{badge.width}", json.dumps(geom, separators=(",", ":"))


def _build_drafts(
    candidates: Sequence[_LegacyDecision],
    folder_data: dict[str, _FolderData],
    dropped: dict[str, int],
) -> tuple[dict[int, _DraftDecision], int]:
    drafts: dict[int, _DraftDecision] = {}
    wordings_nul_skipped = 0
    for row in candidates:
        nature, tags = _nature_and_tags(row)
        found_by: str | None = None
        geometry: str | None = None
        key_kind = "signature"
        key_value = row.key
        wording: str | None = None
        unit_height: int | None = None
        was_band = False

        if row.kind == "band":
            if row.images is None:
                dropped["band_no_image"] = dropped.get("band_no_image", 0) + 1
                continue
            info = folder_data[row.images]
            if info.band_drop is not None or info.band_sig is None:
                reason = info.band_drop or "band_missing_image"
                dropped[reason] = dropped.get(reason, 0) + 1
                continue
            key_value = info.band_sig
            was_band = True
        elif row.kind in ("logo", "badge"):
            key_kind = "template"
            found_by, key_value, geometry = _encode_template(row)

        if key_kind == "signature" and nature != "contains junk" and row.images is not None:
            info = folder_data[row.images]
            if info.wording_nul:
                wordings_nul_skipped += 1
            elif info.wording is not None and info.unit_height is not None:
                wording = info.wording
                unit_height = info.unit_height

        drafts[row.id] = _DraftDecision(
            id=row.id,
            series_key=row.series_key,
            nature=nature,
            determiner=row.decider,
            tags=tags,
            command=row.source,
            found_by=found_by,
            images=row.images,
            decided_at=row.decided_at,
            written_by=row.written_by,
            retired_by=row.retired_by,
            superseded_by=row.superseded_by,
            geometry=geometry,
            key_kind=key_kind,
            key_value=key_value,
            wording=wording,
            unit_height=unit_height,
            was_legacy_active=(row.superseded_by is None and row.retired_by is None),
            was_band_resigned=was_band,
        )
    return drafts, wordings_nul_skipped


def _winner_rank(d: _DraftDecision) -> tuple[bool, int, int, bool, str, int]:
    return (
        d.determiner == "human",
        NATURE_RANK[d.nature],
        DECIDER_RANK[d.determiner],
        d.images is not None,
        d.decided_at,
        d.id,
    )


def _resolve_collisions(drafts: dict[int, _DraftDecision]) -> tuple[int, list[ConflictRecord]]:
    groups: dict[tuple[str, str, str], list[_DraftDecision]] = {}
    for d in drafts.values():
        if not d.was_legacy_active or d.key_kind not in ("signature", "template"):
            continue
        k = (d.series_key, d.key_kind, _key_md5(d.key_value))
        groups.setdefault(k, []).append(d)

    collisions = 0
    conflicts: list[ConflictRecord] = []
    for (sk, kk, kmd5), group in sorted(groups.items()):
        if len(group) <= 1:
            continue
        collisions += 1
        winner = max(group, key=_winner_rank)
        losers = [d for d in group if d.id != winner.id]
        merged_tags = set(winner.tags)
        for loser in losers:
            if NO_TRAIN in loser.tags and winner.determiner != "ml":
                merged_tags.add(NO_TRAIN)
            if REVIEWED in loser.tags and loser.nature == winner.nature:
                merged_tags.add(REVIEWED)
            loser.superseded_by = winner.id
            if loser.nature != winner.nature:
                conflicts.append(
                    ConflictRecord(
                        series_key=sk,
                        key_kind=kk,
                        key_md5=kmd5,
                        winner_id=winner.id,
                        winner_nature=winner.nature,
                        winner_determiner=winner.determiner,
                        loser_id=loser.id,
                        loser_nature=loser.nature,
                        loser_determiner=loser.determiner,
                    )
                )
        winner.tags = [t for t in KEPT_TAGS if t in merged_tags]
    return collisions, conflicts


def _close_superseded_by(
    drafts: dict[int, _DraftDecision],
    legacy_superseded: dict[int, int | None],
    dropped: dict[str, int],
) -> None:
    """Resolve any `superseded_by` targeting a dropped row to the first kept ancestor, else drop the row."""
    changed = True
    while changed:
        changed = False
        for dec_id in list(drafts):
            target = drafts[dec_id].superseded_by
            if target is None or target in drafts:
                continue
            seen: set[int] = {dec_id}
            cur: int | None = target
            while cur is not None and cur not in drafts and cur not in seen:
                seen.add(cur)
                cur = legacy_superseded.get(cur)
            if cur is not None and cur in drafts and cur != dec_id:
                drafts[dec_id].superseded_by = cur
            else:
                del drafts[dec_id]
                dropped["dropped_superseder"] = dropped.get("dropped_superseder", 0) + 1
                changed = True


def _close_acts(
    acts: Sequence[_LegacyAct],
    act_rows: Sequence[tuple[int, int, str]],
    drafts: dict[int, _DraftDecision],
) -> tuple[list[_LegacyAct], list[tuple[int, int, str]]]:
    act_by_id = {a.id: a for a in acts}
    kept_act_rows = [(a, d, c) for a, d, c in act_rows if d in drafts and a in act_by_id]
    needed: set[int] = {a for a, _, _ in kept_act_rows}
    for d in drafts.values():
        if d.written_by is not None and d.written_by in act_by_id:
            needed.add(d.written_by)
        if d.retired_by is not None and d.retired_by in act_by_id:
            needed.add(d.retired_by)
    stack = list(needed)
    while stack:
        aid = stack.pop()
        undoes = act_by_id[aid].undoes
        if undoes is not None and undoes in act_by_id and undoes not in needed:
            needed.add(undoes)
            stack.append(undoes)
    kept_acts = [a for a in acts if a.id in needed]
    return kept_acts, kept_act_rows


def _filter_watermarks(watermarks: Sequence[tuple[str, str]]) -> tuple[list[tuple[str, str]], int]:
    kept: list[tuple[str, str]] = []
    dropped = 0
    for sk, key in watermarks:
        if not sk or images.unsignable(images.sig_from_str(key)):
            dropped += 1
            continue
        kept.append((sk, key))
    return kept, dropped


def _copy_rows(conn: db.Connection, copy_sql: LiteralString, rows: Iterable[tuple[object, ...]]) -> None:
    with conn.cursor().copy(copy_sql) as copy:
        for row in rows:
            copy.write_row(row)


class _PreparedWrite(NamedTuple):
    kept_acts: Sequence[_LegacyAct]
    drafts: dict[int, _DraftDecision]
    kept_act_rows: Sequence[tuple[int, int, str]]
    kept_watermarks: Sequence[tuple[str, str]]


_VERIFY_CHECKS: tuple[tuple[str, LiteralString], ...] = (
    (
        "act",
        """SELECT count(*) FROM _conv_act c JOIN act t USING (id)
        WHERE (c.command, c.at, c.undoes) IS DISTINCT FROM (t.command, t.at, t.undoes)""",
    ),
    (
        "decision",
        """SELECT count(*) FROM _conv_decision c JOIN decision t USING (id)
        WHERE (c.series_key, c.nature, c.determiner, c.tags, c.command, c.found_by, c.images,
               c.decided_at, c.written_by, c.retired_by, c.superseded_by, c.active, c.geometry)
              IS DISTINCT FROM
              (t.series_key, t.nature, t.determiner, t.tags, t.command, t.found_by, t.images,
               t.decided_at, t.written_by, t.retired_by, t.superseded_by, t.active, t.geometry)""",
    ),
    (
        "decision_key",
        """SELECT count(*) FROM _conv_key c
        JOIN decision_key t
          ON t.decision_id = c.decision_id AND t.key_kind = c.key_kind AND md5(t.key_value) = md5(c.key_value)
        WHERE (c.series_key, c.active, c.key_value, c.unit_height)
              IS DISTINCT FROM
              (t.series_key, t.active, t.key_value, t.unit_height)""",
    ),
    (
        "sighting",
        """SELECT count(*) FROM junk_seen s
        JOIN sighting t
          ON t.series_key = s.series_key AND t.key_kind = 'signature'
         AND md5(t.key_value) = md5(s.key) AND t.identity = s.identity
        WHERE s.series_key <> '' AND s.kind IN ('block', 'page') AND t.key_value IS DISTINCT FROM s.key""",
    ),
    (
        "repeating_key",
        """SELECT count(*) FROM _conv_watermark w
        JOIN repeating_key t
          ON t.series_key = w.series_key AND t.key_kind = 'signature' AND md5(t.key_value) = md5(w.key_value)
        WHERE t.key_value IS DISTINCT FROM w.key_value""",
    ),
    (
        "embedding",
        """SELECT count(*) FROM junk_decision_embedding e
        JOIN embedding t ON t.images = e.images AND t.model_sha = e.clip_sha256
        WHERE EXISTS (SELECT 1 FROM _conv_decision d WHERE d.images = e.images)
          AND t.embedding IS DISTINCT FROM e.embedding""",
    ),
)

_VERIFY_COUNTS: tuple[tuple[str, LiteralString, LiteralString], ...] = (
    ("act", "SELECT count(*) FROM act", "SELECT count(*) FROM _conv_act"),
    ("decision", "SELECT count(*) FROM decision", "SELECT count(*) FROM _conv_decision"),
    ("decision_key", "SELECT count(*) FROM decision_key", "SELECT count(*) FROM _conv_key"),
    ("act_row", "SELECT count(*) FROM act_row", "SELECT count(*) FROM _conv_act_row"),
    (
        "sighting",
        "SELECT count(*) FROM sighting",
        """SELECT count(*) FROM (
            SELECT DISTINCT series_key, identity, md5(key) FROM junk_seen
            WHERE series_key <> '' AND kind IN ('block', 'page')
        ) s""",
    ),
    (
        "repeating_key",
        "SELECT count(*) FROM repeating_key",
        "SELECT count(*) FROM (SELECT DISTINCT series_key, md5(key_value) FROM _conv_watermark) w",
    ),
    (
        "embedding",
        "SELECT count(*) FROM embedding",
        """SELECT count(*) FROM (
            SELECT DISTINCT e.images, e.clip_sha256 FROM junk_decision_embedding e
            WHERE EXISTS (SELECT 1 FROM _conv_decision d WHERE d.images = e.images)
        ) s""",
    ),
)


def _verify_matches(conn: db.Connection) -> None:
    """Assert target tables exactly equal the computed conversion; roll back on any drift."""
    problems: list[str] = []
    for table, actual_sql, expected_sql in _VERIFY_COUNTS:
        actual = int(db.one_row(conn, actual_sql)[0])
        expected = int(db.one_row(conn, expected_sql)[0])
        if actual != expected:
            problems.append(f"{table} count {actual} != expected {expected}")
    for table, diff_sql in _VERIFY_CHECKS:
        diffs = int(db.one_row(conn, diff_sql)[0])
        if diffs:
            problems.append(f"{table} value drift ({diffs} row(s))")
    if problems:
        msg = (
            "conversion target tables do not match legacy source "
            "(ensure act_row, decision_key, decision, act, sighting, repeating_key, embedding are empty "
            "before first conversion): " + "; ".join(problems)
        )
        raise RuntimeError(msg)


def _advance_sequences(conn: db.Connection) -> None:
    for table in ("act", "decision"):
        max_id = db.one_row(conn, sql.SQL("SELECT max(id) FROM {}").format(sql.Identifier(table)))[0]
        if max_id is None:
            continue
        seq_name = str(db.one_row(conn, "SELECT pg_get_serial_sequence(%s, 'id')", (table,))[0])
        last_val = db.one_row(
            conn,
            """SELECT last_value FROM pg_sequences
            WHERE (quote_ident(schemaname) || '.' || quote_ident(sequencename))::regclass = %s::regclass""",
            (seq_name,),
        )[0]
        target = max(int(max_id), int(last_val) if last_val is not None else 0)
        conn.execute("SELECT setval(%s, %s, true)", (seq_name, target))


def _check_wording_conflicts(conn: db.Connection) -> None:
    rows = conn.execute(
        """SELECT c.decision_id, t.key_value, c.key_value
        FROM _conv_key c
        JOIN decision_key t ON t.decision_id = c.decision_id AND t.key_kind = 'wording'
        WHERE c.key_kind = 'wording' AND md5(t.key_value) <> md5(c.key_value)
        ORDER BY c.decision_id
        LIMIT 10"""
    ).fetchall()
    if rows:
        sample = "; ".join(f"decision {int(r[0])}: existing={r[1]!r} vs incoming={r[2]!r}" for r in rows)
        msg = f"wording key conflict with existing decision_key row(s): {sample}"
        raise RuntimeError(msg)


def _write_all(
    conn: db.Connection,
    prepared: _PreparedWrite,
    *,
    on_commit: Callable[[db.Connection], None] | None = None,
) -> dict[str, int]:
    kept_acts, drafts, kept_act_rows, kept_watermarks = prepared
    inserted: dict[str, int] = {}
    with db.transaction(conn):
        conn.execute(
            """CREATE TEMP TABLE _conv_act (
                id BIGINT, command TEXT, at TEXT, undoes BIGINT
            ) ON COMMIT DROP"""
        )
        conn.execute(
            """CREATE TEMP TABLE _conv_decision (
                id BIGINT, series_key TEXT, nature TEXT, determiner TEXT, tags TEXT[],
                command TEXT, found_by TEXT, images TEXT, decided_at TEXT,
                written_by BIGINT, retired_by BIGINT, superseded_by BIGINT,
                active BOOLEAN, geometry TEXT
            ) ON COMMIT DROP"""
        )
        conn.execute(
            """CREATE TEMP TABLE _conv_key (
                decision_id BIGINT, series_key TEXT, active BOOLEAN,
                key_kind TEXT, key_value TEXT, unit_height INTEGER
            ) ON COMMIT DROP"""
        )
        conn.execute(
            """CREATE TEMP TABLE _conv_act_row (
                act BIGINT, decision BIGINT, change TEXT
            ) ON COMMIT DROP"""
        )
        conn.execute(
            """CREATE TEMP TABLE _conv_watermark (
                series_key TEXT, key_value TEXT
            ) ON COMMIT DROP"""
        )

        _copy_rows(
            conn,
            "COPY _conv_act (id, command, at, undoes) FROM STDIN",
            ((a.id, a.command, a.at, a.undoes) for a in kept_acts),
        )
        _copy_rows(
            conn,
            """COPY _conv_decision (
                id, series_key, nature, determiner, tags, command, found_by, images,
                decided_at, written_by, retired_by, superseded_by, active, geometry
            ) FROM STDIN""",
            (
                (
                    d.id,
                    d.series_key,
                    d.nature,
                    d.determiner,
                    d.tags,
                    d.command,
                    d.found_by,
                    d.images,
                    d.decided_at,
                    d.written_by,
                    d.retired_by,
                    d.superseded_by,
                    (d.superseded_by is None and d.retired_by is None),
                    d.geometry,
                )
                for d in sorted(drafts.values(), key=lambda x: x.id)
            ),
        )
        key_rows: list[tuple[object, ...]] = []
        for d in sorted(drafts.values(), key=lambda x: x.id):
            active = d.superseded_by is None and d.retired_by is None
            key_rows.append((d.id, d.series_key, active, d.key_kind, d.key_value, None))
            if d.wording is not None and d.unit_height is not None:
                key_rows.append((d.id, d.series_key, active, "wording", d.wording, d.unit_height))
        _copy_rows(
            conn,
            "COPY _conv_key (decision_id, series_key, active, key_kind, key_value, unit_height) FROM STDIN",
            key_rows,
        )
        _copy_rows(
            conn,
            "COPY _conv_act_row (act, decision, change) FROM STDIN",
            ((a, d, c) for a, d, c in kept_act_rows),
        )
        _copy_rows(
            conn,
            "COPY _conv_watermark (series_key, key_value) FROM STDIN",
            ((sk, k) for sk, k in kept_watermarks),
        )

        inserted["act"] = conn.execute(
            """INSERT INTO act (id, command, at, undoes)
            SELECT id, command, at, undoes FROM _conv_act ORDER BY id
            ON CONFLICT (id) DO NOTHING"""
        ).rowcount
        inserted["decision"] = conn.execute(
            """INSERT INTO decision (
                id, series_key, nature, determiner, tags, command, found_by, images,
                decided_at, written_by, retired_by, superseded_by, active, geometry
            )
            SELECT id, series_key, nature, determiner, tags, command, found_by, images,
                decided_at, written_by, retired_by, superseded_by, active, geometry
            FROM _conv_decision ORDER BY id
            ON CONFLICT (id) DO NOTHING"""
        ).rowcount
        _check_wording_conflicts(conn)
        # Targeted strictly at decision_key_per_decision so any unexpected active-unit clash fails loudly.
        inserted["decision_key"] = conn.execute(
            """INSERT INTO decision_key (decision_id, series_key, active, key_kind, key_value, unit_height)
            SELECT decision_id, series_key, active, key_kind, key_value, unit_height FROM _conv_key
            ON CONFLICT (decision_id, key_kind, md5(key_value)) DO NOTHING"""
        ).rowcount
        inserted["act_row"] = conn.execute(
            """INSERT INTO act_row (act, decision, change)
            SELECT act, decision, change FROM _conv_act_row
            ON CONFLICT (act, decision, change) DO NOTHING"""
        ).rowcount
        inserted["sighting"] = conn.execute(
            """INSERT INTO sighting (series_key, identity, key_kind, key_value)
            SELECT series_key, identity, 'signature', key FROM junk_seen
            WHERE series_key <> '' AND kind IN ('block', 'page')
            ON CONFLICT (series_key, key_kind, md5(key_value), identity) DO NOTHING"""
        ).rowcount
        inserted["repeating_key"] = conn.execute(
            """INSERT INTO repeating_key (series_key, key_kind, key_value)
            SELECT series_key, 'signature', key_value FROM _conv_watermark
            ON CONFLICT (series_key, key_kind, md5(key_value)) DO NOTHING"""
        ).rowcount
        inserted["embedding"] = conn.execute(
            """INSERT INTO embedding (images, model_sha, embedding)
            SELECT e.images, e.clip_sha256, e.embedding FROM junk_decision_embedding e
            WHERE EXISTS (SELECT 1 FROM decision d WHERE d.images = e.images)
            ON CONFLICT (images, model_sha) DO NOTHING"""
        ).rowcount

        _verify_matches(conn)
        _advance_sequences(conn)

        keyless = int(
            db.one_row(
                conn,
                """SELECT count(*) FROM decision d
                WHERE NOT EXISTS (
                    SELECT 1 FROM decision_key k
                    WHERE k.decision_id = d.id AND k.key_kind IN ('signature', 'template')
                )""",
            )[0]
        )
        if keyless:
            msg = f"conversion produced {keyless} keyless decision(s)"
            raise RuntimeError(msg)
        if on_commit is not None:
            on_commit(conn)
    return inserted


def convert(
    conn: db.Connection,
    decided_root: Path,
    *,
    io_workers: int = DEFAULT_IO_WORKERS,
    on_commit: Callable[[db.Connection], None] | None = None,
) -> ConversionReport:
    """Convert legacy `junk_*` knowledge into the redesign knowledge tables without writing legacy tables.

    Target tables (`act_row`, `decision_key`, `decision`, `act`, `sighting`, `repeating_key`, `embedding`) should be
    empty before first conversion; rerunning against the same legacy source is idempotent. If `on_commit` is given, it
    runs inside the single write transaction immediately before `COMMIT`.
    """
    if io_workers <= 0:
        msg = f"io_workers must be positive, got {io_workers}"
        raise ValueError(msg)
    if db.in_transaction(conn):
        msg = "convert must be called outside a transaction so SMB I/O never holds the write lock"
        raise RuntimeError(msg)
    _check_decided_root(decided_root)

    t0 = time.monotonic()
    acts, decisions, act_rows, watermarks = _read_legacy(conn)
    legacy_superseded = {r.id: r.superseded_by for r in decisions}

    dropped: dict[str, int] = {}
    candidates: list[_LegacyDecision] = []
    for row in decisions:
        reason = _initial_drop_reason(row)
        if reason is not None:
            dropped[reason] = dropped.get(reason, 0) + 1
        else:
            candidates.append(row)

    t_disk0 = time.monotonic()
    needs = _folder_needs(candidates)
    _check_decided_populated(decided_root, needs)
    folder_data = _fetch_folders(decided_root, needs, io_workers)
    disk_s = time.monotonic() - t_disk0

    drafts, wordings_nul_skipped = _build_drafts(candidates, folder_data, dropped)
    collisions, conflicts = _resolve_collisions(drafts)
    _close_superseded_by(drafts, legacy_superseded, dropped)
    band_resigned = sum(1 for d in drafts.values() if d.was_band_resigned)
    wordings_added = sum(1 for d in drafts.values() if d.wording is not None)
    info_unreadable = sum(1 for fd in folder_data.values() if fd.info_unreadable)
    folders_missing = sum(1 for fd in folder_data.values() if fd.folder_missing)
    kept_acts, kept_act_rows = _close_acts(acts, act_rows, drafts)
    kept_watermarks, watermarks_dropped = _filter_watermarks(watermarks)

    t_db0 = time.monotonic()
    inserted = _write_all(conn, _PreparedWrite(kept_acts, drafts, kept_act_rows, kept_watermarks), on_commit=on_commit)
    db_s = time.monotonic() - t_db0
    total_s = time.monotonic() - t0
    return ConversionReport(
        inserted=inserted,
        changed=sum(inserted.values()),
        converted_decisions=len(drafts),
        dropped=dropped,
        band_resigned=band_resigned,
        wordings_added=wordings_added,
        wordings_nul_skipped=wordings_nul_skipped,
        info_unreadable=info_unreadable,
        folders_missing=folders_missing,
        collisions=collisions,
        conflicts=tuple(conflicts),
        watermarks_dropped=watermarks_dropped,
        disk_s=disk_s,
        db_s=db_s,
        total_s=total_s,
    )
