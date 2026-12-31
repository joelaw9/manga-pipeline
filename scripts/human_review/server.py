"""The review tool's server: the list of every active junk decision, read live.

    python -m scripts.human_review.server [--bind 127.0.0.1] [--port 8765] [--allow-host HOST:PORT]... [--config PATH]

Binds 127.0.0.1 unless --bind names another IPv4 address (the LXC binds 0.0.0.0). Bound beyond
loopback it needs review.token (at least TOKEN_MIN URL-safe characters). With a token, GET /?token=T sets it as an
HttpOnly, SameSite=Strict cookie and redirects to /; every other request needs that cookie, else 401. A request's Host
must be 127.0.0.1:PORT, localhost:PORT or an --allow-host value. No query string is ever logged. 1 daemon thread
refreshes the map
(refresh.py): a full pass at start, then a tick every REFRESH_MIN when the store or the sightings moved. The list reads
the active decisions live in 1 snapshot per request and joins the last refresh's stats by unit. An OK is the decision's
reviewed tag, written in place in 1 write transaction (reviewed.py); Later and a note are kept in
<paths.review>/marks.json (marks.py). Staged Queue decisions, Decisions acts (retire, flip, labels, feedback tags,
no-train), and Marks (ok, later, clear + note) apply in 1 batch through POST /api/apply (batch_apply.py); Undo runs
immediately through POST /api/undo. It writes nothing else to the
database and never applies a schema step (db.open_database, builds=False). A 2nd daemon thread scores the units with
images (score.py, the 1 writer of <paths.review>/ml_scores.json); a POST recovers a unit's images (recover.py, then
scores it) or translates its text (translate.py); a background run recovers up to PRECACHE_MAX units, 1 at a time.
The Queue tab (junk_queue.py) lists the open junk candidates and the junk-stage needs_human chapters
and makes ready again the chapters a decision frees. The
Status tab reads the pipeline's state, read only (dashboard.py: /api/status, /api/status/ml,
/api/status/charts/<range>, and /api/reach); its controls (POST /api/status/<pause|stop|resume|rebuild>)
pause, stop and resume the automation in-process as `state pause [--stop-runs]` and `state resume` do, and rebuild
chosen files in chunks through `rewrite rebuild` (dashboard.Controls). A batch link
names decision ids; POST /api/units resolves them, any state, to units, read only.

Stale code or settings: at start it records the schema steps it was loaded with, the fleet version the database stores
(the start is refused when that version is not this program's: fleet.problem) and a digest of the shared settings (the
start is refused when one changed since they were loaded); before each refresh and each act it reads them again and
ends the process on any difference, the act not run: exit 1, so systemd (Restart=on-failure) starts the code now on
disk with the settings now stored.

Exit 2: refused (a bind beyond loopback with no token or a short one; a token with other than URL-safe characters; an
--allow-host value that is no host:port; paths.review under a folder the program empties or scans; the database's
fleet version not this program's; a shared setting changed during the start; a marks.json, ml_scores.json or
translations.json that is no such file).
"""

import argparse
import concurrent.futures
import hmac
import ipaddress
import json
import logging
import secrets
import sys
import threading
import time
from collections.abc import Callable, Iterable, Mapping
from contextlib import closing
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import TypeIs, cast, override
from urllib.parse import parse_qs, urlparse, urlsplit

from manga_pipeline import config, db, errors, fleet, logs, settings
from manga_pipeline.clients import http, kavita
from manga_pipeline.junk import (
    decision_store,
    dossier_store,
    ml_scorer,
    ocr,
    question_store,
    reach,
    redecide,
    resolver_store,
)
from scripts.human_review import (
    batch_apply,
    dashboard,
    junk_queue,
    marks,
    recover,
    refresh,
    score,
    translate,
)

log = logging.getLogger("manga_pipeline.human_review")  # under the package logger: logs.setup's handlers

REFRESH_MIN = 15
PORT = 8765
HOST = "127.0.0.1"
TOKEN_MIN = 32  # characters a token needs when the server is bound beyond loopback
TOKEN_CHARS = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_")  # secrets.token_urlsafe's
COOKIE = "review_token"
COOKIE_AGE = 400 * 24 * 3600  # seconds: the longest a browser keeps a cookie
IMAGE_CACHE_CONTROL = "private, max-age=3600"
INDEX = Path(__file__).with_name("index.html")
TEXT_SHOWN = 120  # OCR text characters the list carries for search
TEXT_READ_WORKERS = 16  # concurrent info.json reads over SMB during refresh
TOP_SHOWN = 3  # series names the list carries per item
PRECACHE_MAX = 50  # units 1 background recovery run takes
# Folders the program empties, purges, scans or lists: paths.review must not be in one.
NOT_UNDER = ("staging", "scratch", "candidates", "retention", "library", "downloads")
LIST = db.sql.SQL(
    """SELECT d.id, d.series_key, d.nature, d.determiner, d.subject, d.origin, d.tags, d.command,
        d.found_by, d.resolves, d.images, d.decided_at, d.written_by, d.geometry,
        pk.key_kind, md5(pk.key_value) AS digest
    FROM decision d
    LEFT JOIN LATERAL (
        SELECT dk.key_kind, dk.key_value FROM decision_key dk
        WHERE dk.decision_id = d.id AND dk.active
        ORDER BY CASE dk.key_kind WHEN 'signature' THEN 0 WHEN 'template' THEN 1 ELSE 2 END, dk.key_value
        LIMIT 1
    ) pk ON TRUE
    WHERE d.{} ORDER BY d.id"""
).format(decision_store.ACTIVE)
ACTIVE_ROW = db.sql.SQL(
    """SELECT d.id, d.series_key, d.nature, d.determiner, pk.key_kind, pk.key_value
    FROM decision d
    LEFT JOIN LATERAL (
        SELECT dk.key_kind, dk.key_value FROM decision_key dk
        WHERE dk.decision_id = d.id AND dk.active
        ORDER BY CASE dk.key_kind WHEN 'signature' THEN 0 WHEN 'template' THEN 1 ELSE 2 END, dk.key_value
        LIMIT 1
    ) pk ON TRUE
    WHERE d.series_key = %s AND pk.key_kind = %s AND md5(pk.key_value) = %s AND d.{}"""
).format(decision_store.ACTIVE)
UNIT_ROWS = """SELECT d.id, d.nature, d.determiner, d.subject, d.origin, d.decided_at, d.command,
        d.written_by, d.superseded_by, d.retired_by, d.tags, d.images
    FROM decision d
    WHERE d.id IN (
        SELECT dk.decision_id FROM decision_key dk
        WHERE dk.series_key = %s AND dk.key_kind = %s AND md5(dk.key_value) = %s
    )
    ORDER BY d.id"""
CHAPTER_FILE = """SELECT s.name, s.kavita_library_id, s.kavita_series_id, pf.library_path
    FROM series s
    LEFT JOIN chapter c ON c.series_id = s.id AND c.identity = %s
    LEFT JOIN published_file pf
        ON pf.series_id = s.id
       AND pf.state = 'confirmed'
       AND (pf.id = c.published_file_id OR pf.identity = %s)
    WHERE s.rules_key = %s
    ORDER BY (pf.id = c.published_file_id) DESC NULLS LAST, pf.id DESC NULLS LAST
    LIMIT 1"""
WATCH = """SELECT (SELECT count(*) FROM sighting),
    (SELECT value FROM meta WHERE key = %s),
    (SELECT string_agg(name, ',' ORDER BY name) FROM schema_step),
    (SELECT md5(json_object_agg(key, value ORDER BY key)::text) FROM setting),
    (SELECT max(id) FROM decision), (SELECT max(id) FROM act),
    (SELECT count(*) FROM published_file WHERE state = 'confirmed' AND junk_dossier IS NOT NULL),
    (SELECT coalesce(sum(junk_dossier), 0) FROM published_file WHERE state = 'confirmed'),
    (SELECT coalesce(max(junk_dossier), 0) FROM published_file WHERE state = 'confirmed')"""
CODE = """SELECT (SELECT value FROM meta WHERE key = %s),
    (SELECT string_agg(name, ',' ORDER BY name) FROM schema_step),
    (SELECT md5(json_object_agg(key, value ORDER BY key)::text) FROM setting)"""
UNITS_MAX = 20000
MAX_BODY_BYTES = 16 * 1024 * 1024
STALE_CODE_MESSAGE = "the database holds newer code: the server stops for it; act again once it runs that code"

type Json = bool | int | float | str | list["Json"] | dict[str, "Json"] | None


class RefusedError(Exception):
    """The server cannot start as configured (exit 2)."""


def check_folder(cfg: config.Config) -> Path:
    """Return paths.review; RefusedError when it is in (or is) a folder the program empties, purges, scans or lists."""
    review = config.abs_path(cfg["paths"]["review"]).resolve()
    for name in NOT_UNDER:
        other = config.abs_path(cfg["paths"][name]).resolve()
        if review.is_relative_to(other):
            msg = f"paths.review {review} is in paths.{name} ({other}), which the program empties or scans"
            raise RefusedError(msg)
    return review


def check_access(
    cfg: config.Config, bind: ipaddress.IPv4Address, allow: list[str]
) -> tuple[str | None, frozenset[str]]:
    """Return the token (None: no auth) and the --allow-host values; RefusedError when the access is not safe or clear.

    Refused: a bind beyond loopback with no token or one under TOKEN_MIN characters, a token with other than URL-safe
    characters (it is the cookie's value), an --allow-host value that is no host:port.
    """
    token = cast("object", cfg["review"]["token"])  # the loader lets a secret's value be any type
    if token is not None and not isinstance(token, str):
        msg = "review.token is no text"
        raise RefusedError(msg)
    if not bind.is_loopback and (token is None or len(token) < TOKEN_MIN):
        msg = (
            f"bound to {bind}, beyond loopback: set review.token (MANGA_PIPELINE_REVIEW_TOKEN), {TOKEN_MIN}+ characters"
        )
        raise RefusedError(msg)
    if token is not None and not set(token) <= TOKEN_CHARS:
        msg = "review.token holds other than A-Z, a-z, 0-9, - and _ (make one with secrets.token_urlsafe(32))"
        raise RefusedError(msg)
    for value in allow:
        try:
            parts = urlsplit(f"//{value}")
            ok = bool(parts.hostname) and parts.port is not None and parts.netloc == value
        except ValueError:
            ok = False
        if not ok:
            msg = f"--allow-host {value!r} is no host:port"
            raise RefusedError(msg)
    return token, frozenset(v.lower() for v in allow)  # a Host is matched case-blind


@dataclass
class Result:
    """The last refresh's output: per-decision stats, OCR texts by folder, twins, and timestamps."""

    stats: dict[int, refresh.Stats] = field(default_factory=dict[int, refresh.Stats])
    resolutions: dict[int, dict[str, int]] = field(default_factory=dict[int, dict[str, int]])
    texts: dict[str, str] = field(default_factory=dict[str, str])
    twins: dict[int, str] = field(default_factory=dict[int, str])
    baseline: int = 0
    judged_units: int = 0
    done: bool = False
    at: str = ""
    error: str = ""


def _is_obj_dict(value: object) -> TypeIs[dict[object, object]]:
    return isinstance(value, dict)


# A legacy `info.json` holds `kind`, `reason` and `text`, and no `unit_kind`.
def _read_legacy_info(dest: Path) -> tuple[str, str] | None:
    """Return `(text, reason)` from a legacy `info.json` (`kind` != cut/paint), else None."""
    try:
        raw: object = json.loads((dest / "info.json").read_bytes())
    except (OSError, ValueError):
        return None
    if not _is_obj_dict(raw):
        return None
    if "unit_kind" in raw or raw.get("kind") in (None, "cut", "paint"):
        return None
    text = raw.get("text")
    if not isinstance(text, str):
        return None
    reason = raw.get("reason")
    return text, (reason if isinstance(reason, str) else "")


def _read_info(dest: Path) -> tuple[str, str] | None:
    """Return `(text, reason)` from a `QuestionInfo`, `DecidedInfo`, or legacy `info.json`, else None."""
    try:
        read = question_store.read_info(dest)
    except OSError:
        return None
    except ValueError:
        return _read_legacy_info(dest)
    if "unit_kind" in read:
        return read["text"], "; ".join(read["reasons"])
    return "", read["command"]


def _read_text(root: Path, folder: str) -> str:
    """Return the OCR text of a decision's kept images (info.json), '' when there is none or it is unreadable."""
    for base in (root / question_store.DECIDED, root):
        got = _read_info(base / folder)
        if got is not None:
            return got[0]
    return ""


def read_texts(root: Path, folders: Iterable[str], known: Mapping[str, str]) -> tuple[dict[str, str], int]:
    """Return `(texts_by_folder, newly_read_count)` for unique `folders`, reading uncached folders in parallel."""
    unique = list(dict.fromkeys(folders))
    out = {f: known[f] for f in unique if f in known}
    missing = [f for f in unique if f not in known]
    if len(missing) == 1:
        f = missing[0]
        out[f] = _read_text(root, f)
    elif missing:

        def read_one(name: str) -> str:
            return _read_text(root, name)

        with concurrent.futures.ThreadPoolExecutor(max_workers=min(TEXT_READ_WORKERS, len(missing))) as pool:
            out.update(zip(missing, pool.map(read_one, missing), strict=True))
    return out, len(missing)


def _subject_disagrees(nature: str, subject: str | None) -> bool:
    """Return True when `subject` conflicts with `nature` (`junk`/`contains junk` + content subject, or inverse)."""
    if subject is None:
        return False
    if nature in ("junk", "contains junk"):
        return subject in decision_store.CONTENT_SUBJECTS
    return nature == "content" and subject in decision_store.JUNK_SUBJECTS


class Refresher:
    """The refresh thread: the map, its stats and the stale-code guard."""

    def __init__(self, cfg: config.Config, stop: Callable[[], object]) -> None:
        """Record its code and settings; RefusedError when the stored fleet version or settings are not its own."""
        self.cfg = cfg
        self._stop = stop
        self.stale = False
        self._stale_lock = threading.Lock()
        self._root = config.abs_path(cfg["paths"]["candidates"])
        self.steps = ",".join(sorted(p.stem for p in db.SCHEMA.glob("*.sql")))
        with db.read_only_snapshot(cfg) as conn:
            problem = fleet.problem(conn, cfg)
            if problem:
                raise RefusedError(problem)
            if settings.load_on(conn, cfg) != cfg:
                msg = "a shared setting changed while it started"
                raise RefusedError(msg)
            self.fleet, _, self.settings = db.one_row(conn, CODE, (fleet.META_KEY,))
        self.result = Result()
        self._state: refresh.State | None = None
        self._watch: tuple[object, ...] = ()
        self._twins: dict[int, str] = {}

    def stop_stale(self, reason: str) -> None:
        """Mark the refresher stale once, log the reason, and call `_stop()` outside the lock."""
        with self._stale_lock:
            if self.stale:
                return
            self.stale = True
        log.error("stopping for newer code, schema steps or settings: %s", reason)
        self._stop()

    def _guard(self, fleet_version: object, steps: object, stored: object) -> bool:
        if (fleet_version, steps, stored) == (self.fleet, self.steps, self.settings):
            return False
        self.stop_stale("the fleet version, schema steps or shared settings changed since start")
        return True

    def current(self, conn: db.Connection) -> bool:
        """Return whether the database still holds the fleet version, schema steps and settings recorded at start."""
        fleet_version, steps, stored = db.one_row(conn, CODE, (fleet.META_KEY,))
        return (fleet_version, steps, stored) == (self.fleet, self.steps, self.settings)

    def once(self) -> None:
        """Refresh: a full pass with no map or a stale one, else a tick; skipped when nothing moved since."""
        try:
            self._once()
        except db.SchemaError as e:
            self.stop_stale(str(e))

    def _once(self) -> None:
        with db.read_only_snapshot(self.cfg) as conn:
            seen, fleet_version, steps, stored, max_dec, max_act, pf_cnt, pf_sum, pf_max = db.one_row(
                conn, WATCH, (fleet.META_KEY,)
            )
            if self._guard(fleet_version, steps, stored):
                return
            watch = (max_dec, max_act, seen, pf_cnt, pf_sum, pf_max)
            if self._state is not None and watch == self._watch:
                return
            read = refresh.read(conn, self._state)
        started = time.monotonic()
        reason = None if self._state is None else refresh.stale(self._state, read)
        state = self._state
        full_pass = state is None or reason is not None
        if state is not None and reason is None:
            try:
                redone = len(refresh.tick(state, read))
            except Exception:
                self._state = None
                raise
            log.info("refresh tick: %d units decided again in %.1fs", redone, time.monotonic() - started)
        else:
            if reason is not None:
                log.warning("refresh: full pass, %s", reason)
                with db.read_only_snapshot(self.cfg) as conn:
                    read = refresh.read(conn, None)
            state = self._state = refresh.full(read)
            log.info("refresh full pass: %d units in %.0fs", len(state.answers), time.monotonic() - started)
        t_twins = time.monotonic()
        with db.read_only_snapshot(self.cfg) as conn:
            twin_inputs = refresh.read_twin_inputs(conn, read.active)
        twins = refresh.match_twins(twin_inputs)
        log.info("refresh twins: %d matched in %.1fs", len(twins), time.monotonic() - t_twins)
        t_texts = time.monotonic()
        needed = [*(row.images for row in read.active if row.images), *twins.values()]
        known = {} if full_pass else self.result.texts
        texts, read_count = read_texts(self._root, needed, known)
        log.info(
            "refresh texts: %d read (%d cached) in %.1fs",
            read_count,
            len(texts) - read_count,
            time.monotonic() - t_texts,
        )
        self._twins = twins
        stats = refresh.stats(state, read.active, read.keys_by_decision, read.resolutions)
        self.result = Result(
            stats=stats,
            resolutions=read.resolutions,
            texts=texts,
            twins=twins,
            baseline=state.max_decision,
            judged_units=state.judged_units,
            done=True,
            at=time.strftime("%Y-%m-%d %H:%M:%S"),
        )
        self._watch = watch
        log.info("refresh done: %d active stats in %.1fs total", len(stats), time.monotonic() - started)

    def run(self) -> None:
        """Refresh on start and every `REFRESH_MIN` minutes until stale."""
        while not self.stale:
            try:
                self.once()
            except Exception as e:
                log.exception("refresh failed; the last result is kept")
                self.result = Result(
                    self.result.stats,
                    self.result.resolutions,
                    self.result.texts,
                    self.result.twins,
                    self.result.baseline,
                    self.result.judged_units,
                    self.result.done,
                    self.result.at,
                    f"{type(e).__name__}: {e}",
                )
            if self.stale:
                break
            time.sleep(REFRESH_MIN * 60)


def _is_obj_list(value: object) -> TypeIs[list[object]]:
    return isinstance(value, list)


def ml_of(
    entry: score.Entry | None, key_kind: str, nature: str, image: str, meta: score.Meta | None
) -> dict[str, Json]:
    """Return an item's ML state against its live `nature`: status, `ml_verdict`, `prob`, `lin_prob`, `scorable_gate`.

    `status`: `not_scorable` (non-`signature` key), `no_image`, `pending`, `error`, else `undecided`, `agrees`, or
    `disagrees` (`contains junk` is always `undecided`).
    """
    out: dict[str, Json] = {"status": "pending", "ml_verdict": None, "prob": None, "lin_prob": None}
    if key_kind != "signature":
        return out | {"status": "not_scorable"}
    if entry is None or meta is None:
        return out | {"status": "no_image"} if image == "none" else out
    if "error" in entry:
        return out | {"status": "error", "error": entry["error"]}
    prob = entry.get("prob", 0.0)
    raw_v = ml_scorer.verdict(prob, meta["junk_threshold"], meta["keep_threshold"])
    ml_v = "content" if raw_v == "keep" else raw_v
    status = (
        "undecided" if (ml_v is None or nature == "contains junk") else ("agrees" if ml_v == nature else "disagrees")
    )
    return {
        "status": status,
        "ml_verdict": ml_v or "undecided",
        "prob": prob,
        "lin_prob": entry.get("lin"),
        "scorable_gate": entry.get("gate"),
    }


def units_of(cfg: config.Config, body: dict[object, object]) -> dict[str, Json]:
    """Return a batch link's units: `{ids: [decision id]}` -> `{units: {id: unit id}, missing: [id]}`."""
    raw = body.get("ids")
    ids = [i for i in raw if type(i) is int and 0 < i <= batch_apply.ID_MAX] if _is_obj_list(raw) else []
    if not ids or not _is_obj_list(raw) or len(ids) != len(raw):
        msg = "ids: a list of positive decision ids"
        raise TypeError(msg)
    if len(ids) > UNITS_MAX:
        msg = f"{len(ids)} ids: a link takes at most {UNITS_MAX}; split the list"
        raise ValueError(msg)
    with db.read_only_snapshot(cfg) as conn:
        rows = conn.execute(batch_apply.UNITS, (ids,)).fetchall()
    found = {
        int(r["id"]): refresh.unit_id(refresh.unit_key(str(r["series_key"]), r["key_kind"], r["digest"], int(r["id"])))
        for r in rows
    }
    units: dict[str, Json] = {str(i): u for i, u in found.items()}
    return {"units": units, "missing": list[Json](sorted(set(ids) - found.keys()))}


class Precache:
    """1 background recovery run at a time over a list of units (the page's "Pre-extract next 20")."""

    def __init__(self) -> None:
        """No run yet."""
        self._lock = threading.Lock()
        self.status: dict[str, Json] = {"running": False, "done": 0, "total": 0, "ok": 0, "fail": 0}

    def start(self, units: list[str], recover_one: Callable[[str], bool]) -> bool:
        """Start a run recovering units with recover_one (True: recovered); False when one is running."""
        with self._lock:
            if self.status["running"]:
                return False
            self.status = {"running": True, "done": 0, "total": len(units), "ok": 0, "fail": 0}
        threading.Thread(target=self._run, args=(units, recover_one), name="precache", daemon=True).start()
        return True

    def _run(self, units: list[str], recover_one: Callable[[str], bool]) -> None:
        try:
            for uid in units:
                try:
                    ok = recover_one(uid)
                except Exception:
                    log.exception("precache: unit %s failed", uid)
                    ok = False
                with self._lock:
                    self.status = self.status | {
                        "done": int(str(self.status["done"])) + 1,
                        "ok" if ok else "fail": int(str(self.status["ok" if ok else "fail"])) + 1,
                    }
        finally:
            with self._lock:
                self.status = self.status | {"running": False}


class App:
    """What the handlers serve: the live list, an item's details, images, marks, scores, recovery and translation."""

    def __init__(
        self,
        cfg: config.Config,
        refresher: Refresher,
        scorer: score.Scorer,
        review: Path,
        config_path: str | None,
    ) -> None:
        """Serve cfg's database, the refresher's result, the scorer's scores and review's files."""
        self.cfg = cfg
        self.refresher = refresher
        self.scorer = scorer
        self.controls = dashboard.Controls(cfg, config_path, self._writer)
        self.marks = marks.Store(review)
        self.translations = translate.Store(review)
        self.recoverer = recover.Recoverer(cfg, review)
        self.precache = Precache()
        self._root = config.abs_path(cfg["paths"]["candidates"])
        self._recovered = review / recover.FOLDER
        self._cache_lock = threading.Lock()
        self._cache_gen = 0
        self._db_gen = 0
        self._dataset_seq = 0
        self._dataset_applied_seq = 0
        self._image_epoch = secrets.token_hex(4)
        self._units: dict[str, refresh.Unit] = {}
        self._decision_ids: dict[str, int] = {}
        self._images: dict[str, str | None] = {}
        self._found: dict[str, tuple[str | None, str | None, score.Found]] = {}
        self._image_versions: dict[str, int] = {}

    def _lookup_unit(self, uid: str) -> tuple[refresh.Unit | None, int | None]:
        with self._cache_lock:
            return self._units.get(uid), self._decision_ids.get(uid)

    def _invalidate_image_cache(self, uid: str | None = None) -> None:
        """Drop cached image lookups: 1 unit (and bump its cache-bust version) or all units."""
        with self._cache_lock:
            self._cache_gen += 1
            if uid is None:
                self._db_gen += 1
                self._images.clear()
                self._found.clear()
            else:
                self._images.pop(uid, None)
                self._found.pop(uid, None)
                self._image_versions[uid] = self._image_versions.get(uid, 0) + 1

    def dataset(self) -> dict[str, Json]:
        """Return the live list: every active decision with its stats, marks, and refresh state."""
        with self._cache_lock:
            db_gen = self._db_gen
            self._dataset_seq += 1
            seq = self._dataset_seq
        with db.read_only_snapshot(self.cfg) as conn:
            database_id = db.database_id(conn)
            rows = conn.execute(LIST).fetchall()
            names = dict(conn.execute("SELECT rules_key, name FROM series WHERE rules_key IS NOT NULL").fetchall())
        result = self.refresher.result
        recovered = {p.name for p in self._recovered.iterdir()} if self._recovered.is_dir() else set[str]()
        scores, scoring = self.scorer.scores(), self.scorer.state()
        with self._cache_lock:
            image_versions = dict(self._image_versions)
        eligible = 0
        items: list[Json] = []
        units: dict[str, refresh.Unit] = {}
        decision_ids: dict[str, int] = {}
        images: dict[str, str | None] = {}
        for r in rows:
            did = int(r["id"])
            unit = refresh.unit_key(str(r["series_key"]), r["key_kind"], r["digest"], did)
            uid = refresh.unit_id(unit)
            row_images = None if r["images"] is None else str(r["images"])
            units[uid] = unit
            decision_ids[uid] = did
            images[uid] = row_images
            s = result.stats.get(did)
            twin = result.twins.get(did)
            image = "own" if row_images else "twin" if twin else "recovered" if uid in recovered else "none"
            nature = str(r["nature"])
            subject = None if r["subject"] is None else str(r["subject"])
            item: dict[str, Json] = {
                "u": uid,
                "id": did,
                "s": str(r["series_key"]),
                "k": str(r["key_kind"] or "search"),
                "v": nature,
                "d": str(r["determiner"]),
                "sb": subject,
                "or": None if r["origin"] is None else str(r["origin"]),
                "sd": _subject_disagrees(nature, subject),
                "fb": None if r["found_by"] is None else str(r["found_by"]),
                "at": str(r["decided_at"]),
                "src": None if r["command"] is None else str(r["command"]),
                "tg": list(r["tags"]),
                "wb": None if r["written_by"] is None else int(r["written_by"]),
                "img": image,
                "t": result.texts.get(str(row_images or twin or ""), "")[:TEXT_SHOWN],
                "p": not result.done or did > result.baseline,
                "ml": ml_of(scores.get(uid), str(r["key_kind"] or "search"), nature, image, scoring.meta),
                "res": cast("Json", dict(result.resolutions.get(did, {}))),
            }
            if ver := image_versions.get(uid):
                item["iv"] = ver
            eligible += image == "recovered" and str(r["determiner"]) != decision_store.ML
            if s is not None:
                item |= {
                    "dc": s.direct,
                    "ac": s.agreed,
                    "tc": s.chapters,
                    "ts": s.series,
                    "top": [names.get(sk, sk) for sk, _ in s.top[:TOP_SHOWN]],
                    "cl": s.cluster,
                    "cc": s.cluster_chapters,
                    "cs": s.cluster_series,
                }
            items.append(item)
        with self._cache_lock:
            if self._db_gen == db_gen and seq > self._dataset_applied_seq:
                self._dataset_applied_seq = seq
                self._cache_gen += 1
                self._units = units
                self._decision_ids = decision_ids
                self._images = images
                self._found = {}
        return {
            "database_id": database_id,
            "img_epoch": self._image_epoch,
            "items": items,
            "marks": cast("Json", self.marks.all()),
            "refresh": {
                "done": result.done,
                "at": result.at,
                "error": result.error,
                "judged_units": result.judged_units,
            },
            "ml_meta": cast(
                "Json", {**(scoring.meta or {}), "off": scoring.off, "done": scoring.done, "error": scoring.error}
            ),
            "recovered_eligible_count": eligible,
            "subjects": list(decision_store.SUBJECTS),
            "origins": list(decision_store.ORIGINS),
            "tags": list(decision_store.TAGS),
        }

    def item(self, uid: str) -> dict[str, Json] | None:
        """Return 1 unit's details: its decision rows, stats, and kept images' info."""
        unit, did = self._lookup_unit(uid)
        if unit is None or did is None:
            return None
        with db.read_only_snapshot(self.cfg) as conn:
            rows = conn.execute(UNIT_ROWS, unit).fetchall() if unit[1] != "decision" else []
            names = dict(conn.execute("SELECT rules_key, name FROM series WHERE rules_key IS NOT NULL").fetchall())
        active = next((r for r in rows if r["superseded_by"] is None and r["retired_by"] is None), None)
        info: dict[str, Json] = {}
        folder = (active["images"] if active is not None else None) or self.refresher.result.twins.get(did)
        if folder:
            for base in (self._root / question_store.DECIDED, self._root):
                got = _read_info(base / str(folder))
                if got is not None:
                    info = {"text": got[0], "reason": got[1]}
                    break
        if not info and (found := self._image_of(uid)) is not None:
            got = _read_info(found.folder)
            if got is not None:
                info = {"text": got[0], "reason": got[1]}
        s = self.refresher.result.stats.get(did)
        return {
            "rows": [dict(zip(r.keys(), r, strict=True)) for r in rows],
            "info": info,
            "top": [] if s is None else [[names.get(sk, sk), n] for sk, n in s.top],
            "samples": [] if s is None else [list(c) for c in s.samples],
            "resolutions": cast("Json", dict(self.refresher.result.resolutions.get(did, {}))),
            "translation": cast("Json", self.translations.get(uid)),
        }

    def _image_of(self, uid: str) -> score.Found | None:
        with self._cache_lock:
            unit = self._units.get(uid)
            did = self._decision_ids.get(uid)
            if unit is None or did is None:
                return None
            gen = self._cache_gen
            has_images = uid in self._images
            row_images = self._images.get(uid)
            cached_found = self._found.get(uid)
        if not has_images:
            with db.read_only_snapshot(self.cfg) as conn:
                row = conn.execute(
                    db.sql.SQL("SELECT images FROM decision WHERE id = %s AND {}").format(decision_store.ACTIVE),
                    (did,),
                ).fetchone()
            row_images = None if row is None or row["images"] is None else str(row["images"])
            with self._cache_lock:
                if self._cache_gen == gen:
                    self._images[uid] = row_images
        twin = self.refresher.result.twins.get(did)
        if cached_found is not None and cached_found[0] == row_images and cached_found[1] == twin:
            return cached_found[2]
        found = score.image_of(self._root, self._recovered, row_images, twin, uid)
        if found is not None:
            with self._cache_lock:
                if self._cache_gen == gen:
                    self._found[uid] = (row_images, twin, found)
        return found

    def image(self, uid: str, which: str) -> Path | None:
        """Return a unit's `unit.png` or `context.png` path, or None."""
        found = self._image_of(uid)
        path = None if found is None else found.folder / f"{which}.png"
        return path if path is not None and path.is_file() else None

    def _active(self, uid: str) -> recover.Unit | None:
        unit, _ = self._lookup_unit(uid)
        if unit is None:
            return None
        with db.read_only_snapshot(self.cfg) as conn:
            row = conn.execute(ACTIVE_ROW, unit).fetchone()
        if row is None or row["key_kind"] is None or row["key_value"] is None:
            return None
        return recover.Unit(
            int(row["id"]),
            str(row["series_key"]),
            str(row["key_kind"]),
            str(row["key_value"]),
            str(row["nature"]),
            str(row["determiner"]),
        )

    def recover(self, uid: str, *, use_suwayomi: bool, force: bool) -> tuple[dict[str, Json], int]:
        """Recover a unit's images from a chapter file and return `(reply, http_status)`."""
        unit, did = self._lookup_unit(uid)
        active = None if unit is None else self._active(uid)
        if unit is None or did is None or active is None:
            return {"ok": False, "error": "unknown unit or no active decision: reload"}, 404
        s = self.refresher.result.stats.get(did)
        samples = [] if s is None else list(s.samples)
        outcome = self.recoverer.recover(active, samples, use_suwayomi=use_suwayomi, force=force)
        if not outcome.ok:
            return {"ok": False, "error": outcome.note}, 422
        self._invalidate_image_cache(uid)
        out: dict[str, Json] = {"ok": True, "note": outcome.note}
        try:
            entry = self.scorer.rescore(unit)
        except Exception as e:  # recovered: a scoring failure is shown, not lost
            log.exception("scoring unit %s after its recovery failed", uid)
            out["ml_error"] = f"{type(e).__name__}: {e}"
        else:
            meta = self.scorer.state().meta
            out["ml"] = ml_of(entry, active.key_kind, active.nature, "recovered", meta)
        return out, 200

    def start_precache(self, units: list[str]) -> dict[str, Json]:
        """Start a background recovery of up to PRECACHE_MAX units; return the run's status."""
        started = self.precache.start(
            units[:PRECACHE_MAX], lambda uid: self.recover(uid, use_suwayomi=False, force=False)[1] == HTTPStatus.OK
        )
        return {"ok": started, "status": self.precache.status}

    def translate(self, uid: str, *, force: bool) -> dict[str, Json] | None:
        """Return a unit's translation (made now unless kept, or force); None for an unknown unit.

        Its text: the OCR text of the image it shows (info.json), else read from that image (translate.source_text).
        """
        unit, _ = self._lookup_unit(uid)
        if unit is None:
            return None
        found = self._image_of(uid)
        stored = "" if found is None else _read_text(found.folder.parent, found.folder.name)
        image = None if found is None else found.folder / "unit.png"
        target = translate.UnitTarget(stored, image, ocr.models_dir(self.cfg))
        entry = translate.translate_unit(self.translations, uid, target, force=force)
        return cast("dict[str, Json]", {"ok": True, **entry})

    def kavita(self, uid: str) -> dict[str, Json] | None:
        """Return a unit's Kavita links: its series and a sample chapter's file."""
        unit, did = self._lookup_unit(uid)
        if unit is None or did is None:
            return None
        s = self.refresher.result.stats.get(did)
        series_key = unit[0] or (s.top[0][0] if s and s.top else "")
        if not series_key:
            return {"error": "a global decision seen in no series"}
        identity = next((i for sk, i in s.samples if sk == series_key), "") if s else ""
        with db.read_only_snapshot(self.cfg) as conn:
            row = conn.execute(CHAPTER_FILE, (identity, identity, series_key)).fetchone()
        if row is None or row["kavita_series_id"] is None or row["kavita_library_id"] is None:
            return {"error": "series not linked in Kavita"}
        client = kavita.from_config(self.cfg)
        series_url = f"{client.base}/library/{row['kavita_library_id']}/series/{row['kavita_series_id']}"
        out: dict[str, Json] = {"series_name": row["name"], "series_url": series_url, "chapter_url": None}
        if row["library_path"]:
            try:
                local = config.to_local(self.cfg, row["library_path"])
                files = client.series_files(row["kavita_series_id"])
            except (errors.Unreachable, http.HttpError, http.HttpTimeoutError, config.PathError, ValueError) as e:
                out["error"] = f"Kavita series files: {e}"
                return out
            found = next((f for f in files if f["path"] == local), None)
            if found is not None:
                out["chapter_url"] = f"{series_url}/manga/{found['chapter_id']}?incognitoMode=true"
                out["chapter_label"] = local.stem
        return out

    def apply_batch(self, body: object) -> dict[str, Json]:
        """Validate and apply staged queue, act, and mark entries in 1 request (`POST /api/apply`)."""
        req = batch_apply.parse_request(body)
        with closing(self._writer()) as conn:
            try:
                out = batch_apply.apply(self.cfg, conn, self.marks, req)
            finally:
                self._invalidate_image_cache()
        q_out = cast("dict[str, Json]", out["queue"])
        a_out = cast("dict[str, Json]", out["acts"])
        m_out = cast("dict[str, Json]", out["marks"])
        if req.queue:
            log.info("review tool: apply queue %d item(s); chapters ready %s", len(req.queue), q_out["ready"])
            for failure in (q_out["ready_error"], q_out["warning"]):
                if failure:
                    log.error("review tool: apply queue: %s", failure)
        for created in cast("list[dict[str, Json]]", a_out["created"]):
            log.info("review tool: junk act %s: %s", created["act"], created["did"])
        for warning in cast("list[str]", a_out["warnings"]):
            log.error("review tool: apply acts: %s", warning)
        if m_out["error"]:
            log.error("review tool: apply marks: %s", m_out["error"])
        return out

    def undo(self, body: object) -> dict[str, Json]:
        """Undo 1 act by id: `{act: act_id}` (`POST /api/undo`)."""
        act_id = body.get("act") if _is_obj_dict(body) else None
        if type(act_id) is not int or not (0 < act_id <= batch_apply.ID_MAX):
            msg = f"act: must be a positive integer <= {batch_apply.ID_MAX}"
            raise TypeError(msg)
        with closing(self._writer()) as conn:
            res = redecide.undo(self.cfg, conn, act_id, db.now(conn))
        self._invalidate_image_cache()
        did = f"undid act {act_id}"
        out: dict[str, Json] = {"act": res.act_id, "did": did}
        if res.unrestorable:
            ids = " ".join(str(i) for i in res.unrestorable)
            out["did"] = f"{did} (excluded un-restorable files from reach: {ids})"
            out["unrestorable"] = list(res.unrestorable)
            log.info(
                "review tool: junk act %d undid act %d (excluded un-restorable files: %s)", res.act_id, act_id, ids
            )
        else:
            log.info("review tool: junk act %d undid act %d", res.act_id, act_id)
        return out

    def queue_list(self) -> junk_queue.Listing:
        """Return the Queue tab's list, read live in 1 snapshot."""
        with db.read_only_snapshot(self.cfg) as conn:
            return junk_queue.listing(self.cfg, conn)

    def queue_image(self, candidate_id: int, which: str) -> Path | None:
        """Return a candidate's unit or context image, None when it has none (a missing folder: 404)."""
        with db.read_only_snapshot(self.cfg) as conn:
            return junk_queue.image(self.cfg, conn, candidate_id, which)

    def _writer(self) -> db.Connection:
        """Return a connection for an act or a control; StaleCodeError (connection closed) when the code is stale."""
        conn = db.open_database(self.cfg, builds=False)
        if not self.refresher.current(conn):
            conn.close()
            raise StaleCodeError(STALE_CODE_MESSAGE)
        return conn

    def queue_ready(self, body: dict[object, object]) -> dict[str, Json]:
        """Make 1 freed candidate-held chapter ready again: {chapter: id}; TypeError for a bad body."""
        chapter = body.get("chapter")
        if type(chapter) is not int:
            msg = "chapter: a chapter id"
            raise TypeError(msg)
        with closing(self._writer()) as conn:
            done = junk_queue.ready(self.cfg, conn, chapter)
        log.info("review tool: chapter %d ready again", chapter)
        return {"ready": cast("Json", done)}

    def worklist(self) -> dict[str, Json]:
        """Return the standing worklist (`kept` units with resolver attempt state), read live in 1 snapshot."""
        with db.read_only_snapshot(self.cfg) as conn:
            items = resolver_store.worklist(conn, include_attempted=True)
        out: list[Json] = [
            {
                "series_id": it.series_id,
                "series_key": it.series_key,
                "series_name": it.series_name,
                "key_kind": it.key_kind,
                "key_value": it.key_value,
                "member_keys": list(it.member_keys),
                "nature": it.nature,
                "determiner": it.determiner,
                "decision_id": it.decision_id,
                "rule": it.rule,
                "note": it.note,
                "file_ids": list(it.file_ids),
                "sample_file_id": it.sample_file_id,
                "sample_chapter_id": it.sample_chapter_id,
                "unit_count": it.unit_count,
                "attempted_current": it.attempted_current,
                "last_attempt": None
                if it.last_attempt is None
                else {
                    "method_version": it.last_attempt.method_version,
                    "result": it.last_attempt.result,
                    "tried_at": it.last_attempt.tried_at,
                },
            }
            for it in items
        ]
        return {"method_version": resolver_store.METHOD_VERSION, "items": out}

    def worklist_retry(self, body: dict[object, object]) -> dict[str, Json]:
        """Clear `resolver_attempt` at the current method version for every key in a worklist cluster."""
        series_key = body.get("series_key")
        key_kind = body.get("key_kind")
        key_values = body.get("key_values")
        if not isinstance(series_key, str) or not series_key:
            msg = "series_key: a non-empty string"
            raise TypeError(msg)
        if not isinstance(key_kind, str) or key_kind not in dossier_store.KEY_KINDS:
            msg = f"key_kind: one of {dossier_store.KEY_KINDS}"
            raise ValueError(msg)
        if not _is_obj_list(key_values) or not key_values or not all(isinstance(k, str) and k for k in key_values):
            msg = "key_values: a non-empty list of non-empty strings"
            raise TypeError(msg)
        values = list(dict.fromkeys(str(k) for k in key_values))
        with closing(self._writer()) as conn, db.transaction(conn):
            cleared = sum(
                resolver_store.clear_attempt(conn, series_key, key_kind=key_kind, key_value=val) for val in values
            )
        log.info("review tool: cleared %d resolver attempt(s) for %s %s", cleared, series_key, key_kind)
        return {"cleared": cleared}

    def audits(self) -> dict[str, Json]:
        """Return open `infill_audit` rows on confirmed files' current dossiers."""
        with db.read_only_snapshot(self.cfg) as conn:
            open_rows = dossier_store.open_infill_audits(conn)
            pf_ids = sorted({pf_id for pf_id, _ in open_rows})
            meta: dict[int, tuple[int, str, str, str]] = {}
            rules: dict[tuple[int, int], str | None] = {}
            if pf_ids:
                for r in conn.execute(
                    """SELECT pf.id, pf.series_id, coalesce(s.rules_key, ''), s.name, pf.library_path
                    FROM published_file pf JOIN series s ON s.id = pf.series_id
                    WHERE pf.id = ANY(%s)""",
                    (pf_ids,),
                ).fetchall():
                    meta[int(r[0])] = (int(r[1]), str(r[2]), str(r[3]), str(r[4]))
            dossier_ids = sorted({row.dossier_id for _, row in open_rows})
            if dossier_ids:
                for r in conn.execute(
                    "SELECT dossier_id, unit_no, rule FROM judged_unit WHERE dossier_id = ANY(%s)",
                    (dossier_ids,),
                ).fetchall():
                    rules[(int(r[0]), int(r[1]))] = None if r[2] is None else str(r[2])
        items: list[Json] = []
        for pf_id, row in open_rows:
            series_id, series_key, series_name, library_path = meta.get(pf_id, (0, "", "", ""))
            items.append(
                {
                    "published_file_id": pf_id,
                    "series_id": series_id,
                    "series_key": series_key,
                    "series_name": series_name,
                    "library_path": library_path,
                    "dossier_id": row.dossier_id,
                    "unit_no": row.unit_no,
                    "decision_id": row.decision_id,
                    "rule": rules.get((row.dossier_id, row.unit_no)),
                }
            )
        return {"items": items}

    def audit_image(self, dossier_id: int, unit_no: int, which: str) -> Path | None:
        """Return an open `infill_audit` row's `before.png` or `after.png` path under `paths.candidates`."""
        with db.read_only_snapshot(self.cfg) as conn:
            row = conn.execute(
                "SELECT images FROM infill_audit WHERE dossier_id = %s AND unit_no = %s AND answer IS NULL",
                (dossier_id, unit_no),
            ).fetchone()
        if row is None:
            return None
        cand_root = self._root.resolve()
        target = (cand_root / str(row["images"]) / f"{which}.png").resolve()
        if not target.is_relative_to(cand_root) or not target.is_file():
            return None
        return target

    def audit_answer(self, body: dict[object, object]) -> dict[str, Json]:
        """Answer an open `infill_audit` row (`ok` or `bad`) via `reach.answer_infill_audit`."""
        dossier_id = body.get("dossier_id")
        unit_no = body.get("unit_no")
        answer = body.get("answer")
        if type(dossier_id) is not int or dossier_id <= 0:
            msg = "dossier_id: a positive integer"
            raise TypeError(msg)
        if type(unit_no) is not int or unit_no < 0:
            msg = "unit_no: a non-negative integer"
            raise TypeError(msg)
        if not isinstance(answer, str) or answer not in dossier_store.AUDIT_ANSWERS:
            msg = f"answer: one of {dossier_store.AUDIT_ANSWERS}"
            raise ValueError(msg)
        with closing(self._writer()) as conn:
            outcome = reach.answer_infill_audit(self.cfg, conn, dossier_id, unit_no, answer)
        if outcome.new_decision_id is not None:
            self._invalidate_image_cache()
        log.info(
            "review tool: infill audit dossier %d unit %d answered %s (act %s, reached %d)",
            dossier_id,
            unit_no,
            answer,
            outcome.act_id,
            outcome.reached_files,
        )
        return {
            "ok": True,
            "dossier_id": dossier_id,
            "unit_no": unit_no,
            "answer": answer,
            "act_id": outcome.act_id,
            "new_decision_id": outcome.new_decision_id,
            "reached_files": outcome.reached_files,
        }

    def reach_list(self) -> dashboard.ReachSummary:
        """Return open `reach` entries for the Status tab."""
        return dashboard.reach_listing(self.cfg)


class StaleCodeError(Exception):
    """The database holds newer code than the server runs: an act is refused and the server stops (503)."""


class Handler(BaseHTTPRequestHandler):
    """The HTTP side: the page, the list, an item, its images and marks; same-host GETs and same-origin JSON POSTs."""

    timeout = 60  # seconds a connection may stay silent: an idle LAN client holds no thread for good
    app: App  # set on the class by serve(), as are the 2 below
    hosts: frozenset[str]  # the Host values served
    token: str | None  # None: no auth (a loopback bind with no token)

    @override
    def log_request(self, code: int | str = "-", size: int | str = "-") -> None:
        """Log only failed requests, by path (never a query string: it may carry the token)."""
        del size
        if str(code)[:1] in "45":
            # no path when the request line did not parse (send_error before parse_request sets it)
            log.warning("%s %s", urlparse(getattr(self, "path", "")).path, code)

    @override
    def log_message(self, format: str, *args: object) -> None:
        """Log the base class's errors by their code or exception alone: its messages quote the request line."""
        del format
        log.warning("request not served: %s", args[0] if args else "")

    def _json(self, obj: Json, status: int = 200) -> None:
        raw = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _file(self, path: Path, content_type: str, *, cache_control: str = "no-store") -> None:
        try:
            data = path.read_bytes()
        except FileNotFoundError:
            self._json({"error": "not found"}, 404)
            return
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", cache_control)
        self.end_headers()
        self.wfile.write(data)

    def _png(self, path: Path | None) -> None:
        """Serve an image, 404 for none."""
        if path is None:
            self._json({"error": "no image"}, 404)
        else:
            self._file(path, "image/png", cache_control=IMAGE_CACHE_CONTROL)

    def _same_host(self) -> bool:
        """Whether the Host header names this server (refuses DNS-rebound requests)."""
        return (self.headers.get("Host") or "").lower() in self.hosts

    def _signed_in(self) -> bool:
        """Whether the request carries the token's cookie (always, with no token)."""
        if self.token is None:
            return True
        # name=value pairs split by hand: SimpleCookie drops every cookie after one it does not accept (another
        # service on this host may set such a cookie: browsers send cookies by host, not port)
        pairs = (part.strip().partition("=") for part in self.headers.get("Cookie", "").split(";"))
        token = self.token.encode()
        return any(hmac.compare_digest(value.encode(), token) for name, _, value in pairs if name == COOKIE)

    def _sign_in(self, query: str) -> bool:
        """Answer a token link (/?token=T): the cookie and a redirect to /, else 401; False when it is none."""
        sent = parse_qs(query).get("token")
        if self.token is None or sent is None:
            return False
        if len(sent) != 1 or not hmac.compare_digest(sent[0].encode(), self.token.encode()):
            self._json({"error": "unauthorized"}, 401)
            return True
        self.send_response(HTTPStatus.SEE_OTHER)
        self.send_header(
            "Set-Cookie", f"{COOKIE}={self.token}; Max-Age={COOKIE_AGE}; Path=/; HttpOnly; SameSite=Strict"
        )
        self.send_header("Location", "/")
        self.send_header("Content-Length", "0")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        return True

    def do_GET(self) -> None:
        """Serve the page, the list, an item's details or an image; a cross-site request is refused."""
        if not self._same_host() or self.headers.get("Sec-Fetch-Site", "none") not in ("same-origin", "none"):
            self._json({"error": "forbidden"}, 403)
            return
        url = urlparse(self.path)
        if url.path == "/" and self._sign_in(url.query):
            return
        if not self._signed_in():
            self._json({"error": "unauthorized: open the token link"}, 401)
            return
        parts = url.path.strip("/").split("/")
        try:
            self._get(parts)
        except db.SchemaError as e:
            self._json({"error": STALE_CODE_MESSAGE}, 503)
            self.app.refresher.stop_stale(str(e))
        except (db.Error, OSError, RuntimeError, ValueError) as e:  # RuntimeError: the db module's own errors
            log.exception("GET %s failed", "/".join(parts))
            self._json({"error": f"{type(e).__name__}: {e}"}, 500)

    def _get(self, parts: list[str]) -> None:
        match parts:
            case [""] | ["index.html"]:
                self._file(INDEX, "text/html; charset=utf-8")
            case ["api", *api_rest]:
                self._get_api(api_rest)
            case _:
                self._json({"error": "not found"}, 404)

    def _get_api(self, parts: list[str]) -> None:
        match parts:
            case ["dataset"]:
                self._json(self.app.dataset())
            case ["item", uid]:
                found = self.app.item(uid)
                self._json(found if found is not None else {"error": "unknown unit: reload"}, 200 if found else 404)
            case ["kavita", uid]:
                links = self.app.kavita(uid)
                self._json(links if links is not None else {"error": "unknown unit: reload"}, 200 if links else 404)
            case ["status", *rest]:
                self._status(rest)
            case ["queue", *rest]:
                self._get_queue(rest)
            case ["worklist"] | ["reach"] | ["precache", "status"]:
                self._get_simple(parts[0])
            case ["audit", *rest]:
                self._get_audit(rest)
            case ["image", uid, ("unit" | "context") as which]:
                self._png(self.app.image(uid, which))
            case _:
                self._json({"error": "not found"}, 404)

    def _get_simple(self, name: str) -> None:
        if name == "worklist":
            self._json(self.app.worklist())
        elif name == "reach":
            self._json(cast("Json", self.app.reach_list()))
        else:
            self._json(self.app.precache.status)

    def _get_audit(self, rest: list[str]) -> None:
        match rest:
            case []:
                self._json(self.app.audits())
            case ["image", did, uno, ("before" | "after") as which] if did.isdecimal() and uno.isdecimal():
                self._png(self.app.audit_image(int(did), int(uno), which))
            case _:
                self._json({"error": "not found"}, 404)

    def _status(self, rest: list[str]) -> None:
        """Serve the Status tab: the snapshot, ML model status, or a range's charts (an unknown range: 404)."""
        match rest:
            case []:
                self._json(cast("Json", dashboard.snapshot(self.app.cfg)))
            case ["ml"]:
                self._json(cast("Json", dashboard.ml_status(self.app.cfg)))
            case ["charts", range_name] if range_name in dashboard.RANGES:
                self._json(cast("Json", dashboard.charts(self.app.cfg, range_name)))
            case _:
                self._json({"error": "not found"}, 404)

    def _get_queue(self, rest: list[str]) -> None:
        """Serve the Queue tab's list or a candidate's image (/api/queue/...)."""
        match rest:
            case []:
                self._json(cast("Json", self.app.queue_list()))
            case ["image", cid, ("unit" | "context") as which] if cid.isdecimal():
                self._png(self.app.queue_image(int(cid), which))
            case _:
                self._json({"error": "not found"}, 404)

    def _body(self) -> bytes:
        """Return the request's body up to MAX_BODY_BYTES; ValueError on negative or oversized Content-Length."""
        length = int(self.headers.get("Content-Length", "0"))
        if length < 0:
            msg = "Content-Length below 0"
            raise ValueError(msg)
        if length > MAX_BODY_BYTES:
            msg = f"request body exceeds {MAX_BODY_BYTES} bytes"
            raise ValueError(msg)
        return self.rfile.read(length)

    def do_POST(self) -> None:
        """Set marks, recover, precache or translate: same-host, same-origin JSON POSTs only."""
        origin = self.headers.get("Origin")
        host = (self.headers.get("Host") or "").lower()
        if (
            not self._same_host()
            or self.headers.get_content_type() != "application/json"
            or (origin is not None and urlparse(origin).netloc.lower() != host)
        ):
            self._json({"error": "forbidden: same-origin JSON POST only"}, 403)
            return
        if not self._signed_in():
            self._json({"error": "unauthorized: open the token link"}, 401)
            return
        parts = urlparse(self.path).path.strip("/").split("/")
        try:
            body: object = json.loads(self._body())
            self._post(parts, body if _is_obj_dict(body) else {})
        except redecide.Blocked as e:  # shown as is, with the decisions that block it (the page offers them along)
            self._json({"error": str(e), "blockers": list(e.blockers)}, 409)
        except errors.Refused as e:  # a Refused is shown as is
            self._json({"error": str(e)}, 409)
        except (StaleCodeError, db.SchemaError) as e:
            self._json({"error": str(e) if isinstance(e, StaleCodeError) else STALE_CODE_MESSAGE}, 503)
            self.app.refresher.stop_stale(str(e))
        except (ValueError, TypeError) as e:
            self._json({"error": str(e)}, 400)
        except (
            db.Error,
            OSError,
            RuntimeError,
            errors.Unreachable,
            errors.CommandError,
            http.HttpError,
            http.HttpTimeoutError,
        ) as e:
            log.exception("POST %s failed", "/".join(parts))
            self._json({"error": f"{type(e).__name__}: {e}"}, 500)

    def _post(self, parts: list[str], body: dict[object, object]) -> None:
        match parts:
            case ["api", "apply"]:
                self._json(self.app.apply_batch(body))
            case ["api", "undo"]:
                self._json(self.app.undo(body))
            case ["api", "units"]:
                self._json(units_of(self.app.cfg, body))
            case ["api", "queue", "ready"]:
                self._json(self.app.queue_ready(body))
            case ["api", "worklist", "retry"] | ["api", "audit", "answer"]:
                self._post_review_action(parts[1], body)
            case ["api", "recover", uid]:
                reply, status = self.app.recover(
                    uid, use_suwayomi=body.get("suwayomi") is True, force=body.get("force") is True
                )
                self._json(reply, status)
            case ["api", "precache"]:
                self._precache(body)
            case ["api", "status", ("pause" | "stop" | "resume" | "rebuild") as action]:
                self._json(cast("Json", self._control(action, body)))
            case ["api", "translate"]:
                self._translate(body)
            case _:
                self._json({"error": "not found"}, 404)

    def _post_review_action(self, target: str, body: dict[object, object]) -> None:
        if target == "worklist":
            self._json(self.app.worklist_retry(body))
        else:
            self._json(self.app.audit_answer(body))

    def _precache(self, body: dict[object, object]) -> None:
        """Start a background recovery of {units: [unit id, ...]}; TypeError for a bad body."""
        units = body.get("units")
        if not _is_obj_list(units) or not all(isinstance(u, str) for u in units):
            msg = "units: a list of unit ids"
            raise TypeError(msg)
        self._json(self.app.start_precache([str(u) for u in units]))

    def _translate(self, body: dict[object, object]) -> None:
        """Translate a text ({text}) or a unit's text ({unit, force}); 404 for neither."""
        if isinstance(body.get("text"), str):
            english, lang = translate.to_english(str(body["text"]))
            self._json({"ok": True, "english": english, "lang": lang})
        elif isinstance(body.get("unit"), str):
            found = self.app.translate(str(body["unit"]), force=body.get("force") is True)
            self._json(found if found is not None else {"error": "unknown unit: reload"}, 200 if found else 404)
        else:
            self._json({"error": "not found"}, 404)

    def _control(self, action: str, body: dict[object, object]) -> object:
        """Run 1 of the Status tab's controls (dashboard.Controls): pause, stop, resume or rebuild.

        rebuild's body: {ids: [file id, ...]}; TypeError for a bad body.
        """
        controls = self.app.controls
        if action in ("pause", "stop"):
            return controls.pause(stop=action == "stop")
        if action == "resume":
            controls.resume()
            return {"did": "automation resumed"}
        raw = body.get("ids")
        ids = [i for i in raw if type(i) is int and i > 0] if _is_obj_list(raw) else []
        if not _is_obj_list(raw) or len(ids) != len(raw):
            msg = "ids: a list of file ids"
            raise TypeError(msg)
        return controls.rebuild(ids)


def serve(cfg: config.Config, config_path: str | None, port: int, bind: ipaddress.IPv4Address, allow: list[str]) -> int:
    """Run the server until the refresher finds the code stale (exit 1); RefusedError when it cannot start.

    config_path: the --config the server was started with, which the Status tab's commands run with.
    """
    token, allowed = check_access(cfg, bind, allow)
    review = check_folder(cfg)
    review.mkdir(parents=True, exist_ok=True)
    try:
        marks.read(review / marks.FILE)
    except marks.MarksError as e:
        raise RefusedError(str(e)) from e
    httpd = ThreadingHTTPServer((str(bind), port), Handler)
    refresher = Refresher(cfg, httpd.shutdown)
    try:
        translate.read(review / translate.FILE)
        scorer = score.Scorer(cfg, review, lambda: refresher.result.twins)
    except (score.ScoresError, translate.TranslationsError) as e:
        raise RefusedError(str(e)) from e
    Handler.app = App(cfg, refresher, scorer, review, config_path)
    Handler.hosts = allowed | {f"{HOST}:{port}", f"localhost:{port}"}
    Handler.token = token
    threading.Thread(target=refresher.run, name="refresh", daemon=True).start()
    threading.Thread(target=scorer.run, name="score", daemon=True).start()
    log.info("serving http://%s:%d/ (auth %s)", bind, port, "off" if token is None else "on")
    with httpd:
        httpd.serve_forever()
    return 1


def main(argv: list[str] | None = None) -> int:
    """Start the server; exit 2 when refused, 1 when it stopped for new code."""
    parser = argparse.ArgumentParser(description="The review tool of junk decisions.")
    parser.add_argument("--bind", type=ipaddress.IPv4Address, default=ipaddress.IPv4Address(HOST))
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--allow-host", action="append", default=[], help="a Host value served, host:port")
    parser.add_argument("--config", help="config file (default: config.yaml)")
    args = parser.parse_args(argv)
    cfg = settings.load(config.load_machine(args.config))
    logs.setup(cfg, "human-review")
    try:
        return serve(cfg, args.config, args.port, args.bind, args.allow_host)
    except RefusedError as e:
        sys.stderr.write(f"refused: {e}\n")
        return 2


if __name__ == "__main__":
    sys.exit(main())
