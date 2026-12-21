"""The review tool's server (plan human-review, Plan B, step 1a): the list of every active junk decision, read live.

    python -m scripts.human_review.server [--bind 127.0.0.1] [--port 8765] [--allow-host HOST:PORT]... [--config PATH]

Binds 127.0.0.1 unless --bind names another IPv4 address (plan step 3, D1: the LXC binds 0.0.0.0). Bound beyond
loopback it needs review.token (at least TOKEN_MIN URL-safe characters). With a token, GET /?token=T sets it as an
HttpOnly, SameSite=Strict cookie and redirects to /; every other request needs that cookie, else 401. A request's Host
must be 127.0.0.1:PORT, localhost:PORT or an --allow-host value. No query string is ever logged. 1 daemon thread
refreshes the map
(refresh.py): a full pass at start, then a tick every REFRESH_MIN when the store or the sightings moved. The list reads
the active decisions live in 1 snapshot per request and joins the last refresh's stats by unit. An OK is the decision's
reviewed tag, written in place in 1 write transaction (reviewed.py, plan junk-tags); Later and a note are kept in
<paths.review>/marks.json (marks.py). The act buttons (step 2, D5) run the program's undoable acts at once
(redecide: re-decide, retire, no-train, undo) and tag the rows an act wrote reviewed. It writes nothing else to the
database and never applies a schema step (db.open_database, builds=False). A 2nd daemon thread scores the units with
images (score.py, the 1 writer of <paths.review>/ml_scores.json); a POST recovers a unit's images (recover.py, then
scores it) or translates its text (translate.py); a background run recovers up to PRECACHE_MAX units, 1 at a time.
The Queue tab (junk_queue.py, plan queue-review) lists the open junk candidates and the junk-stage needs_human chapters,
decides candidates as `junk decide` does and makes ready again the chapters a decision frees. The
Status tab reads the pipeline's state, read only (dashboard.py, plan status-dashboard E1: /api/status and
/api/status/charts/<range>); its controls (plan status-controls E2: POST /api/status/<pause|stop|resume|rebuild>)
pause, stop and resume the automation in-process as `state pause [--stop-runs]` and `state resume` do, and rebuild
chosen files in chunks through `rewrite rebuild` (dashboard.Controls). A batch link (plan
gallery-batches) names decision ids; POST /api/units resolves them, any state, to units, read only.

Stale code: at start it records the schema steps it was loaded with and the fleet version the database stores (the
start is refused when that version is not this program's: fleet.problem); before each refresh and each act it reads
both again and ends the process on any difference, the act not run: exit 1, so systemd (Restart=on-failure) starts the
code now on disk.

Exit 2: refused (a bind beyond loopback with no token or a short one; a token with other than URL-safe characters; an
--allow-host value that is no host:port; paths.review under a folder the program empties or scans; the database's
fleet version not this program's; a marks.json, ml_scores.json or translations.json that is no such file).
"""

import argparse
import hmac
import ipaddress
import json
import logging
import sys
import threading
import time
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import TypeIs, cast, override
from urllib.parse import parse_qs, urlparse, urlsplit

from manga_pipeline import config, db, errors, fleet, logs
from manga_pipeline.clients import http, kavita
from manga_pipeline.junk import decision_store, question_store, redecide, review
from scripts.human_review import (
    dashboard,
    junk_queue,
    marks,
    recover,
    refresh,
    reviewed,
    score,
    translate,
)

log = logging.getLogger("manga_pipeline.human_review")  # under the package logger: logs.setup's handlers

REFRESH_MIN = 15
PORT = 8765
HOST = "127.0.0.1"
TOKEN_MIN = 32  # characters a token needs when the server is bound beyond loopback (plan D1)
TOKEN_CHARS = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_")  # secrets.token_urlsafe's
COOKIE = "review_token"
COOKIE_AGE = 400 * 24 * 3600  # seconds: the longest a browser keeps a cookie
INDEX = Path(__file__).with_name("index.html")
TEXT_SHOWN = 120  # OCR text characters the list carries for search
TOP_SHOWN = 3  # series names the list carries per item
PRECACHE_MAX = 50  # units 1 background recovery run takes
# Folders the program empties, purges, scans or lists: paths.review must not be in one (plan B2 F6).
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
    FROM series s LEFT JOIN chapter c ON c.series_id = s.id AND c.identity = %s
    LEFT JOIN published_file pf ON pf.id = c.published_file_id
    WHERE s.rules_key = %s ORDER BY pf.id DESC NULLS LAST LIMIT 1"""
WATCH = """SELECT (SELECT count(*) FROM sighting),
    (SELECT value FROM meta WHERE key = %s),
    (SELECT string_agg(name, ',' ORDER BY name) FROM schema_step),
    (SELECT max(id) FROM decision), (SELECT max(id) FROM act)"""
CODE = "SELECT (SELECT value FROM meta WHERE key = %s), (SELECT string_agg(name, ',' ORDER BY name) FROM schema_step)"
UNITS = """SELECT d.id, d.series_key, pk.key_kind, md5(pk.key_value) AS digest
    FROM decision d
    LEFT JOIN LATERAL (
        SELECT dk.key_kind, dk.key_value FROM decision_key dk
        WHERE dk.decision_id = d.id
        ORDER BY CASE dk.key_kind WHEN 'signature' THEN 0 WHEN 'template' THEN 1 ELSE 2 END, dk.key_value
        LIMIT 1
    ) pk ON TRUE
    WHERE d.id = ANY(%s)"""
UNITS_MAX = 20000
ID_MAX = 2**63 - 1
PAIR = 2
_SUBJ_LEN = 3
QUEUE_ITEM_MAX = 4  # [question id, nature] or [question id, nature, subject, origin]
ACTS = ("flip", "retire", "no-train", "clear-no-train", "undo", "set-labels", "set-tags")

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
    token = cast("object", cfg["review"]["token"])  # config.load lets a secret's value be any type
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
    texts: dict[str, str] = field(default_factory=dict[str, str])
    twins: dict[int, str] = field(default_factory=dict[int, str])
    baseline: int = 0
    judged_units: int = 0
    done: bool = False
    at: str = ""
    error: str = ""


def _read_text(root: Path, folder: str) -> str:
    """Return the OCR text of a decision's kept images (info.json), '' when there is none or it is unreadable."""
    for base in (root / question_store.DECIDED, root):
        try:
            info = question_store.read_info(base / folder)
        except (OSError, ValueError, AttributeError):
            continue
        return info["text"] if "unit_kind" in info else ""
    return ""


class Refresher:
    """The refresh thread: the map, its stats and the stale-code guard."""

    def __init__(self, cfg: config.Config, stop: Callable[[], object]) -> None:
        """Record the code it was loaded with; RefusedError when the database's fleet version is not this program's."""
        self.cfg = cfg
        self._stop = stop
        self.stale = False
        self._root = config.abs_path(cfg["paths"]["candidates"])
        self.steps = ",".join(sorted(p.stem for p in db.SCHEMA.glob("*.sql")))
        with db.read_only_snapshot(cfg) as conn:
            problem = fleet.problem(conn, cfg)
            if problem:
                raise RefusedError(problem)
            _, self.fleet, _, _, _ = db.one_row(conn, WATCH, (fleet.META_KEY,))
        self.result = Result()
        self._state: refresh.State | None = None
        self._watch: tuple[object, ...] = ()
        self._twins: dict[int, str] = {}

    def _guard(self, fleet_version: object, steps: object) -> bool:
        if fleet_version == self.fleet and steps == self.steps:
            return False
        log.error("the database's fleet version or schema steps changed since start: stopping for the new code")
        self.stale = True
        self._stop()
        return True

    def current(self, conn: db.Connection) -> bool:
        """Return whether the database still holds the fleet version and schema steps recorded at start."""
        fleet_version, steps = db.one_row(conn, CODE, (fleet.META_KEY,))
        return not self._guard(fleet_version, steps)

    def once(self) -> None:
        """Refresh: a full pass with no map or a stale one, else a tick; skipped when nothing moved since."""
        with db.read_only_snapshot(self.cfg) as conn:
            seen, fleet_version, steps, max_dec, max_act = db.one_row(conn, WATCH, (fleet.META_KEY,))
            if self._guard(fleet_version, steps):
                return
            watch = (max_dec, max_act, seen)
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
        texts = {} if full_pass else dict(self.result.texts)
        for row in read.active:
            if row.images and row.images not in texts:
                texts[row.images] = _read_text(self._root, row.images)
        with db.read_only_snapshot(self.cfg) as conn:
            twins = refresh.twins(conn, read.active)
        for folder in twins.values():
            if folder not in texts:
                texts[folder] = _read_text(self._root, folder)
        self._twins = twins
        self.result = Result(
            stats=refresh.stats(state, read.active, read.keys_by_decision),
            texts=texts,
            twins=twins,
            baseline=state.max_decision,
            judged_units=state.judged_units,
            done=True,
            at=time.strftime("%Y-%m-%d %H:%M:%S"),
        )
        self._watch = watch

    def run(self) -> None:
        """Refresh on start and every `REFRESH_MIN` minutes until stale."""
        while not self.stale:
            try:
                self.once()
            except Exception as e:
                log.exception("refresh failed; the last result is kept")
                self.result = Result(
                    self.result.stats,
                    self.result.texts,
                    self.result.twins,
                    self.result.baseline,
                    self.result.judged_units,
                    self.result.done,
                    self.result.at,
                    f"{type(e).__name__}: {e}",
                )
            time.sleep(REFRESH_MIN * 60)


def _is_obj_dict(value: object) -> TypeIs[dict[object, object]]:
    return isinstance(value, dict)


def _is_obj_list(value: object) -> TypeIs[list[object]]:
    return isinstance(value, list)


def ml_of(entry: score.Entry | None, image: str, meta: score.Meta | None) -> dict[str, Json]:
    """Return an item's ML state (disabled until Phase 6 ML retrain, D5.7)."""
    _ = (entry, image, meta)
    return {"status": "not_scorable", "ml_verdict": None, "prob": None, "lin_prob": None}


def _unit_key(series_key: str, key_kind: object, digest: object, decision_id: int) -> refresh.Unit:
    if key_kind is not None and digest is not None:
        return (series_key, str(key_kind), str(digest))
    return (series_key, "decision", refresh.md5(str(decision_id)))


def units_of(cfg: config.Config, body: dict[object, object]) -> dict[str, Json]:
    """Return a batch link's units: `{ids: [decision id]}` -> `{units: {id: unit id}, missing: [id]}`."""
    raw = body.get("ids")
    ids = [i for i in raw if type(i) is int and 0 < i <= ID_MAX] if _is_obj_list(raw) else []
    if not ids or not _is_obj_list(raw) or len(ids) != len(raw):
        msg = "ids: a list of positive decision ids"
        raise TypeError(msg)
    if len(ids) > UNITS_MAX:
        msg = f"{len(ids)} ids: a link takes at most {UNITS_MAX}; split the list"
        raise ValueError(msg)
    with db.read_only_snapshot(cfg) as conn:
        rows = conn.execute(UNITS, (ids,)).fetchall()
    found = {
        int(r["id"]): refresh.unit_id(_unit_key(str(r["series_key"]), r["key_kind"], r["digest"], int(r["id"])))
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
        self._units: dict[str, refresh.Unit] = {}
        self._decision_ids: dict[str, int] = {}

    def dataset(self) -> dict[str, Json]:
        """Return the live list: every active decision with its stats, marks, and refresh state."""
        with db.read_only_snapshot(self.cfg) as conn:
            rows = conn.execute(LIST).fetchall()
            names = dict(conn.execute("SELECT rules_key, name FROM series WHERE rules_key IS NOT NULL").fetchall())
        result = self.refresher.result
        recovered = {p.name for p in self._recovered.iterdir()} if self._recovered.is_dir() else set[str]()
        scores, scoring = self.scorer.scores(), self.scorer.state()
        eligible = 0
        items: list[Json] = []
        units: dict[str, refresh.Unit] = {}
        decision_ids: dict[str, int] = {}
        for r in rows:
            did = int(r["id"])
            unit = _unit_key(str(r["series_key"]), r["key_kind"], r["digest"], did)
            uid = refresh.unit_id(unit)
            units[uid] = unit
            decision_ids[uid] = did
            s = result.stats.get(did)
            twin = result.twins.get(did)
            image = "own" if r["images"] else "twin" if twin else "recovered" if uid in recovered else "none"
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
                "sd": decision_store.subject_disagrees(nature, subject),
                "fb": None if r["found_by"] is None else str(r["found_by"]),
                "at": str(r["decided_at"]),
                "src": None if r["command"] is None else str(r["command"]),
                "tg": list(r["tags"]),
                "wb": None if r["written_by"] is None else int(r["written_by"]),
                "img": image,
                "t": result.texts.get(str(r["images"] or twin or ""), "")[:TEXT_SHOWN],
                "p": not result.done or did > result.baseline,
                "ml": ml_of(scores.get(uid), image, scoring.meta),
            }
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
        self._units = units
        self._decision_ids = decision_ids
        return {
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
        unit = self._units.get(uid)
        did = self._decision_ids.get(uid)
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
                try:
                    read = question_store.read_info(base / str(folder))
                except (OSError, ValueError):
                    continue
                if "text" in read:
                    info = {"text": read["text"], "reason": "; ".join(read["reasons"])}
                else:
                    info = {"text": "", "reason": read["command"]}
                break
        s = self.refresher.result.stats.get(did)
        return {
            "rows": [dict(zip(r.keys(), r, strict=True)) for r in rows],
            "info": info,
            "top": [] if s is None else [[names.get(sk, sk), n] for sk, n in s.top],
            "samples": [] if s is None else [list(c) for c in s.samples],
            "translation": cast("Json", self.translations.get(uid)),
        }

    def _image_of(self, uid: str) -> score.Found | None:
        unit = self._units.get(uid)
        did = self._decision_ids.get(uid)
        if unit is None or did is None:
            return None
        with db.read_only_snapshot(self.cfg) as conn:
            row = conn.execute(
                db.sql.SQL("SELECT images FROM decision WHERE id = %s AND {}").format(decision_store.ACTIVE),
                (did,),
            ).fetchone()
        twin = self.refresher.result.twins.get(did)
        return score.image_of(self._root, self._recovered, None if row is None else row["images"], twin, uid)

    def image(self, uid: str, which: str) -> Path | None:
        """Return a unit's `unit.png` or `context.png` path, or None."""
        found = self._image_of(uid)
        path = None if found is None else found.folder / f"{which}.png"
        return path if path is not None and path.is_file() else None

    def _active(self, uid: str) -> recover.Unit | None:
        unit = self._units.get(uid)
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
        unit = self._units.get(uid)
        did = self._decision_ids.get(uid)
        active = None if unit is None else self._active(uid)
        if unit is None or did is None or active is None:
            return {"ok": False, "error": "unknown unit or no active decision: reload"}, 404
        s = self.refresher.result.stats.get(did)
        samples = [] if s is None else list(s.samples)
        outcome = self.recoverer.recover(active, samples, use_suwayomi=use_suwayomi, force=force)
        if not outcome.ok:
            return {"ok": False, "error": outcome.note}, 422
        out: dict[str, Json] = {"ok": True, "note": outcome.note}
        out["ml"] = ml_of(None, "recovered", self.scorer.state().meta)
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
        if uid not in self._units:
            return None
        found = self._image_of(uid)
        stored = "" if found is None else _read_text(found.folder.parent, found.folder.name)
        image = None if found is None else found.folder / "unit.png"
        entry = translate.translate_unit(self.translations, uid, stored, image, force=force)
        return cast("dict[str, Json]", {"ok": True, **entry})

    def kavita(self, uid: str) -> dict[str, Json] | None:
        """Return a unit's Kavita links: its series and a sample chapter's file."""
        unit = self._units.get(uid)
        did = self._decision_ids.get(uid)
        if unit is None or did is None:
            return None
        s = self.refresher.result.stats.get(did)
        series_key = unit[0] or (s.top[0][0] if s and s.top else "")
        if not series_key:
            return {"error": "a global decision seen in no series"}
        identity = next((i for sk, i in s.samples if sk == series_key), "") if s else ""
        with db.read_only_snapshot(self.cfg) as conn:
            row = conn.execute(CHAPTER_FILE, (identity, series_key)).fetchone()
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

    def mark(self, body: object) -> dict[str, Json]:
        """Mark units: {units: {unit id: decision id shown}, mark: ok | later | clear, note}; return their state.

        ok: each decision shown gets the reviewed tag (reviewed.set_reviewed), the unit's Later goes, its note stays (a
        note sent replaces it, as for Later);
        later: a Later mark with the note in marks.json; clear: the tag and the unit's mark and note go. The tags change
        in 1 write transaction (db.transaction: never beside an act's), checked there first. Returns every mark and the
        reviewed state of the decisions shown. TypeError or ValueError for a bad body; StaleError when a unit's active
        decision is no longer the one shown: nothing changes then.
        """
        units, kind, note = (body.get(k) for k in ("units", "mark", "note")) if _is_obj_dict(body) else (None,) * 3
        shown = {str(u): d for u, d in units.items() if type(d) is int} if _is_obj_dict(units) else {}
        if not shown or not _is_obj_dict(units) or len(shown) != len(units):
            msg = "units: {unit id: decision id}"
            raise TypeError(msg)
        if kind not in ("ok", "clear", *marks.KINDS) or not isinstance(note, str):
            msg = "mark: ok, later or clear; note: text"
            raise TypeError(msg)
        at = time.strftime("%Y-%m-%dT%H:%M:%S")
        with closing(db.open_database(self.cfg, builds=False)) as conn, db.transaction(conn):
            rows = self._shown(conn, shown)
            if kind != "later":
                reviewed.set_reviewed(conn, list(shown.values()), on=kind == "ok")

        def change(now: dict[str, marks.Mark]) -> None:
            for u, r in rows.items():
                old = now.pop(u, None)
                if kind == "clear":
                    continue
                kept = note or (old["note"] if old else "")
                if kind == "later" or kept:
                    now[u] = marks.Mark(
                        mark="later" if kind == "later" else None,
                        verdict=str(r["nature"]),
                        decider=str(r["determiner"]),
                        at=at,
                        note=kept,
                        decision=int(r["id"]),
                    )

        now = self.marks.apply(change)
        return {
            "marks": cast("Json", now),
            "reviewed": {
                str(r["id"]): kind == "ok" or (kind == "later" and decision_store.REVIEWED in r["tags"])
                for r in rows.values()
            },
        }

    def act(self, body: object) -> dict[str, Json]:
        """Run 1 act or label/tag edit on active decisions."""
        name = body.get("act") if _is_obj_dict(body) else None
        if not _is_obj_dict(body) or name not in ACTS:
            msg = f"act: one of {ACTS}"
            raise TypeError(msg)
        undone, raw, verdict = body.get("undo"), body.get("ids"), body.get("verdict")
        ids = [i for i in raw if type(i) is int] if _is_obj_list(raw) else []
        if name == "undo" and type(undone) is not int:
            msg = "undo: an act id"
            raise TypeError(msg)
        if name != "undo" and (not ids or not _is_obj_list(raw) or len(ids) != len(raw)):
            msg = "ids: a list of decision ids"
            raise TypeError(msg)
        if name == "flip" and (not isinstance(verdict, str) or verdict not in (*redecide.NATURES, "contains-junk")):
            msg = f"verdict: one of {(*redecide.NATURES, 'contains-junk')}"
            raise TypeError(msg)
        with closing(self._writer()) as conn:
            if name == "set-labels":
                return self._set_labels(conn, ids, body)
            if name == "set-tags":
                return self._set_tags(conn, ids, body)
            at = db.now(conn)
            if type(undone) is int and name == "undo":
                new = redecide.undo(conn, undone, at)
                log.info("review tool: junk act %d undid act %d", new, undone)
                return {"act": new, "did": f"undid act {undone}"}
            act, did = self._run(conn, str(name), ids, str(verdict) if isinstance(verdict, str) else "", at)
            log.info("review tool: junk act %d: %s (decisions %s)", act, did, ids)
            out: dict[str, Json] = {"act": act, "did": did}
            try:
                wrote = decision_store.act_rows(conn, act, "wrote")
                if wrote:
                    out["units"] = [
                        refresh.unit_id(_unit_key(str(r["series_key"]), r["key_kind"], r["digest"], int(r["id"])))
                        for r in conn.execute(UNITS, (wrote,))
                    ]
                    with db.transaction(conn):
                        reviewed.set_reviewed(conn, wrote, on=True)
            except (ValueError, db.Error) as e:
                log.exception("review tool: junk act %d's rows not tagged reviewed", act)
                out["warning"] = f"its rows are not tagged reviewed: {e}"
        return out

    @staticmethod
    def _set_labels(conn: db.Connection, ids: list[int], body: dict[object, object]) -> dict[str, Json]:
        subject = body.get("subject")
        origin = body.get("origin")
        if subject is not None and not isinstance(subject, str):
            msg = "subject: string or null"
            raise TypeError(msg)
        if origin is not None and not isinstance(origin, str):
            msg = "origin: string or null"
            raise TypeError(msg)
        with db.transaction(conn):
            for did in ids:
                decision_store.set_subject_origin(conn, did, subject, origin)
        return {"did": "labels updated", "ids": cast("Json", ids)}

    @staticmethod
    def _set_tags(conn: db.Connection, ids: list[int], body: dict[object, object]) -> dict[str, Json]:
        raw_tags = body.get("tags")
        if not _is_obj_list(raw_tags) or not all(isinstance(t, str) for t in raw_tags):
            msg = "tags: list of strings"
            raise TypeError(msg)
        tags = {str(t) for t in raw_tags}
        if decision_store.NO_TRAIN in tags:
            msg = "set-tags cannot set no-train; use no-train / clear-no-train"
            raise ValueError(msg)
        unknown = sorted(tags - set(decision_store.TAGS))
        if unknown:
            msg = f"unknown tag(s): {unknown}"
            raise ValueError(msg)
        with db.transaction(conn):
            for did in ids:
                old = decision_store.get(conn, did)
                if old is None or not old.active:
                    msg = f"decision {did} is not active"
                    raise ValueError(msg)
                keep = tags | {decision_store.NO_TRAIN} if decision_store.NO_TRAIN in old.tags else tags
                ordered = [t for t in decision_store.TAGS if t in keep]
                decision_store.set_tags(conn, did, ordered)
        return {"did": "tags updated", "ids": cast("Json", ids)}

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
            msg = "the database holds newer code: the server stops for it; act again once it runs that code"
            raise StaleCodeError(msg)
        return conn

    def queue_decide(self, body: dict[object, object]) -> junk_queue.Outcome:
        """Decide questions: `{items: [[id, nature[, subject, origin]], ...]}`."""
        raw = body.get("items")
        if not _is_obj_list(raw) or not raw:
            msg = "items: [[question id, nature[, subject, origin]], ...]"
            raise TypeError(msg)
        items: list[review.BatchItem] = []
        for entry in raw:
            if not _is_obj_list(entry) or not (PAIR <= len(entry) <= QUEUE_ITEM_MAX):
                msg = "items: [[question id, nature[, subject, origin]], ...]"
                raise TypeError(msg)
            if type(entry[0]) is not int or not isinstance(entry[1], str):
                msg = "items: [[question id, nature[, subject, origin]], ...]"
                raise TypeError(msg)
            subj = entry[2] if len(entry) >= _SUBJ_LEN and entry[2] is not None else None
            orig = entry[3] if len(entry) >= QUEUE_ITEM_MAX and entry[3] is not None else None
            if (subj is not None and not isinstance(subj, str)) or (orig is not None and not isinstance(orig, str)):
                msg = "items: subject and origin must be strings or null"
                raise TypeError(msg)
            items.append(review.BatchItem(entry[0], review.normalize_verdict(entry[1]), subj, orig))
        with closing(self._writer()) as conn:
            out = junk_queue.decide(self.cfg, conn, items)
        log.info("review tool: junk decide %s; chapters ready %s", items, out["ready"])
        for failure in (out["ready_error"], out["warning"]):
            if failure:
                log.error("review tool: junk decide %s: %s", items, failure)
        return out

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

    @staticmethod
    def _run(conn: db.Connection, name: str, ids: list[int], verdict: str, at: str) -> tuple[int, str]:
        if name in ("no-train", "clear-no-train"):
            clear = name == "clear-no-train"
            return redecide.no_train(conn, ids, at, clear=clear), f"no-train tag {'cleared' if clear else 'set'}"
        if name == "retire":
            return redecide.retire(conn, ids, at), "retired"
        norm = redecide.normalize_nature(verdict)
        return redecide.redecide(conn, ids, norm, at), f"re-decided {norm}"

    @staticmethod
    def _shown(conn: db.Connection, shown: dict[str, int]) -> dict[str, db.Row]:
        rows: dict[str, db.Row] = {}
        for u, did in shown.items():
            row = conn.execute(
                """SELECT d.id, d.series_key, d.nature, d.determiner, d.tags, d.superseded_by, d.retired_by,
                    pk.key_kind, md5(pk.key_value) AS digest
                FROM decision d
                LEFT JOIN LATERAL (
                    SELECT dk.key_kind, dk.key_value FROM decision_key dk
                    WHERE dk.decision_id = d.id AND dk.active
                    ORDER BY CASE dk.key_kind WHEN 'signature' THEN 0 WHEN 'template' THEN 1 ELSE 2 END, dk.key_value
                    LIMIT 1
                ) pk ON TRUE
                WHERE d.id = %s""",
                (did,),
            ).fetchone()
            active = row is not None and row["superseded_by"] is None and row["retired_by"] is None
            if (
                row is None
                or not active
                or refresh.unit_id(_unit_key(str(row["series_key"]), row["key_kind"], row["digest"], int(row["id"])))
                != u
            ):
                msg = f"unit {u}'s decision changed since the page loaded: reload"
                raise StaleError(msg)
            rows[u] = row
        return rows


class StaleError(Exception):
    """A mark's unit is no longer decided by the decision the page showed (409)."""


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

    def _file(self, path: Path, content_type: str) -> None:
        data = path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _png(self, path: Path | None) -> None:
        """Serve an image, 404 for none."""
        if path is None:
            self._json({"error": "no image"}, 404)
        else:
            self._file(path, "image/png")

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
        except (db.Error, OSError, RuntimeError, ValueError) as e:  # RuntimeError: the db module's own errors
            log.exception("GET %s failed", "/".join(parts))
            self._json({"error": f"{type(e).__name__}: {e}"}, 500)

    def _get(self, parts: list[str]) -> None:
        match parts:
            case [""] | ["index.html"]:
                self._file(INDEX, "text/html; charset=utf-8")
            case ["api", "dataset"]:
                self._json(self.app.dataset())
            case ["api", "item", uid]:
                found = self.app.item(uid)
                self._json(found if found is not None else {"error": "unknown unit: reload"}, 200 if found else 404)
            case ["api", "kavita", uid]:
                links = self.app.kavita(uid)
                self._json(links if links is not None else {"error": "unknown unit: reload"}, 200 if links else 404)
            case ["api", "status", *rest]:
                self._status(rest)
            case ["api", "queue", *rest]:
                self._get_queue(rest)
            case ["api", "precache", "status"]:
                self._json(self.app.precache.status)
            case ["api", "image", uid, ("unit" | "context") as which]:
                self._png(self.app.image(uid, which))
            case _:
                self._json({"error": "not found"}, 404)

    def _status(self, rest: list[str]) -> None:
        """Serve the Status tab: the snapshot, or a range's charts (an unknown range: 404)."""
        match rest:
            case []:
                self._json(cast("Json", dashboard.snapshot(self.app.cfg)))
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
        """Return the request's body; ValueError for a Content-Length that is no count of bytes."""
        length = int(self.headers.get("Content-Length", "0"))
        if length < 0:
            msg = "Content-Length below 0"
            raise ValueError(msg)
        return self.rfile.read(length)

    def do_POST(self) -> None:
        """Set marks, recover, precache or translate: same-host, same-origin JSON POSTs only."""
        origin = self.headers.get("Origin")
        if (
            not self._same_host()
            or self.headers.get_content_type() != "application/json"
            or (origin is not None and urlparse(origin).netloc != self.headers.get("Host"))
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
        except (StaleError, errors.Refused) as e:  # a Refused is shown as is
            self._json({"error": str(e)}, 409)
        except StaleCodeError as e:
            self._json({"error": str(e)}, 503)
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
            case ["api", "mark"]:
                self._json(self.app.mark(body))
            case ["api", "act"]:
                self._json(self.app.act(body))
            case ["api", "units"]:
                self._json(units_of(self.app.cfg, body))
            case ["api", "queue", ("decide" | "ready") as button]:
                self._json(
                    cast("Json", self.app.queue_decide(body)) if button == "decide" else self.app.queue_ready(body)
                )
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
    cfg = config.load(args.config)
    logs.setup(cfg, "human-review")
    try:
        return serve(cfg, args.config, args.port, args.bind, args.allow_host)
    except RefusedError as e:
        sys.stderr.write(f"refused: {e}\n")
        return 2


if __name__ == "__main__":
    sys.exit(main())
