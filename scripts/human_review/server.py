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
A 3rd daemon thread sends the open mixed marks' files to Claude, whose proposed cuts it keeps in
<paths.review>/mixed.json (mixed.py, plan mixed-review step 2); the Mixed tab lists them and applies, revises,
rejects or rebuilds a file, or ends a mark (mixed_tab.py, step 3), the mark itself set by the act `mixed`. The Queue
tab (junk_queue.py, plan queue-review) lists the open junk candidates and the junk-stage needs_human chapters, decides
candidates as `junk decide` does and makes ready again the chapters a decision frees. The
Status tab reads the pipeline's state, read only (dashboard.py, plan status-dashboard E1: /api/status and
/api/status/charts/<range>); its controls (plan status-controls E2: POST /api/status/<pause|stop|resume|late|rebuild>)
pause, stop and resume the automation in-process as `state pause [--stop-runs]` and `state resume` do, list `junk
late`'s files and rebuild chosen ones in chunks through `rewrite rebuild` (dashboard.Controls). A batch link (plan
gallery-batches) names decision ids; POST /api/units resolves them, any state, to units, read only.

Stale code: at start it records the schema steps it was loaded with and the fleet version the database stores (the
start is refused when that version is not this program's: fleet.problem); before each refresh and each act it reads
both again and ends the process on any difference, the act not run: exit 1, so systemd (Restart=on-failure) starts the
code now on disk.

Exit 2: refused (a bind beyond loopback with no token or a short one; a token with other than URL-safe characters; an
--allow-host value that is no host:port; paths.review under a folder the program empties or scans; the database's
fleet version not this program's; a marks.json that is no marks file or still holds migrate.py's ok marks:
backfill_reviewed.py turns them; an ml_scores.json, translations.json or mixed.json that is no such file).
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
from manga_pipeline.junk import candidates, ml_features, ml_scorer, redecide, store, where
from scripts.human_review import (
    dashboard,
    junk_queue,
    marks,
    mixed,
    mixed_tab,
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
# The list's columns of each active decision (the key's md5 alone: a frame key is 6 KB).
LIST = store.ACTIVE.join(
    [
        db.sql.SQL(
            "SELECT id, series_key, kind, md5(key) AS digest, verdict, decider, decided_at, source,"
            " chain IS NOT NULL AS chained, credit, bundle, tags, written_by, images, mixed_note"
            " FROM junk_decision WHERE "
        ),
        db.sql.SQL(" ORDER BY id"),
    ]
)
# A unit's active decision, as recovery takes it.
ACTIVE_ROW = db.sql.SQL(
    "SELECT id, series_key, kind, key, verdict, decider FROM junk_decision"
    " WHERE series_key = %s AND kind = %s AND md5(key) = %s AND {}"
).format(store.ACTIVE)
UNIT_ROWS = (
    "SELECT id, verdict, decider, decided_at, source, written_by, superseded_by, retired_by, tags, images"
    " FROM junk_decision WHERE series_key = %s AND kind = %s AND md5(key) = %s ORDER BY id"
)
# A sample chapter's published file and its series' Kavita ids (the Kavita links of an item).
CHAPTER_FILE = """SELECT s.name, s.kavita_library_id, s.kavita_series_id, pf.library_path
    FROM series s LEFT JOIN chapter c ON c.series_id = s.id AND c.identity = %s
    LEFT JOIN published_file pf ON pf.id = c.published_file_id
    WHERE s.rules_key = %s ORDER BY pf.id DESC NULLS LAST LIMIT 1"""
WATCH = """SELECT (SELECT count(*) FROM junk_seen), (SELECT count(*) FROM chapter_edit),
    (SELECT value FROM meta WHERE key = %s), (SELECT string_agg(name, ',' ORDER BY name) FROM schema_step)"""
CODE = "SELECT (SELECT value FROM meta WHERE key = %s), (SELECT string_agg(name, ',' ORDER BY name) FROM schema_step)"
# A batch link's decisions (plan gallery-batches, D1): each id's unit, active or not.
UNITS = "SELECT id, series_key, kind, md5(key) AS digest FROM junk_decision WHERE id = ANY(%s)"
UNITS_MAX = 20000  # ids 1 link may carry (plan gallery-batches step 0: a 180 KB link; 0.18 s to resolve)
ID_MAX = 2**63 - 1  # junk_decision.id is a BIGINT
PAIR = 2  # a Queue decision's item: [candidate id, verdict]
ACTS = ("flip", "retire", "no-train", "clear-no-train", "mixed", "undo")  # the page's act buttons (plan D5, Plan C)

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
    """The last refresh's output: the map's stats by unit, the OCR texts by images folder, and when and how it ended."""

    stats: dict[refresh.Unit, refresh.Stats] = field(default_factory=dict[refresh.Unit, refresh.Stats])
    texts: dict[str, str] = field(default_factory=dict[str, str])
    twins: dict[refresh.Unit, str] = field(default_factory=dict[refresh.Unit, str])  # unit -> a twin's images folder
    baseline: int = 0  # the map's max decision id: a newer decision's counts are pending
    done: bool = False
    at: str = ""
    error: str = ""


def _read_text(root: Path, folder: str) -> str:
    """Return the OCR text of a decision's kept images (info.json), '' when there is none or it is unreadable."""
    for base in (root / candidates.DECIDED, root):
        try:
            return str(candidates.read_info(base / folder).get("text") or "")
        except (OSError, ValueError, AttributeError):
            continue
    return ""


class Refresher:
    """The refresh thread: the map, its stats and the stale-code guard."""

    def __init__(self, cfg: config.Config, stop: Callable[[], object]) -> None:
        """Record the code it was loaded with; RefusedError when the database's fleet version is not this program's.

        stop: ends the server (called from this thread) when the code is stale.
        """
        self.cfg = cfg
        self._stop = stop
        self.stale = False
        self._root = config.abs_path(cfg["paths"]["candidates"])
        self.steps = ",".join(sorted(p.stem for p in db.SCHEMA.glob("*.sql")))
        with db.read_only_snapshot(cfg) as conn:
            problem = fleet.problem(conn, cfg)
            if problem:
                raise RefusedError(problem)
            _, _, self.fleet, _ = db.one_row(conn, WATCH, (fleet.META_KEY,))
        self.result = Result()
        self._state: refresh.State | None = None
        self._watch: tuple[object, ...] = ()
        # Twins (52 s for all of them on Celestia): each active decision with no images is matched once against every
        # decision with kept images, and every one again against those kept since (_kept_max): a newer twin wins.
        self._looked: set[int] = set()
        self._kept_max = 0
        self._twins: dict[refresh.Unit, str] = {}

    def _find_twins(self, active: list[db.Row]) -> dict[refresh.Unit, str]:
        """Return the twins of the active decisions with no images (new ones: all kept images; the rest: newer ones)."""
        bare = [r for r in active if not r["images"]]
        fresh = [r for r in bare if r["id"] not in self._looked]
        with db.read_only_snapshot(self.cfg) as conn:
            if fresh:
                kept = conn.execute(refresh.KEPT).fetchall()
            else:
                kept = conn.execute(refresh.KEPT_SINCE, (self._kept_max,)).fetchall()
        newer = [r for r in kept if r["id"] > self._kept_max]
        rest = [r for r in bare if r["id"] in self._looked]  # looked at before against the older kept rows
        if newer and rest:
            self._twins |= refresh.twins(newer, rest)
        if newer:
            self._kept_max = max(r["id"] for r in newer)
        if fresh:
            self._twins |= refresh.twins(kept, fresh)
            self._looked |= {r["id"] for r in fresh}
        units = {refresh.unit_of(r) for r in active}
        self._twins = {u: f for u, f in self._twins.items() if u in units}
        return dict(self._twins)

    def _guard(self, fleet_version: object, steps: object) -> bool:
        """Stop the server when the database's fleet version or schema steps are no longer those it started with."""
        if fleet_version == self.fleet and steps == self.steps:
            return False
        log.error("the database's fleet version or schema steps changed since start: stopping for the new code")
        self.stale = True
        self._stop()
        return True

    def current(self, conn: db.Connection) -> bool:
        """Whether conn's database still holds the code the server started with; stops the server when it does not."""
        fleet_version, steps = db.one_row(conn, CODE, (fleet.META_KEY,))
        return not self._guard(fleet_version, steps)

    def once(self) -> None:
        """Refresh: a full pass with no map or a stale one, else a tick; skipped when nothing moved since."""
        with db.read_only_snapshot(self.cfg) as conn:
            seen, edits, fleet_version, steps = db.one_row(conn, WATCH, (fleet.META_KEY,))
            if self._guard(fleet_version, steps):
                return
            watch = (store.version(conn), seen, edits)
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
                self._state = None  # a tick that failed part way leaves the map neither old nor new: a full pass next
                raise
            log.info("refresh tick: %d units decided again in %.1fs", redone, time.monotonic() - started)
        else:
            if reason is not None:
                log.warning("refresh: full pass, %s", reason)
                with db.read_only_snapshot(self.cfg) as conn:
                    read = refresh.read(conn, None)
            state = self._state = refresh.full(read)
            self._looked, self._kept_max, self._twins = set(), 0, {}
            log.info("refresh full pass: %d units in %.0fs", len(state.answers), time.monotonic() - started)
        texts = {} if full_pass else dict(self.result.texts)  # once per folder; a full pass reads all again
        for row in read.active:
            if row["images"] and row["images"] not in texts:
                texts[row["images"]] = _read_text(self._root, row["images"])
        twins = self._find_twins(read.active)
        for folder in twins.values():
            if folder not in texts:
                texts[folder] = _read_text(self._root, folder)
        self.result = Result(
            stats=refresh.stats(state, read.active),
            texts=texts,
            twins=twins,
            baseline=state.max_decision,
            done=True,
            at=time.strftime("%Y-%m-%d %H:%M:%S"),
        )
        self._watch = watch  # last: a refresh that failed is tried again at the next interval

    def run(self) -> None:
        """Refresh at once, then every REFRESH_MIN; a failure keeps the last result and shows its error."""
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
                    self.result.done,
                    self.result.at,
                    f"{type(e).__name__}: {e}",
                )
            time.sleep(REFRESH_MIN * 60)


def _is_obj_dict(value: object) -> TypeIs[dict[object, object]]:
    return isinstance(value, dict)


def _is_obj_list(value: object) -> TypeIs[list[object]]:
    return isinstance(value, list)


def ml_of(entry: score.Entry | None, kind: str, verdict: str, image: str, meta: score.Meta | None) -> dict[str, Json]:
    """Return an item's ML state as the page shows it: its status against the live verdict, prob, lin, gate.

    status: not_scorable (a kind the model never scores), no_image, pending (an image not scored yet), error (its image
    could not be read), else undecided, agrees or disagrees (the score's verdict against the decision's).
    """
    out: dict[str, Json] = {"status": "pending", "ml_verdict": None, "prob": None, "lin_prob": None}
    if kind not in ml_features.KINDS:
        return out | {"status": "not_scorable"}
    if entry is None or meta is None:
        return out | {"status": "no_image"} if image == "none" else out
    if "error" in entry:
        return out | {"status": "error", "error": entry["error"]}
    prob = entry.get("prob", 0.0)
    ml = ml_scorer.verdict(prob, meta["junk_threshold"], meta["keep_threshold"])
    status = "undecided" if ml is None else "agrees" if ml == verdict else "disagrees"
    return {
        "status": status,
        "ml_verdict": ml or "undecided",
        "prob": prob,
        "lin_prob": entry.get("lin"),
        "scorable_gate": entry.get("gate"),
    }


def units_of(cfg: config.Config, body: dict[object, object]) -> dict[str, Json]:
    """Return a batch link's units: {ids: [decision id]} -> {units: {id: unit id}, missing: [id]}, any state.

    1 query in 1 read-only snapshot. TypeError for ids that are not a list of positive whole numbers, ValueError for
    more than UNITS_MAX of them.
    """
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
    found = {r["id"]: refresh.unit_id((r["series_key"], r["kind"], r["digest"])) for r in rows}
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
        self, cfg: config.Config, refresher: Refresher, scorer: score.Scorer, review: Path, tab: mixed_tab.Tab
    ) -> None:
        """Serve cfg's database, the refresher's result, the scorer's scores, the Mixed tab and review's files."""
        self.cfg = cfg
        self.refresher = refresher
        self.scorer = scorer
        self.tab = tab
        self.controls = dashboard.Controls(cfg, tab.config_path, self._writer)
        self._previews = review / mixed.FOLDER
        self.marks = marks.Store(review)
        self.translations = translate.Store(review)
        self.recoverer = recover.Recoverer(cfg, review)
        self.precache = Precache()
        self._root = config.abs_path(cfg["paths"]["candidates"])
        self._recovered = review / recover.FOLDER
        self._units: dict[str, refresh.Unit] = {}  # unit id -> unit, of the decisions the last list showed

    def dataset(self) -> dict[str, Json]:
        """Return the live list: every active decision with its unit's stats, the marks and the refresh's state."""
        with db.read_only_snapshot(self.cfg) as conn:
            rows = conn.execute(LIST).fetchall()
            names = dict(conn.execute("SELECT rules_key, name FROM series WHERE rules_key IS NOT NULL").fetchall())
        result = self.refresher.result
        recovered = {p.name for p in self._recovered.iterdir()} if self._recovered.is_dir() else set[str]()
        scores, scoring = self.scorer.scores(), self.scorer.state()
        eligible = 0  # recovered units backfill may copy into decided/
        items: list[Json] = []
        units: dict[str, refresh.Unit] = {}
        for r in rows:
            unit: refresh.Unit = (r["series_key"], r["kind"], r["digest"])
            uid = refresh.unit_id(unit)
            units[uid] = unit
            s = result.stats.get(unit)
            twin = result.twins.get(unit)
            image = "own" if r["images"] else "twin" if twin else "recovered" if uid in recovered else "none"
            item: dict[str, Json] = {
                "u": uid,
                "id": r["id"],
                "s": r["series_key"],
                "k": r["kind"],
                "v": r["verdict"],
                "d": r["decider"],
                "at": r["decided_at"],
                "src": r["source"],
                "ch": r["chained"],
                "cr": r["credit"],
                "b": r["bundle"],
                "tg": r["tags"],
                "wb": r["written_by"],
                "mx": r["mixed_note"],
                "img": image,
                "t": result.texts.get(r["images"] or twin or "", "")[:TEXT_SHOWN],
                "p": not result.done or r["id"] > result.baseline,
                "ml": ml_of(scores.get(uid), r["kind"], r["verdict"], image, scoring.meta),
            }
            eligible += image == "recovered" and r["kind"] in recover.ELIGIBLE and r["decider"] != store.ML
            if s is not None:
                item |= {
                    "dc": s.direct,
                    "ac": s.agreed,
                    "ec": s.edited,
                    "tc": s.chapters,
                    "ts": s.series,
                    "top": [names.get(sk, sk) for sk, _ in s.top[:TOP_SHOWN]],
                    "cl": s.cluster,
                    "cc": s.cluster_chapters,
                    "cs": s.cluster_series,
                }
            items.append(item)
        self._units = units
        return {
            "items": items,
            "marks": cast("Json", self.marks.all()),
            "refresh": {"done": result.done, "at": result.at, "error": result.error},
            "ml_meta": cast(
                "Json", {**(scoring.meta or {}), "off": scoring.off, "done": scoring.done, "error": scoring.error}
            ),
            "recovered_eligible_count": eligible,
            "mixed": self.tab.runner.status,
        }

    def item(self, uid: str) -> dict[str, Json] | None:
        """Return 1 unit's details: its decision rows (history too), its stats in full and its kept images' info."""
        unit = self._units.get(uid)
        if unit is None:
            return None
        with db.read_only_snapshot(self.cfg) as conn:
            rows = conn.execute(UNIT_ROWS, unit).fetchall()
            names = dict(conn.execute("SELECT rules_key, name FROM series WHERE rules_key IS NOT NULL").fetchall())
        active = next((r for r in rows if r["superseded_by"] is None and r["retired_by"] is None), None)
        info: dict[str, Json] = {}
        folder = (active["images"] if active is not None else None) or self.refresher.result.twins.get(unit)
        if folder:
            for base in (self._root / candidates.DECIDED, self._root):
                try:
                    read = candidates.read_info(base / folder)
                except (OSError, ValueError):
                    continue
                info = {"text": read.get("text", ""), "reason": read.get("reason", "")}
                break
        s = self.refresher.result.stats.get(unit)
        return {
            "rows": [dict(zip(r.keys(), r, strict=True)) for r in rows],
            "info": info,
            "top": [] if s is None else [[names.get(sk, sk), n] for sk, n in s.top],
            "samples": [] if s is None else [list(c) for c in s.samples],
            "cites": [] if s is None else [list(c) for c in s.cites],
            "translation": cast("Json", self.translations.get(uid)),
        }

    def _image_of(self, uid: str) -> score.Found | None:
        """Return the image a unit of the last list shows (score.image_of), None for none or an unknown unit."""
        unit = self._units.get(uid)
        if unit is None:
            return None
        with db.read_only_snapshot(self.cfg) as conn:
            row = conn.execute(
                db.sql.SQL(
                    "SELECT images FROM junk_decision WHERE series_key = %s AND kind = %s AND md5(key) = %s AND "
                )
                + store.ACTIVE,
                unit,
            ).fetchone()
        twin = self.refresher.result.twins.get(unit)
        return score.image_of(self._root, self._recovered, None if row is None else row["images"], twin, uid)

    def image(self, uid: str, which: str) -> Path | None:
        """Return a unit's image (unit or context) of the image it shows."""
        found = self._image_of(uid)
        path = None if found is None else found.folder / f"{which}.png"
        return path if path is not None and path.is_file() else None

    def _active(self, uid: str) -> recover.Unit | None:
        """Return a unit of the last list's active decision now, None when the unit is unknown or has none."""
        unit = self._units.get(uid)
        if unit is None:
            return None
        with db.read_only_snapshot(self.cfg) as conn:
            row = conn.execute(ACTIVE_ROW, unit).fetchone()
        if row is None:
            return None
        return recover.Unit(row["id"], row["series_key"], row["kind"], row["key"], row["verdict"], row["decider"])

    def recover(self, uid: str, *, use_suwayomi: bool, force: bool) -> tuple[dict[str, Json], int]:
        """Recover a unit's images, then score it; return the reply and its HTTP status (404 unknown, 422 not found)."""
        unit = self._units.get(uid)
        active = None if unit is None else self._active(uid)
        if unit is None or active is None:
            return {"ok": False, "error": "unknown unit or no active decision: reload"}, 404
        s = self.refresher.result.stats.get(unit)
        samples = [] if s is None else list(s.samples)
        outcome = self.recoverer.recover(active, samples, use_suwayomi=use_suwayomi, force=force)
        if not outcome.ok:
            return {"ok": False, "error": outcome.note}, 422
        out: dict[str, Json] = {"ok": True, "note": outcome.note}
        try:
            entry = self.scorer.rescore(unit)
        except Exception as e:  # recovered: a scoring failure is shown, not lost
            log.exception("scoring unit %s after its recovery failed", uid)
            out["ml_error"] = f"{type(e).__name__}: {e}"
        else:
            meta = self.scorer.state().meta
            out["ml"] = ml_of(entry, active.kind, active.verdict, "recovered", meta)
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
        """Return a unit's Kavita links: its series (its own, else its top series) and a sample chapter's file."""
        unit = self._units.get(uid)
        if unit is None:
            return None
        s = self.refresher.result.stats.get(unit)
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
                old = now.pop(u, None)  # Clear: the mark and the note go
                if kind == "clear":
                    continue
                kept = note or (old["note"] if old else "")  # a mark sent with no note keeps the unit's
                if kind == "later" or kept:
                    now[u] = marks.Mark(
                        mark="later" if kind == "later" else None,
                        verdict=r["verdict"],
                        decider=r["decider"],
                        at=at,
                        note=kept,
                        decision=r["id"],
                    )

        # marks.json once the tags are committed: a failed write leaves them set, shown so on reload
        now = self.marks.apply(change)
        return {
            "marks": cast("Json", now),
            "reviewed": {
                str(r["id"]): kind == "ok" or (kind == "later" and store.REVIEWED in r["tags"]) for r in rows.values()
            },
        }

    def act(self, body: object) -> dict[str, Json]:
        """Run 1 act at once (plan D5); return its id and what it did.

        body: {act: flip | retire | no-train | clear-no-train, ids: [decision id], verdict}, {act: mixed, ids, note}
        or {act: undo, undo: act id}; the reply's units: the units of the rows it wrote (a batch link adds them).
        ids are a cluster's members or 1 decision: 1 act over them, all or none. flip:
        redecide.redecide to verdict, but a global junk seen in no series is retired (redecide.retire) and the reply
        says so; retire: redecide.retire (verdict: the other one, as `junk redecide --retire` takes it); no-train,
        clear-no-train: redecide.no_train; mixed: redecide.mixed with note (plan mixed-review: the Mark button); undo:
        redecide.undo. The rows an act wrote then get the reviewed tag (a person's act is a review, plan junk-tags), in
        a 2nd transaction: an act opens its own. An undo tags nothing: the rows it makes active again stay as they
        were. TypeError for a bad body; errors.Refused as the act refuses; StaleCodeError
        when the database's fleet version or schema steps changed since start: nothing runs and the server stops.
        """
        name = body.get("act") if _is_obj_dict(body) else None
        if not _is_obj_dict(body) or name not in ACTS:
            msg = f"act: one of {ACTS}"
            raise TypeError(msg)
        undone, raw, verdict, note = body.get("undo"), body.get("ids"), body.get("verdict"), body.get("note")
        ids = [i for i in raw if type(i) is int] if _is_obj_list(raw) else []
        if name == "undo" and type(undone) is not int:
            msg = "undo: an act id"
            raise TypeError(msg)
        if name != "undo" and (not ids or not _is_obj_list(raw) or len(ids) != len(raw)):
            msg = "ids: a list of decision ids"
            raise TypeError(msg)
        if name in ("flip", "retire") and verdict not in redecide.VERDICTS:
            msg = f"verdict: one of {redecide.VERDICTS}"
            raise TypeError(msg)
        if name == "mixed" and not isinstance(note, str):
            msg = "note: text"
            raise TypeError(msg)
        with closing(self._writer()) as conn:
            at = db.now(conn)
            if type(undone) is int and name == "undo":
                new = redecide.undo(conn, undone, at)
                log.info("review tool: junk act %d undid act %d", new, undone)
                return {"act": new, "did": f"undid act {undone}"}
            if name == "mixed":
                act, did = redecide.mixed(conn, ids, str(note), at), "mixed mark set"
            else:
                act, did = self._run(conn, str(name), ids, str(verdict), at)
            log.info("review tool: junk act %d: %s (decisions %s)", act, did, ids)
            out: dict[str, Json] = {"act": act, "did": did}
            try:  # the act is committed: its id goes back whatever happens to the tag
                wrote = store.act_rows(conn, act, "wrote")
                # the units it wrote: a batch link keeps them in view (a global junk's keeps are series units)
                out["units"] = [
                    refresh.unit_id((r["series_key"], r["kind"], r["digest"])) for r in conn.execute(UNITS, (wrote,))
                ]
                with db.transaction(conn):
                    reviewed.set_reviewed(conn, wrote, on=True)
            except (ValueError, db.Error) as e:  # ValueError: a row it wrote changed between the 2 transactions
                log.exception("review tool: junk act %d's rows not tagged reviewed", act)
                out["warning"] = f"its rows are not tagged reviewed: {e}"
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
            msg = "the database holds newer code: the server stops for it; act again once it runs that code"
            raise StaleCodeError(msg)
        return conn

    def queue_decide(self, body: dict[object, object]) -> junk_queue.Outcome:
        """Decide candidates: {items: [[candidate id, junk | keep], ...]}; TypeError for a bad body."""
        raw = body.get("items")
        pairs = [p for p in raw if _is_obj_list(p)] if _is_obj_list(raw) else []
        items = [(p[0], p[1]) for p in pairs if len(p) == PAIR and type(p[0]) is int and isinstance(p[1], str)]
        if not items or not _is_obj_list(raw) or len(items) != len(raw):
            msg = "items: [[candidate id, verdict], ...]"
            raise TypeError(msg)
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

    def preview(self, unit: str, fid: str, name: str) -> Path | None:
        """Return a pair's preview PNG (a name its pair lists), None for none."""
        pair = self.tab.store.all().get(unit, {}).get(int(fid)) if fid.isdecimal() else None
        if pair is None or name not in pair["previews"]:
            return None
        path = self._previews / unit / fid / name
        return path if path.is_file() else None

    def mixed_button(self, button: str, body: dict[object, object]) -> dict[str, Json]:
        """Run 1 of the Mixed tab's buttons: body {unit, file, note}; TypeError for a bad body, errors.Refused."""
        unit, fid, note = body.get("unit"), body.get("file"), body.get("note")
        if not isinstance(unit, str) or (button != "done" and type(fid) is not int):
            msg = "unit: a unit id; file: a file id"
            raise TypeError(msg)
        if button == "done":
            return self.tab.done(unit)
        file_id = int(str(fid))
        if button == "revise":
            if not isinstance(note, str):
                msg = "note: text"
                raise TypeError(msg)
            return self.tab.revise(unit, file_id, note)
        buttons = {"apply": self.tab.apply, "reject": self.tab.reject, "rebuild": self.tab.rebuild, "add": self.tab.add}
        return buttons[button](unit, file_id)

    @staticmethod
    def _run(conn: db.Connection, name: str, ids: list[int], verdict: str, at: str) -> tuple[int, str]:
        """Run act name over the decisions ids; return the act's id and what it did."""
        if name in ("no-train", "clear-no-train"):
            clear = name == "clear-no-train"
            return redecide.no_train(conn, ids, at, clear=clear), f"no-train tag {'cleared' if clear else 'set'}"
        if name == "retire":
            return redecide.retire(conn, ids, verdict, at), "retired"
        row = store.get(conn, ids[0]) if len(ids) == 1 else None
        if (
            row is not None
            and store.is_active(row)
            and row["series_key"] == store.GLOBAL
            and (row["verdict"], verdict) == ("junk", "keep")
            and not where.decided_by(conn, row)
        ):
            return redecide.retire(conn, ids, verdict, at), "retired: a global junk decision seen in no series"
        return redecide.redecide(conn, ids, verdict, at), f"re-decided {verdict}"

    @staticmethod
    def _shown(conn: db.Connection, shown: dict[str, int]) -> dict[str, db.Row]:
        """Return each unit's decision shown, by unit; StaleError when it is not the unit's active decision now."""
        rows: dict[str, db.Row] = {}
        for u, did in shown.items():  # by the decision id shown: works after a server restart too
            row = conn.execute(
                "SELECT id, series_key, kind, md5(key) AS digest, verdict, decider, tags, superseded_by, retired_by"
                " FROM junk_decision WHERE id = %s",
                (did,),
            ).fetchone()
            if (
                row is None
                or not store.is_active(row)
                or refresh.unit_id((row["series_key"], row["kind"], row["digest"])) != u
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
            case ["api", "mixed", *rest]:
                self._get_mixed(rest)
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

    def _get_mixed(self, rest: list[str]) -> None:
        """Serve the Mixed tab's list or a pair's preview (/api/mixed/...)."""
        match rest:
            case []:
                self._json(self.app.tab.listing())
            case ["preview", unit, fid, name]:
                self._png(self.app.preview(unit, fid, name))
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
            case ["api", "status", ("pause" | "stop" | "resume" | "late" | "rebuild") as action]:
                self._json(cast("Json", self._control(action, body)))
            case ["api", "mixed", ("apply" | "revise" | "reject" | "rebuild" | "add" | "done") as button]:
                self._json(self.app.mixed_button(button, body))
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
        """Run 1 of the Status tab's controls (dashboard.Controls): pause, stop, resume, late or rebuild.

        rebuild's body: {ids: [file id, ...]}; TypeError for a bad body.
        """
        controls = self.app.controls
        if action in ("pause", "stop"):
            return controls.pause(stop=action == "stop")
        if action == "resume":
            controls.resume()
            return {"did": "automation resumed"}
        if action == "late":
            return controls.late()
        raw = body.get("ids")
        ids = [i for i in raw if type(i) is int and i > 0] if _is_obj_list(raw) else []
        if not _is_obj_list(raw) or len(ids) != len(raw):
            msg = "ids: a list of file ids"
            raise TypeError(msg)
        return controls.rebuild(ids)


def serve(cfg: config.Config, config_path: str | None, port: int, bind: ipaddress.IPv4Address, allow: list[str]) -> int:
    """Run the server until the refresher finds the code stale (exit 1); RefusedError when it cannot start.

    config_path: the --config the server was started with, which the Mixed tab's commands run with.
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
        mixed.read(review / mixed.FILE)
        scorer = score.Scorer(cfg, review, lambda: refresher.result.twins)
    except (score.ScoresError, translate.TranslationsError, mixed.MixedError) as e:
        raise RefusedError(str(e)) from e
    runner = mixed.Runner(cfg, review, refresher.current)
    Handler.app = App(cfg, refresher, scorer, review, mixed_tab.Tab(cfg, config_path, runner))
    Handler.hosts = allowed | {f"{HOST}:{port}", f"localhost:{port}"}
    Handler.token = token
    threading.Thread(target=refresher.run, name="refresh", daemon=True).start()
    threading.Thread(target=scorer.run, name="score", daemon=True).start()
    threading.Thread(target=runner.run, name="mixed", daemon=True).start()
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
