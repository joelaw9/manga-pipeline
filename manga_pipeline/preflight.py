"""Preflight (SPEC "Preflight"): the run's hard and soft requirements, checked before its work.

A check is a function of the config returning the problem text, or None when the requirement holds; it turns its own
errors into problem text. A new check is a function and its Check here (a MachineCheck when it reads the machine's own
settings alone), plus its place in the command table's check lists (cli.py).
"""

import logging
import shutil
import sys
import urllib.parse
from collections.abc import Callable, Sequence
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from PIL import features as pil_features

from manga_pipeline import config, db, fleet, inpaint, notify
from manga_pipeline.clients import suwayomi
from manga_pipeline.convert import tools, vship
from manga_pipeline.junk import ml_scorer, ocr

if sys.platform == "win32":
    import winreg

log = logging.getLogger(__name__)
HARD, SOFT = "hard", "soft"
MIB = 1024 * 1024
MAX_BUDGET_MINUTES = 230  # leaves 10 min under the 4-hour systemd/Windows kill limit
OWNER_FILE = config.OWNER_FILE
LONG_PATHS_KEY = r"SYSTEM\CurrentControlSet\Control\FileSystem"


@dataclass(frozen=True)
class Check:
    """A preflight check: its name, its level (HARD or SOFT) and its function of the config returning the problem."""

    name: str
    level: str  # HARD: the run cannot work without it; SOFT: it can, with a warning
    run: Callable[[config.Config], str | None]


@dataclass(frozen=True)
class MachineCheck(Check):
    """A check that reads no shared setting, so a command that has none can run it (SPEC "Config")."""

    run: Callable[[config.MachineConfig], str | None]


class CheckOf[C](Protocol):
    """A check whose function takes a C: what run needs of it."""

    @property
    def name(self) -> str:
        """The check's name."""
        ...

    @property
    def level(self) -> str:
        """Its level, HARD or SOFT."""
        ...

    @property
    def run(self) -> Callable[[C], str | None]:
        """Its function."""
        ...


class PreflightError(RuntimeError):
    """A hard check failed; the message names every failed hard check (exit 4)."""


def owner_file(cfg: config.MachineConfig) -> Path:
    """Return the share's owner file: it holds the id of the database that owns the share (SPEC "State")."""
    return config.owner_file(cfg)


def share_present(cfg: config.MachineConfig) -> bool:
    """Return whether the share is mounted: its folders there (the share folders check) and its owner file.

    paths.library can be the mount point itself, which is there while the share is not mounted; the owner file is not.
    """
    return config.share_present(cfg, suwayomi.MANGAS_FOLDER)


def python_version(_cfg: config.MachineConfig, version: tuple[int | str, ...] = sys.version_info) -> str | None:
    """Check that Python is 3.13 or later."""
    if version < (3, 13):
        return f"Python 3.13 or later is required, this is {version[0]}.{version[1]}"
    return None


def free_space(cfg: config.MachineConfig) -> str | None:
    """Check that logging.dir's drive has preflight.min_free_mb MiB free; 0 skips the check, below 0 is a problem."""
    # The drive is what counts; logging.dir itself may not exist yet (console-only commands never create it).
    return _floor(config.abs_path(cfg["logging"]["dir"]), cfg["preflight"]["min_free_mb"], "preflight.min_free_mb")


def share_space(cfg: config.Config) -> str | None:
    """Check that paths.library's drive has preflight.min_share_free_mb MiB free; 0 skips, below 0 is a problem."""
    want = cfg["preflight"]["min_share_free_mb"]
    return _floor(config.abs_path(cfg["paths"]["library"]), want, "preflight.min_share_free_mb")


def _floor(wanted: Path, want: int, key: str) -> str | None:
    """Return the problem when wanted's drive has under want MiB free; want 0 skips, below 0 is itself the problem."""
    if want < 0:
        return f"{key} must be 0 or more, got {want}"
    if want == 0:
        return None
    return _below(wanted, want, key)


def _below(wanted: Path, want: int, key: str) -> str | None:
    """Return the problem when the drive of wanted (measured at its nearest existing folder) has under want MiB free."""
    folder = next((p for p in (wanted, *wanted.parents) if p.exists()), None)
    if folder is None:
        return f"cannot read free space at {wanted}: no part of the path exists"
    try:
        free = shutil.disk_usage(folder).free // MIB
    except OSError as e:
        return f"cannot read free space at {folder}: {e}"
    if free < want:
        return f"{free} MiB free at {folder}, below {key} {want}"
    return None


def folder_layout(cfg: config.MachineConfig) -> str | None:
    """Check that the folders `state reset` empties hold nothing else the pipeline keeps.

    Those folders are paths.staging, paths.scratch and paths.candidates.
    """
    try:
        paths = {
            key: config.abs_path(cfg["paths"][key]).resolve()
            for key in (
                "downloads",
                "library",
                "staging",
                "scratch",
                "candidates",
                "retention",
                "covers",
                "naming_overrides",
                "ml_models",
            )
        }
        kept = {
            "paths.downloads": paths["downloads"],
            "paths.library": paths["library"],
            "paths.retention": paths["retention"],
            "paths.covers": paths["covers"],
            "paths.naming_overrides": paths["naming_overrides"],
            "paths.ml_models": paths["ml_models"],
            "logging.dir": config.abs_path(cfg["logging"]["dir"]).resolve(),
            "the project root": config.ROOT.resolve(),
        }
    except OSError as e:
        return f"cannot resolve a configured folder: {e}"
    problems: list[str] = []
    emptied = ("staging", "scratch", "candidates")
    for key in emptied:
        folder = paths[key]
        others = {f"paths.{o}": paths[o] for o in emptied if o != key}
        for name, path in {**kept, **others}.items():
            if path.is_relative_to(folder):
                problems.append(f"paths.{key} {folder} contains {name} {path}")
        problems.extend(
            f"paths.{key} {folder} lies inside {name} {kept[name]}"
            for name in ("paths.downloads", "paths.library")
            if folder.is_relative_to(kept[name]) and folder != kept[name]
        )
    retention = paths["retention"]
    problems.extend(
        f"paths.retention {retention} and {name} {kept[name]} overlap"
        for name in ("paths.downloads", "paths.library")
        if retention.is_relative_to(kept[name]) or kept[name].is_relative_to(retention)
    )
    return "; ".join(problems) or None


def staging_folder(cfg: config.MachineConfig) -> str | None:
    """Check that paths.staging is an existing folder."""
    return config.missing_folders(cfg, ("staging",))


def share_folders(cfg: config.MachineConfig) -> str | None:
    """Check that the share folders exist and paths.retention shares a filesystem with downloads, library and staging.

    The folders: paths.downloads and its Suwayomi mangas folder, paths.library, paths.staging, paths.retention,
    paths.candidates and paths.covers.
    """
    return config.share_folders(cfg, suwayomi.MANGAS_FOLDER)


def workflow_settings(cfg: config.Config) -> str | None:
    """Check convert.workers, convert.page_threads, convert.run_budget_minutes, and the shared settings."""
    conv = cfg["convert"]
    problems: list[str] = []
    if conv["workers"] < 1:
        problems.append(f"convert.workers must be at least 1, got {conv['workers']}")
    if conv["page_threads"] < 1:
        problems.append(f"convert.page_threads must be at least 1, got {conv['page_threads']}")
    budget = conv["run_budget_minutes"]
    if not 1 <= budget <= MAX_BUDGET_MINUTES:
        problems.append(f"convert.run_budget_minutes must be between 1 and {MAX_BUDGET_MINUTES}, got {budget}")
    if shared := shared_settings(cfg):
        problems.append(shared)
    return "; ".join(problems) or None


def incident_settings(cfg: config.Config) -> str | None:
    """Check the incidents thresholds (>= 1) and notify.digest_over (1..notify.MAX_DIGEST_OVER)."""
    problems: list[str] = []
    inc = cfg["incidents"]
    for name in (
        "stall_hours",
        "unmatched_hours",
        "pause_max_hours",
        "metadata_overdue_hours",
        "ml_retrain_decisions",
        "kavita_write_fail_threshold",
    ):
        value = inc[name]
        if value < 1:
            problems.append(f"incidents.{name} must be at least 1, got {value}")
    digest_over = cfg["notify"]["digest_over"]
    if not 1 <= digest_over <= notify.MAX_DIGEST_OVER:
        problems.append(f"notify.digest_over must be between 1 and {notify.MAX_DIGEST_OVER}, got {digest_over}")
    return "; ".join(problems) or None


def shared_settings(cfg: config.Config) -> str | None:
    """Check the shared settings' minimums, complete_months above recent_months, and list element types."""
    problems: list[str] = []
    if inc := incident_settings(cfg):
        problems.append(inc)
    for key, low in (
        ("preflight.min_share_free_mb", 0),
        ("workflow.attempt_limit", 1),
        ("intake.settle_minutes", 1),
        ("kavita.library_id", 1),
        ("kavita.rescan_after_minutes", 1),
        ("export.retention_days", 0),
        ("export.rewrites_open", 0),
        ("sources.download_timeout_hours", 1),
        ("junk.review_limit", 1),
        ("junk.review_batch", 1),
        ("junk.review_min", 0),
        ("junk.review_max_wait_minutes", 1),
        ("junk.resolve_batch", 1),
        ("junk.ml_audit_keep_every", 0),
        ("junk.ml_audit_junk_every", 0),
        *((f"metadata.{name}", 1) for name in cfg["metadata"]),
    ):
        section, name = key.split(".")
        if cfg[section][name] < low:
            problems.append(f"{key} must be at least {low}, got {cfg[section][name]}")
    metadata = cfg["metadata"]
    if metadata["complete_months"] <= metadata["recent_months"]:
        problems.append("metadata.complete_months must be above metadata.recent_months")
    for key, label, items in (
        ("series.only", "series names", cfg["series"]["only"]),
        ("sources.ranking", "source names", cfg["sources"]["ranking"]),
        ("validate.non_chapter_names", "names", cfg["validate"]["non_chapter_names"]),
        ("junk.keywords", "terms", cfg["junk"]["keywords"]),
        ("junk.weak", "terms", cfg["junk"]["weak"]),
        ("junk.paired", "terms", cfg["junk"]["paired"]),
        ("junk.suppress", "terms", cfg["junk"]["suppress"]),
    ):
        if not all(_is_str(item) for item in items):
            problems.append(f"{key} must list {label} as text, got {items!r}")
    return "; ".join(problems) or None


def _is_str(value: object) -> bool:
    return isinstance(value, str)


def service_settings(cfg: config.Config) -> str | None:
    """Check what the Suwayomi and Kavita clients need (SPEC "Services"). A value is never shown: one is a secret."""
    problems: list[str] = []
    for key, value in (("suwayomi.url", cfg["suwayomi"]["url"]), ("kavita.url", cfg["kavita"]["url"])):
        parts = urllib.parse.urlsplit(value) if _is_str(value) else None
        if parts is None or parts.scheme not in ("http", "https") or not parts.netloc:
            problems.append(f"{key} must be an http or https URL")
    key = cfg["kavita"]["api_key"]
    if not isinstance(key, str) or not key.strip():
        problems.append(f"kavita.api_key is not set (env {config.ENV_PREFIX}_KAVITA_API_KEY)")
    path_map = cfg["paths"]["kavita_path_map"]
    if not path_map:
        problems.append("paths.kavita_path_map is empty: it maps each Kavita path prefix to its local prefix")
    elif not all(_is_str(text) and text for entry in path_map.items() for text in entry):
        problems.append("paths.kavita_path_map must map non-empty strings to non-empty strings")
    elif len({prefix.rstrip("/") for prefix in path_map}) < len(path_map):
        problems.append("paths.kavita_path_map has 2 keys that are the same prefix but for a trailing /")
    return "; ".join(problems) or None


def discord_settings(cfg: config.MachineConfig) -> str | None:
    """Check notify.discord_webhook: unset (Discord off), or an https URL with a host (SPEC "Needs human").

    The value is never shown: it is a secret whole.
    """
    url = cfg["notify"]["discord_webhook"]
    if url is None:
        return None
    parts = urllib.parse.urlsplit(url) if _is_str(url) else None
    if (
        parts is None
        or parts.scheme != "https"
        or not parts.netloc
        or not url.isprintable()
        or any(c.isspace() for c in url)
    ):
        return (
            "notify.discord_webhook must be an https URL with a host and no spaces or control characters "
            f"(env {config.ENV_PREFIX}_NOTIFY_DISCORD_WEBHOOK)"
        )
    return None


def discord_webhook(cfg: config.Config) -> str | None:
    """Check that notify.discord_webhook is set: `watch` has nowhere else to send (SPEC "Needs human")."""
    if cfg["notify"]["discord_webhook"] is None:
        return f"notify.discord_webhook is not set: nowhere to send (env {config.ENV_PREFIX}_NOTIFY_DISCORD_WEBHOOK)"
    return None


def share_ownership(cfg: config.Config) -> str | None:
    """Check that the share's owner file holds this database's id (SPEC "State"); the database is not upgraded."""
    path = owner_file(cfg)
    try:
        owner = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return f"{path} is missing: the share is not mounted, or no database adopted it (state adopt --yes)"
    except OSError as e:
        return f"cannot read {path}: {e}"
    try:
        mine = db.peek_id(cfg)  # applies nothing: a run refused here must not have upgraded the database
    except db.NoDatabaseError as e:
        return f"{path} holds database id {owner!r}, and there is {e}"
    except (db.CannotConnectError, db.Error) as e:
        return f"cannot read the database id: {e}"
    if owner != mine:
        return f"{path} holds database id {owner!r}, this database is {mine!r} (state adopt --yes moves the share)"
    return None


def image_tools(cfg: config.MachineConfig) -> str | None:
    """Check that every image tool and vship is an existing file, and that Pillow decodes AVIF."""
    problems: list[str] = []
    missing = [
        f"tools.{name} {path}"
        for name in (*tools.NAMES, "vship")
        if not (path := config.abs_path(cfg["tools"][name])).is_file()
    ]
    if missing:
        problems.append(f"not an existing file: {', '.join(missing)}")
    if avif := _pillow_avif():
        problems.append(avif)
    return "; ".join(problems) or None


def _pillow_avif() -> str | None:
    """Check that Pillow decodes AVIF."""
    return None if pil_features.check("avif") else "Pillow lacks AVIF support"


def scorer_settings(cfg: config.MachineConfig) -> str | None:
    """Check convert.gpu (>= 0) and convert.score_threads (>= 1) without loading the Vship library."""
    gpu, threads = cfg["convert"]["gpu"], cfg["convert"]["score_threads"]
    problems: list[str] = []
    if gpu < 0:
        problems.append(f"convert.gpu must be 0 or more, got {gpu}")
    if threads < 1:
        problems.append(f"convert.score_threads must be at least 1, got {threads}")
    return "; ".join(problems) or None


def scorer(cfg: config.MachineConfig) -> str | None:
    """Check convert.gpu / convert.score_threads and that the vship scorer loads from tools.vship."""
    if problem := scorer_settings(cfg):
        return problem
    gpu, threads = cfg["convert"]["gpu"], cfg["convert"]["score_threads"]
    try:
        vship.Scorer(config.abs_path(cfg["tools"]["vship"]), gpu=gpu, threads=threads)
    except (OSError, vship.VshipError) as e:
        return str(e)
    return None


def scratch_space(cfg: config.Config) -> str | None:
    """Check that paths.scratch's drive has convert.min_scratch_free_mb MiB free; below 0 is a problem."""
    want = cfg["convert"]["min_scratch_free_mb"]
    if want < 0:
        return f"convert.min_scratch_free_mb must be 0 or more, got {want}"
    return _below(config.abs_path(cfg["paths"]["scratch"]), want, "convert.min_scratch_free_mb")


def claude_settings(cfg: config.MachineConfig) -> str | None:
    """Check Claude executable, token, and session/budget timeouts (within the 4h systemd limit)."""
    problems: list[str] = []
    junk = cfg["junk"]
    if shutil.which(junk["claude_path"]) is None:
        problems.append(f"junk.claude_path {junk['claude_path']!r} is no executable (path or name on PATH)")
    token = junk["claude_token"]
    if not isinstance(token, str) or not token.strip():
        problems.append("junk.claude_token is not a non-blank string (set MANGA_PIPELINE_JUNK_CLAUDE_TOKEN)")
    review_timeout = junk["review_timeout_minutes"]
    if not 1 <= review_timeout <= MAX_BUDGET_MINUTES:
        problems.append(f"junk.review_timeout_minutes must be between 1 and {MAX_BUDGET_MINUTES}, got {review_timeout}")
    resolve_timeout = junk["resolve_timeout_minutes"]
    resolve_budget = junk["resolve_budget_minutes"]
    if resolve_timeout < 1:
        problems.append(f"junk.resolve_timeout_minutes must be at least 1, got {resolve_timeout}")
    if resolve_budget < 1:
        problems.append(f"junk.resolve_budget_minutes must be at least 1, got {resolve_budget}")
    if resolve_timeout >= 1 and resolve_budget >= 1 and resolve_timeout + resolve_budget > MAX_BUDGET_MINUTES:
        problems.append(
            f"junk.resolve_timeout_minutes + junk.resolve_budget_minutes must be at most {MAX_BUDGET_MINUTES},"
            f" got {resolve_timeout + resolve_budget}"
        )
    return "; ".join(problems) or None


def ocr_device(cfg: config.Config) -> str | None:
    """junk.ocr_device is known and its provider loads; junk.ocr_workers at least 1, and 1 on dml (SPEC "Preflight")."""
    device, workers = cfg["junk"]["ocr_device"], cfg["junk"]["ocr_workers"]
    problems: list[str] = []
    if workers < 1:
        problems.append(f"junk.ocr_workers must be at least 1, got {workers}")
    elif device == "dml" and workers > 1:
        problems.append(f"junk.ocr_workers must be 1 on dml (DirectML crashes on 2 sessions at once), got {workers}")
    problem = ocr.provider_problem(device, ocr.models_dir(cfg))
    if problem:
        problems.append(problem)
    return "; ".join(problems) or None


def junk_word_lists(cfg: config.Config) -> str | None:
    """junk.weak and junk.paired hold only terms of junk.keywords (SPEC "Preflight")."""
    return ocr.word_list_problem(cfg["junk"])


def naming_overrides(cfg: config.Config) -> str | None:
    """Check that paths.naming_overrides is an existing folder."""
    return config.missing_folders(cfg, ("naming_overrides",))


def long_paths_value() -> int | None:
    """Windows' LongPathsEnabled registry value, or None when it is absent."""
    if sys.platform != "win32":
        msg = "LongPathsEnabled is a Windows registry value"
        raise RuntimeError(msg)
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, LONG_PATHS_KEY) as key:
            return winreg.QueryValueEx(key, "LongPathsEnabled")[0]
    except FileNotFoundError:
        return None


def long_paths(_cfg: config.Config) -> str | None:
    """On Windows, paths of 260 or more characters open (SPEC "Preflight"); elsewhere they always do."""
    if sys.platform != "win32":
        return None
    try:
        value = long_paths_value()
    except OSError as e:
        return f"cannot read LongPathsEnabled under HKLM\\{LONG_PATHS_KEY}: {e}"
    if value != 1:
        return (
            f"LongPathsEnabled under HKLM\\{LONG_PATHS_KEY} is {'absent' if value is None else value}: set it to 1"
            " (a DWORD), or a share path of 260 or more characters cannot be opened"
        )
    return None


def fleet_version(cfg: config.Config) -> str | None:
    """Check that this machine runs the fleet's version (SPEC "State"): fleet.problem, read on its own connection."""
    try:
        with closing(db.open_database(cfg, builds=False)) as conn:
            return fleet.problem(conn, cfg)
    except Exception as e:  # noqa: BLE001  # a check turns its own errors into its problem text
        return f"cannot compare this machine with the fleet's version: {type(e).__name__}: {e}"


def ml_model(cfg: config.Config) -> str | None:
    """Check that `junk.ml_model`'s bundle exists and has a valid manifest when enabled."""
    return ml_scorer.check_bundle(cfg)


def inpaint_model(cfg: config.Config) -> str | None:
    """Check convert.inpaint_threads >= 1 and that the LaMa ONNX inpaint model is readable on CPU."""
    threads = cfg["convert"]["inpaint_threads"]
    if threads < 1:
        return f"convert.inpaint_threads must be at least 1, got {threads}"
    return inpaint.check_model(cfg)


PYTHON_VERSION = MachineCheck("runtime version", HARD, python_version)
FREE_SPACE = MachineCheck("free disk space", SOFT, free_space)
SHARE_SPACE = Check("share free space", SOFT, share_space)
STAGING_FOLDER = MachineCheck("staging folder", HARD, staging_folder)
FOLDER_LAYOUT = MachineCheck("folder layout", HARD, folder_layout)
SHARE_FOLDERS_PRESENT = MachineCheck("share folders", HARD, share_folders)
WORKFLOW_SETTINGS = Check("workflow settings", HARD, workflow_settings)
SERVICE_SETTINGS = Check("service settings", HARD, service_settings)
DISCORD_SETTINGS = Check("discord settings", HARD, discord_settings)
DISCORD_WEBHOOK = Check("discord webhook", HARD, discord_webhook)
INCIDENT_SETTINGS = Check("incident settings", HARD, incident_settings)
SHARE_OWNERSHIP = Check("share ownership", HARD, share_ownership)
OCR_DEVICE = Check("OCR device", HARD, ocr_device)
INPAINT_MODEL = Check("inpaint model", HARD, inpaint_model)
ML_MODEL = Check("ML model", HARD, ml_model)
ML_MODEL_SOFT = Check("ML model (review)", SOFT, ml_model)  # junk review only syncs embeddings with it
JUNK_WORD_LISTS = Check("junk word lists", HARD, junk_word_lists)
IMAGE_TOOLS = MachineCheck("image tools", HARD, image_tools)
SCORER = MachineCheck("scorer", HARD, scorer)
SCRATCH_SPACE = Check("scratch space", HARD, scratch_space)
CLAUDE_SETTINGS = MachineCheck("Claude settings", HARD, claude_settings)
NAMING_OVERRIDES = Check("naming overrides", HARD, naming_overrides)
FLEET_VERSION = Check("fleet version", HARD, fleet_version)
LONG_PATHS = Check("long paths", HARD, long_paths)


def run[C](cfg: C, checks: Sequence[CheckOf[C]]) -> list[str]:
    """Run every check; log each soft problem as a warning and return them.

    When any check is hard and failed, logs each and raises PreflightError naming all of them.
    """
    unknown = [c.name for c in checks if c.level not in (HARD, SOFT)]
    if unknown:
        msg = f"preflight check level must be HARD or SOFT: {', '.join(unknown)}"
        raise ValueError(msg)
    soft: list[str] = []
    hard: list[str] = []
    for check in checks:
        problem = check.run(cfg)
        if problem is None:
            log.debug("%s: ok", check.name)
        elif check.level == HARD:
            log.error("%s: %s", check.name, problem)
            hard.append(f"{check.name}: {problem}")
        else:
            log.warning("%s: %s", check.name, problem)
            soft.append(f"{check.name}: {problem}")
    if hard:
        msg = f"preflight failed: {'; '.join(hard)}"
        raise PreflightError(msg)
    return soft
