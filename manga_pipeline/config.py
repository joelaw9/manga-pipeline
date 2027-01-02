"""The settings (SPEC "Config"): a machine's own, from config.yaml, joined by the shared ones the database holds.

A machine's settings are config.yaml's in the project root, overridden by environment variables and --set and checked
against config.yaml.example; the shared settings are checked against settings.yaml. This module opens no database:
manga_pipeline/settings.py reads the stored ones.
"""

import copy
import os
import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from collections.abc import Set as AbstractSet
from datetime import date
from pathlib import Path, PurePath
from typing import Literal, ReadOnly, TypedDict, cast

import yaml

from manga_pipeline import errors

ROOT = Path(__file__).resolve().parent.parent
DEFAULT = ROOT / "config.yaml"
EXAMPLE = ROOT / "config.yaml.example"  # the schema of a machine's settings
SHARED = ROOT / "manga_pipeline" / "settings.yaml"  # the schema and starting values of the shared settings
ENV_PREFIX = "MANGA_PIPELINE"
LINK_FOLDER = "adopted"  # under paths.staging: hard links for adopted conversions and rebuilds
OWNER_FILE = ".pipeline-owner"  # in paths.staging: holds the owning database's id (SPEC "State")
OS_VARIABLES = ("PATH", "HOME", "LANG", "LC_ALL", "LC_CTYPE")
WINDOWS_VARIABLES = ("USERPROFILE", "SYSTEMROOT", "TEMP", "TMP", "APPDATA", "LOCALAPPDATA", "COMSPEC", "PATHEXT")
INT = re.compile(r"-?[0-9]+")
DECIMAL = re.compile(r"-?[0-9]+(\.[0-9]+)?")
# A paths.<key> that names a folder (paths.kavita_path_map is a mapping)
type FolderKey = Literal[
    "downloads",
    "library",
    "staging",
    "retention",
    "scratch",
    "covers",
    "candidates",
    "naming_overrides",
    "ml_models",
    "review",
]


# A YAML value as yaml.safe_load builds it (PyYAML's SafeConstructor): a scalar (a timestamp is a date or datetime,
# !!binary is bytes), a sequence (a list; !!omap and !!pairs give a list of key-value tuples), a !!set, or a mapping,
# whose keys are scalars (a key that would be a list, set or mapping is refused as unhashable). Typed through the
# read-only abstract types, so a value the program typed (a list of names) is a YAML value too.
type YamlKey = str | int | float | bool | date | bytes | None
type Yaml = YamlKey | Sequence[Yaml] | AbstractSet[YamlKey] | Mapping[YamlKey, Yaml]
type KeyPath = tuple[YamlKey, ...]  # a key's place in a mapping: its section keys, then its own


class ConfigError(ValueError):
    """The config does not load, does not match its schema, or holds an invalid value (SPEC "Config")."""


class SharedSettingsError(ConfigError):
    """The shared settings lack a key the program reads, or hold one of another type."""


# The config's shape: 1 TypedDict per section of the 2 schemas, which stay the source of truth (the loaders check the
# values against them; tests/test_config.py checks these types against them). A section both schemas hold keys of has a
# Machine... type of the machine's own keys, which its whole type extends. Where the loaders check less than a type here
# states, the type is what the program relies on:
# - a list's element type: they check only that the value is a list;
# - an empty mapping's contents (paths.kavita_path_map): they allow any keys and values;
# - a null leaf (a secret: database.password, kavita.api_key, junk.claude_token): they allow any type; it is
#   str | None, as the code that uses it checks or expects.


class LoggingConfig(TypedDict):
    """The logging section (SPEC "Logging")."""

    dir: str
    level: str
    keep_days: int


class MachinePreflightConfig(TypedDict):
    """The machine's own keys of the preflight section (SPEC "Preflight")."""

    min_free_mb: int


class PreflightConfig(MachinePreflightConfig):
    """The preflight section."""

    min_share_free_mb: int


class DatabaseConfig(TypedDict):
    """The database section: the login (SPEC "Config"); password is a secret, null when the server asks none."""

    host: str
    port: int
    name: str
    user: str
    password: str | None


class PathsConfig(TypedDict):
    """The paths section: the share roots and local folders, and kavita_path_map {Kavita prefix: local prefix}."""

    downloads: str
    library: str
    staging: str
    retention: str
    scratch: str
    covers: str
    candidates: str
    naming_overrides: str
    ml_models: str
    review: str
    kavita_path_map: dict[str, str]


class WorkflowConfig(TypedDict):
    """The workflow section."""

    attempt_limit: int


class IntakeConfig(TypedDict):
    """The intake section."""

    settle_minutes: int


class SeriesConfig(TypedDict):
    """The series section: only, the names of the only series to work (empty: all)."""

    only: list[str]


class SuwayomiConfig(TypedDict):
    """The suwayomi section."""

    url: str


class MachineKavitaConfig(TypedDict):
    """The machine's own keys of the kavita section; api_key is a secret."""

    url: str
    api_key: str | None


class KavitaConfig(MachineKavitaConfig):
    """The kavita section."""

    library_id: int
    rescan_after_minutes: int


class MetadataConfig(TypedDict):
    """The metadata section: how many checks a run makes and how often a series is checked."""

    checks_per_run: int
    recent_months: int
    complete_months: int
    recent_days: int
    quiet_days: int
    complete_days: int


class ReviewConfig(TypedDict):
    """The review section: the human review tool's access token, a secret (scripts/human_review)."""

    token: str | None


class MachineNotifyConfig(TypedDict):
    """The machine's own keys of the notify section; discord_webhook is a secret, None = Discord off."""

    discord_webhook: str | None


class NotifyConfig(MachineNotifyConfig):
    """The notify section (SPEC "Needs human")."""

    digest_over: int


class IncidentsConfig(TypedDict):
    """The incidents section: thresholds for watch and export incidents (SPEC "Needs human")."""

    stall_hours: int
    unmatched_hours: int
    pause_max_hours: int
    metadata_overdue_hours: int
    ml_retrain_decisions: int
    kavita_write_fail_threshold: int


class ExportConfig(TypedDict):
    """The export section."""

    retention_days: int
    rewrites_open: int


class ToolsConfig(TypedDict):
    """The tools section: each tool's path on this machine."""

    avifenc: str
    jpegtran: str
    oxipng: str
    vship: str


class ConvertConfig(TypedDict):
    """The convert section."""

    workers: int
    min_scratch_free_mb: int
    gpu: int
    score_threads: int
    page_threads: int
    inpaint_threads: int
    run_budget_minutes: int


class SourcesConfig(TypedDict):
    """The sources section: ranking, re-download source names best first."""

    ranking: list[str]
    download_timeout_hours: int


class ValidateConfig(TypedDict):
    """The validate section: non_chapter_names, titles dropped at discover."""

    non_chapter_names: list[str]


class MachineJunkConfig(TypedDict):
    """The machine's own keys of the junk section; claude_token is a secret."""

    claude_token: str | None
    claude_path: str
    ocr_device: str
    ocr_workers: int
    review_timeout_minutes: int
    resolve_timeout_minutes: int
    resolve_budget_minutes: int


class JunkConfig(MachineJunkConfig):
    """The junk section; its 4 lists hold keyword texts."""

    claude_model: str
    review_limit: int
    review_batch: int
    review_min: int
    review_max_wait_minutes: int
    resolve_batch: int
    resolve_model: str
    ml_model: str
    ml_auto_junk: bool
    ml_audit_keep_every: int
    ml_audit_junk_every: int
    keywords: list[str]
    weak: list[str]
    paired: list[str]
    suppress: list[str]


class MachineConfig(TypedDict):
    """A machine's own settings: every section of config.yaml.example (see the shape note above the sections).

    A section the shared settings add keys to is read-only here, so that a Config is a MachineConfig.
    """

    logging: LoggingConfig
    preflight: ReadOnly[MachinePreflightConfig]
    database: DatabaseConfig
    paths: PathsConfig
    suwayomi: SuwayomiConfig
    kavita: ReadOnly[MachineKavitaConfig]
    review: ReviewConfig
    notify: ReadOnly[MachineNotifyConfig]
    tools: ToolsConfig
    convert: ConvertConfig
    junk: ReadOnly[MachineJunkConfig]


class Config(MachineConfig):
    """Every setting: a machine's own and the shared ones of settings.yaml."""

    preflight: PreflightConfig
    workflow: WorkflowConfig
    intake: IntakeConfig
    series: SeriesConfig
    kavita: KavitaConfig
    metadata: MetadataConfig
    export: ExportConfig
    notify: NotifyConfig
    incidents: IncidentsConfig
    sources: SourcesConfig
    validate: ValidateConfig
    junk: JunkConfig


def load_machine(
    path: str | Path | None = None, env: Mapping[str, str] | None = None, sets: Iterable[str] = ()
) -> MachineConfig:
    """Return the config file overridden by env (None = os.environ) and then by sets ("key=value" strings).

    Refused unless the merged keys and value types match config.yaml.example's: a null example value allows any type, an
    empty example mapping allows any keys, an int stands in for a float and a bool for nothing else. A shared setting in
    the file or env is refused naming `settings set`; one in sets is with_shared's to apply.
    """
    path = Path(path or DEFAULT)
    schema, shared = _read(EXAMPLE), _read(SHARED)
    cfg = _read(path, allow_empty=True)
    _refuse_shared(cfg, schema, shared, path)
    leaves, shared_leaves = _leaves(schema), _leaves(shared)
    names = _env_names(leaves | shared_leaves)
    _null_sections(cfg, schema)
    given = [
        *_from_env(os.environ if env is None else env, names, shared_leaves),
        *_from_sets(sets, leaves | shared_leaves),
    ]
    for source, parts, text in given:
        if parts in leaves:
            _put(cfg, parts, _convert(text, leaves[parts], source), source)
    _check(cfg, schema, path, (), {parts: names[parts] for parts in leaves})
    return cast("MachineConfig", cast("object", cfg))  # _check holds it to the schema MachineConfig describes


def with_shared(machine: MachineConfig, stored: Mapping[str, Yaml], sets: Iterable[str] = ()) -> Config:
    """Return a machine's settings with the shared ones: stored ({dotted key: value}), overridden by sets.

    SharedSettingsError when stored lacks a shared setting or holds one of another type, whatever sets gives. A stored
    key the program does not know is ignored; a key of the machine in sets is load_machine's to apply.
    """
    check_shared(stored)
    shared = _leaves(_read(SHARED))
    cfg = cast("dict[YamlKey, Yaml]", cast("object", copy.deepcopy(machine)))
    for parts in shared:
        _put(cfg, parts, stored[_dotted(parts)], _dotted(parts))
    for source, parts, text in _from_sets(sets, _leaves(_read(EXAMPLE)) | shared):
        if parts in shared:
            _put(cfg, parts, _convert(text, shared[parts], source), source)
    return cast("Config", cast("object", cfg))  # its 2 parts were each checked against their schema


def only_machine(cfg: MachineConfig) -> MachineConfig:
    """Return a copy of cfg holding a machine's own settings alone, as config.yaml holds them."""
    whole = cast("dict[YamlKey, dict[YamlKey, Yaml]]", cast("object", copy.deepcopy(cfg)))
    out: dict[YamlKey, Yaml] = {}
    for section, name in _leaves(_read(EXAMPLE)):
        _put(out, (section, name), whole[section][name], _dotted((section, name)))
    return cast("MachineConfig", cast("object", out))


def shared_schema() -> dict[str, Yaml]:
    """Return {dotted key: starting value} of every shared setting, in settings.yaml's order."""
    return {_dotted(parts): value for parts, value in _leaves(_read(SHARED)).items()}


def shared_sets(sets: Iterable[str]) -> list[str]:
    """Return the shared settings' keys that "key=value" strings name."""
    shared = shared_schema()
    return [key for key in (item.partition("=")[0] for item in sets) if key in shared]


def check_shared(stored: Mapping[str, Yaml]) -> None:
    """SharedSettingsError unless stored ({dotted key: value}) holds every shared setting with its schema's type."""
    schema = shared_schema()
    problems = [f"{key} is not stored" for key in schema if key not in stored]
    problems += [
        f"{key} must be {_kind(value)}, got {_kind(stored[key])}"
        for key, value in schema.items()
        if key in stored and not _same_type(stored[key], value)
    ]
    if problems:
        msg = f"shared settings: {'; '.join(problems)}"
        raise SharedSettingsError(msg)


def parse_shared(items: Iterable[str]) -> dict[str, Yaml]:
    """Return {dotted key: value} of "key=value" strings, each converted as --set converts it.

    ConfigError for a key that is no shared setting or a text that does not give its type.
    """
    schema = shared_schema()
    out: dict[str, Yaml] = {}
    for item in items:
        key, sep, text = item.partition("=")
        if not sep:
            msg = f"{item}: must be KEY=VALUE"
            raise ConfigError(msg)
        _require_shared([key], schema)
        out[key] = _convert(text, schema[key], key)
    return out


def read_shared(path: Path) -> dict[str, Yaml]:
    """Return {dotted key: value} of a YAML file holding shared settings in their sections, as `settings list` prints.

    ConfigError for a file that is no mapping of sections or names a key that is no shared setting.
    """
    out: dict[str, Yaml] = {}
    for section, values in _read(path, allow_empty=True).items():
        if not isinstance(values, dict):
            msg = f"{path}: {section} must be a section of shared settings, got {_kind(values)}"
            raise ConfigError(msg)
        out |= {_dotted((section, name)): value for name, value in values.items()}
    _require_shared(out, shared_schema())
    return out


def _require_shared(keys: Iterable[str], schema: Mapping[str, Yaml]) -> None:
    """ConfigError naming the keys that are no shared setting."""
    if strays := [key for key in keys if key not in schema]:
        msg = f"no shared setting: {', '.join(strays)} (a machine's own settings are in its config.yaml)"
        raise ConfigError(msg)


def secret_keys() -> list[tuple[str, str]]:
    """Return the (section, key) of each secret: each key whose example value is null (SPEC "Config").

    ConfigError for a null example value that is not a section's key (a secret is a key of a section).
    """
    out: list[tuple[str, str]] = []
    for parts, value in _leaves(_read(EXAMPLE)).items():
        if value is not None:
            continue
        match parts:
            case (str() as section, str() as name):
                out.append((section, name))
            case _:
                msg = f"config example: secret {_dotted(parts)} is not a section's key"
                raise ConfigError(msg)
    return out


def abs_path(value: str | Path) -> Path:
    """Return a configured path as a Path: absolute as given, else relative to the project root."""
    p = Path(value)
    return p if p.is_absolute() else ROOT / p


# The share roots a stored path names (SPEC "State"): <root>/<path below it, with / separators>.
SHARE_ROOTS = ("downloads", "library", "staging", "retention", "candidates", "covers")


class PathError(ValueError):
    """A path that lies under no share root, or a stored path that names no root."""


def to_stored(cfg: MachineConfig, path: str | Path) -> str:
    """Return the stored form of a path on this machine.

    The share root it lies under (paths.<root>, compared as configured: no link, drive letter or UNC name is resolved)
    and the path below it, with / separators. PathError when it lies under no root.
    """
    path = Path(path)
    if ".." in path.parts:  # compared as written: a .. would pass for a path under the root it leaves
        msg = f"{path} holds '..': a stored path names no parent folder"
        raise PathError(msg)
    for root in SHARE_ROOTS:
        base = abs_path(cfg["paths"][root])
        if path == base or path.is_relative_to(base):
            below = path.relative_to(base).as_posix()
            return root if below == "." else f"{root}/{below}"
    msg = f"{path} lies under no share root (paths.{', paths.'.join(SHARE_ROOTS)})"
    raise PathError(msg)


def join_below[P: PurePath](base: P, rel: str) -> P:
    """Join a POSIX relative path onto base, refusing backslashes, empty/'.'/'..' segments, or drive/root escapes."""
    if "\\" in rel:
        msg = f"invalid relative path {rel!r}: must use '/' separators"
        raise PathError(msg)
    if not rel:
        return base
    parts = rel.split("/")
    for part in parts:
        if part in ("", ".", ".."):
            msg = f"invalid relative path {rel!r}: disallowed segment {part!r}"
            raise PathError(msg)
    out = base.joinpath(*parts)
    if not out.is_relative_to(base) or out.relative_to(base).as_posix() != "/".join(parts):
        msg = f"invalid relative path {rel!r}: escapes or alters {base}"
        raise PathError(msg)
    return out


def confined_below(base: Path, rel: str) -> Path:
    """Return base / rel confined inside base (after resolving symlinks); PathError if empty or escaping."""
    if not rel:
        msg = f"invalid relative path {rel!r}: empty path"
        raise PathError(msg)
    path = join_below(base, rel)
    if not path.resolve().is_relative_to(base.resolve()):
        msg = f"path {rel!r} escapes {base}"
        raise PathError(msg)
    return path


def confined_stored(cfg: MachineConfig, root: str, stored: str) -> Path:
    """Return the local path for a stored path under share root `root`, verified inside it after resolving links."""
    head, sep, below = stored.partition("/")
    if root not in SHARE_ROOTS or head != root or not sep or not below:
        msg = f"stored path {stored!r} is not under {root}/"
        raise PathError(msg)
    return confined_below(abs_path(cfg["paths"][root]), below)


def to_local(cfg: MachineConfig, stored: str) -> Path:
    """Return this machine's path for a stored path (to_stored's form).

    PathError for a text that names no share root or holds an invalid relative path.
    """
    root, sep, below = stored.partition("/")
    if root not in SHARE_ROOTS or "\\" in stored or (sep and not below):
        msg = f"stored path {stored!r} is not <share root>/<path>"
        raise PathError(msg)
    base = abs_path(cfg["paths"][root])
    try:
        return join_below(base, below)
    except PathError as e:
        msg = f"stored path {stored!r} is not <share root>/<path>: {e}"
        raise PathError(msg) from None


def _read(path: Path, *, allow_empty: bool = False) -> dict[YamlKey, Yaml]:
    try:
        content = path.read_bytes()
    except FileNotFoundError:
        msg = f"{path}: not found"
        raise ConfigError(msg) from None
    except OSError as e:
        msg = f"{path}: cannot be read ({e})"
        raise ConfigError(msg) from None
    try:
        data: Yaml = yaml.safe_load(content)  # bytes: UTF-8, or UTF-16 by its mark, as Windows PowerShell's > writes
    except yaml.reader.ReaderError as e:
        msg = f"{path}: not readable text at position {e.position}"
        raise ConfigError(msg) from None
    except yaml.YAMLError as e:
        # Never the parser's own message: it quotes the offending line, and the file may hold a secret.
        mark = getattr(e, "problem_mark", None)
        where = f" at line {mark.line + 1}, column {mark.column + 1}" if mark else ""
        msg = (
            f"{path}: not valid YAML{where} (a value holding a backslash or starting with a special character"
            " needs single quotes)"
        )
        raise ConfigError(msg) from None
    if data is None and allow_empty:
        return {}
    if not isinstance(data, dict):
        msg = f"{path}: must be a YAML mapping, got {type(data).__name__}"
        raise ConfigError(msg)
    return data


def _refuse_shared(
    cfg: dict[YamlKey, Yaml], schema: dict[YamlKey, Yaml], shared: dict[YamlKey, Yaml], path: Path
) -> None:
    """ConfigError naming the shared settings, and the whole shared sections, a config file holds."""
    held: list[str] = []
    for section, names in shared.items():
        if section in cfg and section not in schema:
            held.append(_dotted((section,)))
        values = cfg.get(section)
        if section in schema and isinstance(values, dict) and isinstance(names, dict):
            held += [_dotted((section, name)) for name in names if name in values]
    if held:
        msg = (
            f"{path}: {', '.join(held)}: shared settings are kept in the database, not here (settings set KEY=VALUE"
            " changes one)"
        )
        raise ConfigError(msg)


def _leaves(schema: dict[YamlKey, Yaml], parts: KeyPath = ()) -> dict[KeyPath, Yaml]:
    """{key path: example value} for every key env and --set can set: all but non-empty mappings."""
    out: dict[KeyPath, Yaml] = {}
    for k, sub in schema.items():
        if isinstance(sub, dict) and sub:
            out |= _leaves(sub, (*parts, k))
        else:
            out[(*parts, k)] = sub
    return out


def _env_names(leaves: dict[KeyPath, Yaml]) -> dict[KeyPath, str]:
    names: dict[KeyPath, str] = {}
    for parts in leaves:
        name = f"{ENV_PREFIX}_{_dotted(parts).upper().replace('.', '_').replace('-', '_')}"
        twin = next((p for p, n in names.items() if n == name), None)
        if twin:
            msg = f"config example: keys {_dotted(twin)} and {_dotted(parts)} both give env {name}"
            raise ConfigError(msg)
        names[parts] = name
    return names


def _from_env(
    env: Mapping[str, str], names: dict[KeyPath, str], shared: dict[KeyPath, Yaml]
) -> Iterator[tuple[str, KeyPath, str]]:
    by_name = {n: p for p, n in names.items()}
    for var in sorted(env):
        name = var.upper()
        if not name.startswith(f"{ENV_PREFIX}_"):
            continue
        if name not in by_name:
            msg = f"env {var}: names no config key"
            raise ConfigError(msg)
        if by_name[name] in shared:
            key = _dotted(by_name[name])
            msg = f"env {var}: {key} is a shared setting, kept in the database (settings set {key}=VALUE changes it)"
            raise ConfigError(msg)
        yield f"env {var}", by_name[name], env[var]


def _from_sets(sets: Iterable[str], leaves: dict[KeyPath, Yaml]) -> Iterator[tuple[str, KeyPath, str]]:
    by_key = {_dotted(p): p for p in leaves}
    for item in sets:
        key, sep, text = item.partition("=")
        if not sep:
            msg = f"--set {item}: must be KEY=VALUE"
            raise ConfigError(msg)
        if key not in by_key:
            msg = f"--set {key}: names no config key"
            raise ConfigError(msg)
        yield f"--set {key}", by_key[key], text


def _convert(text: str, schema: Yaml, source: str) -> Yaml:
    """Env or --set text as the example value's type. Null and str keep the text: a secret is never parsed."""
    if schema is None or isinstance(schema, str):
        return text
    if isinstance(schema, bool):
        if text.lower() not in ("true", "false"):
            msg = f"{source}: must be true or false, got {text!r}"
            raise ConfigError(msg)
        return text.lower() == "true"
    if isinstance(schema, (int, float)):
        pattern = INT if isinstance(schema, int) else DECIMAL
        if not pattern.fullmatch(text):
            msg = f"{source}: must be {type(schema).__name__}, got {text!r}"
            raise ConfigError(msg)
        return int(text) if isinstance(schema, int) else float(text)
    try:
        value = yaml.safe_load(text)
    except yaml.YAMLError as e:
        msg = f"{source}: not valid YAML: {e}"
        raise ConfigError(msg) from None
    if not _same_type(value, schema):
        msg = f"{source}: must be {_kind(schema)}, got {_kind(value)}"
        raise ConfigError(msg)
    return value


def _null_sections(cfg: dict[YamlKey, Yaml], schema: dict[YamlKey, Yaml]) -> None:
    """Make an empty section (YAML null) where the example has a mapping read as an empty mapping."""
    for k, sub in schema.items():
        if isinstance(sub, dict) and k in cfg:
            if cfg[k] is None:
                cfg[k] = {}
            section = cfg[k]
            if isinstance(section, dict):
                _null_sections(section, sub)


def _put(cfg: dict[YamlKey, Yaml], parts: KeyPath, value: Yaml, source: str) -> None:
    node = cfg
    for i, k in enumerate(parts[:-1]):
        child = node.setdefault(k, {})
        if not isinstance(child, dict):
            msg = f"{source}: {_dotted(parts[: i + 1])} in the config file is not a mapping"
            raise ConfigError(msg)
        node = child
    node[parts[-1]] = value


def _check(value: Yaml, schema: Yaml, path: Path, parts: KeyPath, names: dict[KeyPath, str]) -> None:
    if schema is None:
        return
    key = _dotted(parts)
    if isinstance(schema, dict):
        if not isinstance(value, dict):
            msg = f"{path}: {key} must be a mapping, got {type(value).__name__}"
            raise ConfigError(msg)
        if not schema:
            return
        missing = sorted(schema.keys() - value.keys(), key=str)
        if missing:
            msg = f"{path}: missing key(s) {'; '.join(_hint((*parts, k), names) for k in missing)}"
            raise ConfigError(msg)
        unknown = value.keys() - schema.keys()
        if unknown:
            msg = f"{path}: unknown key(s) {', '.join(sorted(_dotted((*parts, k)) for k in unknown))}"
            raise ConfigError(msg)
        for k, sub in schema.items():
            _check(value[k], sub, path, (*parts, k), names)
    elif not _same_type(value, schema):
        msg = f"{path}: {key} must be {type(schema).__name__}, got {type(value).__name__}"
        raise ConfigError(msg)


def _hint(parts: KeyPath, names: dict[KeyPath, str]) -> str:
    key = _dotted(parts)
    if parts in names:
        return f"{key} (or env {names[parts]} / --set {key}=VALUE)"
    return f"{key} (a section: {', '.join(_dotted(p) for p in names if p[: len(parts)] == parts)})"


def _same_type(value: Yaml, schema: Yaml) -> bool:
    if isinstance(value, bool) or isinstance(schema, bool):
        return type(value) is type(schema)
    if isinstance(schema, float):
        return isinstance(value, (int, float))
    return isinstance(value, type(schema))


def _kind(value: Yaml) -> str:
    return "a mapping" if isinstance(value, dict) else type(value).__name__


def _dotted(parts: KeyPath) -> str:
    return ".".join(str(k) for k in parts)


def owner_file(cfg: MachineConfig) -> Path:
    """Return the share's owner file: it holds the id of the database that owns the share (SPEC "State")."""
    return abs_path(cfg["paths"]["staging"]) / OWNER_FILE


def missing_folders(cfg: MachineConfig, keys: Iterable[FolderKey | tuple[FolderKey, str]]) -> str | None:
    """Return the problem text when any configured folder (or subfolder) does not exist, else None."""
    problems: list[str] = []
    for entry in keys:
        key, sub = entry if isinstance(entry, tuple) else (entry, None)
        folder = abs_path(cfg["paths"][key])
        name = f"paths.{key}" if sub is None else f"the {sub} folder of paths.{key}"
        folder = folder if sub is None else folder / sub
        try:
            if not folder.is_dir():
                problems.append(f"{name} {folder} is not an existing folder")
        except OSError as e:
            problems.append(f"cannot read {name} {folder}: {e}")
    if problems:
        return f"{'; '.join(problems)} (the share is not mounted, or the folder was never made)"
    return None


def share_folders(cfg: MachineConfig, mangas_folder: str) -> str | None:
    """Check share folders exist and paths.retention shares a filesystem with downloads, library and staging."""
    missing = missing_folders(
        cfg, ("downloads", ("downloads", mangas_folder), "library", "staging", "retention", "candidates", "covers")
    )
    if missing:
        return missing
    # Downloads move to retention by rename, staged CBZs rename into the library, and library files or adopted links
    # hard-link between retention, staging and the library (SPEC "Retroactive updates"): none crosses filesystems.
    retention = abs_path(cfg["paths"]["retention"])
    for key in ("downloads", "library", "staging"):
        try:
            if abs_path(cfg["paths"][key]).stat().st_dev != retention.stat().st_dev:
                return f"paths.retention is not on the same filesystem as paths.{key}"
        except OSError as e:
            return f"cannot read the filesystem of paths.{key} or paths.retention: {e}"
    return None


def share_present(cfg: MachineConfig, mangas_folder: str) -> bool:
    """Return whether the share is mounted: its folders there and its owner file present (SPEC "Parts")."""
    return share_folders(cfg, mangas_folder) is None and errors.exists(owner_file(cfg))
