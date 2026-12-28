"""Move a machine's shared settings out of its config.yaml (SPEC "Config").

    python -m scripts.split_config [--config PATH] [--store]

It logs in with the file's database section, overridden by its variables, and prints the server and the database
first. The shared settings are read from the file, overridden by their variables, and must all be there.

--store applies the schema steps and stores them, holding `idle` exclusive; it is refused when a stored value differs.
Without it every shared setting must be stored already, and the names of those whose local value differs are printed:
those local values are dropped.

Then the file is copied to state/config.before-split.yaml in its own folder and rewritten without the shared settings
and the `lock` section, its comments and other text kept (scripts/set_config.py). Settings are named, never
shown, but for a shared one out of its range, whose value the refusal gives.

Exit 1 when it is refused or fails: the config file is untouched, and a second run completes one that stopped.
"""

import argparse
import os
import sys
import tempfile
from collections.abc import Mapping
from contextlib import closing
from pathlib import Path

import yaml

from manga_pipeline import config, db, lock, settings
from scripts import set_config

BACKUP = Path("state") / "config.before-split.yaml"
LOCK_KEY = "lock.enabled"  # the lock section's 1 key


class RefusedError(Exception):
    """The split is not done; the message names settings."""


def shared_values(text: str, env: Mapping[str, str]) -> tuple[dict[str, config.Yaml], dict[str, str]]:
    """Return ({shared key: value} of the file's text overridden by env, the environment less those variables)."""
    schema = config.shared_schema()
    whole: config.Yaml = yaml.safe_load(text)
    values: dict[str, config.Yaml] = {}
    for key in schema:
        section, _, name = key.partition(".")
        held = whole.get(section) if isinstance(whole, dict) else None
        if isinstance(held, dict) and name in held:
            values[key] = held[name]
    if not values:
        msg = "the file holds no shared setting: it is split already"
        raise RefusedError(msg)
    names = {f"{config.ENV_PREFIX}_{key.replace('.', '_')}".upper(): key for key in (*schema, LOCK_KEY)}
    for var, given in env.items():
        key = names.get(var.upper())
        if key in schema:
            try:
                values |= config.parse_shared([f"{key}={given}"])
            except config.ConfigError:
                msg = f"variable {var} does not hold a value of {key}'s type"
                raise RefusedError(msg) from None
    if missing := [key for key in schema if key not in values]:
        msg = f"the file and the environment lack {', '.join(missing)}"
        raise RefusedError(msg)
    config.check_shared(values)
    return values, {var: given for var, given in env.items() if var.upper() not in names}


def without_shared(text: str) -> tuple[str, list[str]]:
    """Return (the file's text without the shared settings and the lock section, the keys and sections removed)."""
    own: config.Yaml = yaml.safe_load(config.EXAMPLE.read_text(encoding="utf-8"))
    sections = own if isinstance(own, dict) else {}  # those that keep keys of the machine
    keys = [key if key.partition(".")[0] in sections else key.partition(".")[0] for key in config.shared_schema()]
    removals = [(key, key.split(".")) for key in dict.fromkeys([*keys, "lock"])]
    out, removed = text, list[str]()
    for key, parts in removals:
        out, done = set_config.remove(out, key, parts)
        if done == "removed":
            removed.append(key)
    set_config.check_edit(text, out, [], removals)
    return out, removed


def machine_config(text: str, env: Mapping[str, str]) -> config.MachineConfig:
    """Return the machine's settings the split file's text gives."""
    with tempfile.TemporaryDirectory() as folder:  # readable by this user alone
        path = Path(folder) / "config.yaml"
        path.write_bytes(text.encode("utf-8"))
        return config.load_machine(path, env)


def store(machine: config.MachineConfig, values: Mapping[str, config.Yaml]) -> None:
    """Store the settings in the machine's database; RefusedError when it holds another value of one."""
    with closing(db.open_database(machine, builds=False)) as conn, lock.held(conn, (), idle=lock.EXCLUSIVE):
        db.apply_steps(conn)
        if other := differing(settings.read(conn), values):
            msg = f"the database holds another value of {', '.join(other)}"
            raise RefusedError(msg)
        settings.change(conn, machine, values)
        stored = settings.read(conn)
        if {**stored, **values} != stored:
            msg = "the stored settings do not read back as given"
            raise RefusedError(msg)


def check_stored(machine: config.MachineConfig, values: Mapping[str, config.Yaml]) -> list[str]:
    """Return the settings whose local value differs from the stored one; RefusedError unless all are stored."""
    with closing(db.open_database(machine, builds=False)) as conn:
        stored = settings.read(conn)
    if missing := [key for key in values if key not in stored]:
        msg = f"the database lacks {', '.join(missing)}: run --store on the LXC first"
        raise RefusedError(msg)
    return differing(stored, values)


def differing(stored: Mapping[str, config.Yaml], values: Mapping[str, config.Yaml]) -> list[str]:
    """Return the keys stored with another value than values gives."""
    return [key for key, value in values.items() if key in stored and stored[key] != value]


def back_up(path: Path, data: bytes) -> None:
    """Copy the config file's bytes to BACKUP beside it, readable by its owner alone where the system has modes."""
    kept = path.parent / BACKUP
    if kept.exists():
        return  # identical: split checked it
    kept.parent.mkdir(exist_ok=True)
    part = kept.with_name(f"{kept.name}.part")
    try:
        with (
            part.open("wb")
            if sys.platform == "win32"
            else os.fdopen(os.open(part, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "wb") as f
        ):
            f.write(data)
        part.replace(kept)
    finally:
        part.unlink(missing_ok=True)  # it holds secrets


def split(path: Path, env: Mapping[str, str], *, storing: bool) -> None:
    """Split the config file at path, printing what is done (see the module docstring)."""
    data = path.read_bytes()
    set_config.writable(path)
    text = data.decode("utf-8")
    values, rest = shared_values(text, env)
    kept = path.parent / BACKUP
    if kept.exists() and kept.read_bytes() != data:
        msg = f"{kept} is no copy of {path}"
        raise RefusedError(msg)
    edited, removed = without_shared(text)
    machine = machine_config(edited, rest)
    login = machine["database"]
    sys.stdout.write(f"server {login['host']}:{login['port']}, database {login['name']}\n")
    if storing:
        store(machine, values)
        sys.stdout.writelines(f"stored {key}\n" for key in values)
    else:
        sys.stdout.writelines(
            f"differs from the stored value, dropped: {key}\n" for key in check_stored(machine, values)
        )
    back_up(path, data)
    set_config.write(path, edited, rest)
    sys.stdout.writelines(f"removed {key}\n" for key in removed)
    sys.stdout.writelines(f"delete the variable {var}\n" for var in sorted(env.keys() - rest.keys()))


def main(argv: list[str] | None = None) -> int:
    """Run the split; return its exit code."""
    parser = argparse.ArgumentParser(description="Move the shared settings from config.yaml to the database.")
    parser.add_argument("--config", type=Path, default=config.DEFAULT, help="config file (default: config.yaml)")
    parser.add_argument("--store", action="store_true", help="store the settings (the LXC, before any other machine)")
    args = parser.parse_args(argv)
    path: Path = args.config
    try:
        split(path, os.environ, storing=args.store)
    except (
        RefusedError,
        set_config.RefusedError,
        set_config.CheckError,
        config.ConfigError,
        db.SchemaError,
        db.NoDatabaseError,
        db.CannotConnectError,
        lock.LockHeld,
        OSError,
    ) as e:
        sys.stderr.write(f"split_config: {e}; {path} untouched\n")
        return 1
    except (yaml.YAMLError, UnicodeDecodeError):
        sys.stderr.write(f"split_config: {path} is not valid YAML in UTF-8; untouched\n")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
