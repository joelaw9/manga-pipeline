"""The shared settings (SPEC "Config"): 1 row per key in the database's `setting` table, the same for every machine.

A command reads them once, at its start (load, load_on). `settings list` and `settings set` print and change them; no
schema step writes one. Their schema is settings.yaml, read by config.
"""

import json
from collections.abc import Iterable, Mapping
from contextlib import closing

import yaml

from manga_pipeline import config, db, preflight


def read(conn: db.Connection) -> dict[str, config.Yaml]:
    """Return {dotted key: value} of the stored settings as they are, unknown and missing keys included.

    db.SchemaError when the database holds no setting table yet.
    """
    if not db.one_row(conn, "SELECT to_regclass('setting') IS NOT NULL")[0]:
        msg = f"database {conn.info.dbname} holds no setting table yet: state version --yes makes it"
        raise db.SchemaError(msg)
    return {row["key"]: row["value"] for row in conn.execute("SELECT key, value FROM setting")}


def load_on(conn: db.Connection, machine: config.MachineConfig, sets: Iterable[str] = ()) -> config.Config:
    """Return every setting of a run: the machine's own, the stored shared ones and sets ("key=value" strings).

    db.SchemaError naming the shared settings the database lacks or holds with another type.
    """
    try:
        return config.with_shared(machine, read(conn), sets)
    except config.SharedSettingsError as e:
        msg = f"database {conn.info.dbname}: {e} (settings set KEY=VALUE stores one)"
        raise db.SchemaError(msg) from None


def load(machine: config.MachineConfig, sets: Iterable[str] = ()) -> config.Config:
    """Return load_on's settings over a connection of its own; db.NoDatabaseError when the database is not built."""
    with closing(db.open_database(machine, builds=False)) as conn:
        return load_on(conn, machine, sets)


def lines(stored: Mapping[str, config.Yaml]) -> list[str]:
    """Return the stored settings the program knows as YAML lines in ASCII, as `settings set --file` reads them."""
    sections: dict[str, dict[str, config.Yaml]] = {}
    for key in config.shared_schema():
        if key in stored:
            section, _, name = key.partition(".")
            sections.setdefault(section, {})[name] = stored[key]
    return yaml.safe_dump(sections, sort_keys=False).splitlines()


def change(conn: db.Connection, machine: config.MachineConfig, changes: Mapping[str, config.Yaml]) -> list[str]:
    """Store the changes ({dotted key: value}) in 1 transaction, all or none; return a line per key, old and new.

    config.ConfigError when the settings they leave lack a key, hold one of another type or are out of range. A stored
    key the program does not know stays as it is.
    """
    with db.transaction(conn):
        stored = read(conn)
        cfg = config.with_shared(machine, {**stored, **changes})
        problem = preflight.shared_settings(cfg) or preflight.junk_word_lists(cfg)
        if problem:
            raise config.ConfigError(problem)
        db.executemany(
            conn,
            """INSERT INTO setting (key, value) VALUES (%s, %s::jsonb)
            ON CONFLICT (key) DO UPDATE SET value = excluded.value""",
            [(key, json.dumps(value)) for key, value in changes.items()],
        )
    return [
        f"{key}: {json.dumps(stored[key]) if key in stored else 'not set'} -> {json.dumps(value)}"
        for key, value in changes.items()
    ]
