"""`junk backup` and `junk restore` (SPEC "Junk decisions", decision commands): the junk knowledge, ids kept."""

from contextlib import closing
from typing import LiteralString

import pytest

from manga_pipeline import cli, db, errors
from manga_pipeline.db import sql
from manga_pipeline.junk import backup

from tests.builders import adopted, config_file, one, site_cfg
from tests.timing import budget

AT = "2026-11-25T00:00:00+00:00"


def knowledge(conn):
    """Add acts (with undoes), decisions (superseded id=1 -> id=2, resolves), multi-key decision_key, sighting, key."""
    with db.transaction(conn):
        a1 = one(conn, "INSERT INTO act (command, at) VALUES ('decide 1', %s) RETURNING id", (AT,))
        a2 = one(conn, "INSERT INTO act (command, at, undoes) VALUES ('undo 1', %s, %s) RETURNING id", (AT, a1))
        # Insert d1 referencing d2 (id=2) first so the forward self-FK sits ahead of its target in heap order.
        d1 = one(
            conn,
            """INSERT INTO decision (id, series_key, nature, determiner, decided_at, command, images, written_by,
                superseded_by, active)
            VALUES (1, 'S', 'junk', 'claude', %s, 'candidate 1', 'S-a-1', %s, 2, FALSE) RETURNING id""",
            (AT, a1),
        )
        d2 = one(
            conn,
            """INSERT INTO decision (id, series_key, nature, determiner, decided_at, command, images, written_by,
                superseded_by, active, tags)
            VALUES (2, 'S', 'contains junk', 'human', %s, 'redecide 1', 'S-a-1', %s, NULL, TRUE, ARRAY['no-train'])
            RETURNING id""",
            (AT, a2),
        )
        conn.execute("SELECT setval(pg_get_serial_sequence('decision', 'id'), 2)")
        d3 = one(
            conn,
            """INSERT INTO decision (series_key, nature, determiner, decided_at, found_by, resolves, geometry,
                written_by)
            VALUES ('S', 'junk', 'human', %s, 'search', %s, '{"kind":"cut","rows":[10,80]}', %s) RETURNING id""",
            (AT, d2, a2),
        )
        db.executemany(
            conn,
            """INSERT INTO decision_key (decision_id, series_key, active, key_kind, key_value, unit_height)
            VALUES (%s, 'S', %s, %s, %s, %s)""",
            [
                (d1, False, "signature", "0f0f0f0f0f0f0f0f|0.7", None),
                (d2, True, "signature", "0f0f0f0f0f0f0f0f|0.7", None),
                (d2, True, "signature", "f0f0f0f0f0f0f0f0|0.7", None),
                (d3, True, "template", "cG5n|800", None),
            ],
        )
        # Add 1 wording key on a plain content decision (contains junk holds no wording key per D72).
        d4 = one(
            conn,
            """INSERT INTO decision (series_key, nature, determiner, decided_at, written_by)
            VALUES ('S', 'content', 'claude', %s, %s) RETURNING id""",
            (AT, a1),
        )
        conn.execute(
            """INSERT INTO decision_key (decision_id, series_key, active, key_kind, key_value, unit_height)
            VALUES (%s, 'S', TRUE, 'wording', 'read at example scans', 120)""",
            (d4,),
        )
        db.executemany(
            conn,
            "INSERT INTO act_row (act, decision, change) VALUES (%s, %s, %s)",
            [(a1, d1, "wrote"), (a2, d2, "wrote"), (a2, d3, "wrote"), (a1, d4, "wrote")],
        )
        conn.execute(
            """INSERT INTO sighting (series_key, identity, key_kind, key_value)
            VALUES ('S', 'c1', 'signature', '0f0f0f0f0f0f0f0f|0.7')"""
        )
        conn.execute(
            """INSERT INTO repeating_key (series_key, key_kind, key_value)
            VALUES ('S', 'signature', '0f0f0f0f0f0f0f0f|0.7')"""
        )


def rows(conn):
    """Return every row of the 6 junk knowledge tables, every column, in a fixed order."""
    order = {
        "act": ["id"],
        "decision": ["id"],
        "decision_key": ["decision_id", "key_kind", "key_value"],
        "act_row": ["act", "decision", "change"],
        "sighting": ["series_key", "identity", "key_kind", "key_value"],
        "repeating_key": ["series_key", "key_kind", "key_value"],
    }
    out = {}
    for table, columns in order.items():
        query = sql.SQL("SELECT * FROM {} ORDER BY {}").format(
            sql.Identifier(table), sql.SQL(", ").join(map(sql.Identifier, columns))
        )
        out[table] = [tuple(r) for r in conn.execute(query)]
    return out


@pytest.fixture
def source(tmp_path):
    cfg = adopted(tmp_path / "a")
    with closing(db.connect(cfg)) as conn:
        knowledge(conn)
    return cfg


@budget(load="db", seconds=10)
def test_backup_then_restore_into_an_empty_database_gives_equal_rows(source, tmp_path, capsys):
    folder = backup.backup(source, tmp_path / "backups")
    target = site_cfg(tmp_path / "b", built=False)
    assert cli.main(["--config", str(config_file(tmp_path / "b", target)), "junk", "restore", str(folder)]) == 0
    out = capsys.readouterr().out
    assert "decision 4" in out, "the restore names what it wrote"
    assert "decision_key 5" in out, "decision_key is backed up and restored"
    with closing(db.connect(source)) as a, closing(db.connect(target)) as b:
        assert rows(b) == rows(a), "every row of the 6 tables, every column, ids and links included"


@budget(load="db", seconds=10)
def test_a_restored_store_writes_new_ids_past_the_restored_ones(source, tmp_path):
    folder = backup.backup(source, tmp_path / "backups")
    target = adopted(tmp_path / "b")
    with closing(db.connect(target)) as conn:
        backup.restore(conn, folder)
        top_decision = one(conn, "SELECT max(id) FROM decision")
        top_act = one(conn, "SELECT max(id) FROM act")
        with db.transaction(conn):
            new_act = one(conn, "INSERT INTO act (command, at) VALUES ('next', %s) RETURNING id", (AT,))
            new_dec = one(
                conn,
                """INSERT INTO decision (series_key, nature, determiner, decided_at, written_by)
                VALUES ('S', 'junk', 'human', %s, %s) RETURNING id""",
                (AT, new_act),
            )
        assert new_dec == top_decision + 1, "a new decision takes the next id"
        assert new_act == top_act + 1, "a new act takes the next id"


# 1 row in 1 junk table alone (decision_key and act_row require parent rows, so neither holds rows alone).
ONE_ROW: dict[str, LiteralString] = {
    "act": "INSERT INTO act (command, at) VALUES ('x', %(at)s)",
    "decision": """INSERT INTO decision (series_key, nature, determiner, decided_at)
        VALUES ('T', 'junk', 'human', %(at)s)""",
    "sighting": """INSERT INTO sighting (series_key, identity, key_kind, key_value)
        VALUES ('T', 'c9', 'signature', 'k')""",
    "repeating_key": """INSERT INTO repeating_key (series_key, key_kind, key_value)
        VALUES ('T', 'signature', 'w')""",
}


@budget(load="db", seconds=10)
@pytest.mark.parametrize("table", sorted(ONE_ROW))
def test_restore_refuses_a_database_holding_a_row_in_any_junk_table(source, tmp_path, table):
    folder = backup.backup(source, tmp_path / "backups")
    target = adopted(tmp_path / "b")
    with closing(db.connect(target)) as conn:
        conn.execute(ONE_ROW[table], {"at": AT})
        with pytest.raises(errors.Refused, match=f"{table} holds rows"):
            backup.restore(conn, folder)
        assert one(conn, "SELECT count(*) FROM repeating_key") == (table == "repeating_key"), "nothing is written"


@budget(load="db", seconds=10)
@pytest.mark.parametrize("drop", ["columns.txt", "decision_key.copy"])
def test_restore_refuses_a_folder_that_is_no_whole_backup(source, tmp_path, drop):
    folder = backup.backup(source, tmp_path / "backups")
    (folder / drop).unlink()
    target = adopted(tmp_path / "b")
    with closing(db.connect(target)) as conn, pytest.raises(errors.Refused, match="is no junk backup"):
        backup.restore(conn, folder)


@budget(load="db", seconds=10)
def test_restore_refuses_a_table_lacking_a_column(source, tmp_path):
    folder = backup.backup(source, tmp_path / "backups")
    columns = folder / backup.COLUMNS_FILE
    text = columns.read_text(encoding="utf-8").replace("repeating_key: series_key", "repeating_key: series_key, extra")
    columns.write_bytes(text.encode("utf-8"))
    target = adopted(tmp_path / "b")
    with closing(db.connect(target)) as conn, pytest.raises(errors.Refused, match=r"lacks the column\(s\) \['extra'\]"):
        backup.restore(conn, folder)


@budget(load="db", seconds=10)
def test_backup_refuses_an_existing_folder_and_no_database(source, tmp_path, monkeypatch):
    monkeypatch.setattr(db, "now", lambda _conn: AT)
    assert backup.backup(source, tmp_path / "backups").name == "junk-20261125-000000", "named by the server's clock"
    with pytest.raises(errors.Refused, match="exists already"):
        backup.backup(source, tmp_path / "backups")
    with pytest.raises(errors.Refused, match="nothing to back up"):
        backup.backup(site_cfg(tmp_path / "c", built=False), tmp_path / "backups2")


@budget(load="db")
def test_a_backup_with_an_unknown_decision_column_is_refused_naming_it(source, tmp_path):
    folder = backup.backup(source, tmp_path / "backups")
    columns = folder / backup.COLUMNS_FILE
    lines = [
        f"{line}, old_col" if line.startswith("decision:") else line
        for line in columns.read_text(encoding="utf-8").splitlines()
    ]
    columns.write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
    target = adopted(tmp_path / "b")
    with closing(db.connect(target)) as conn:
        with pytest.raises(errors.Refused, match=r"decision lacks the column\(s\) \['old_col'\]"):
            backup.restore(conn, folder)
        assert one(conn, "SELECT count(*) FROM decision") == 0, "a refused restore writes nothing"
