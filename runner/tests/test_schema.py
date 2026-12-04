"""The runner's database schema (schema.py): a database made today and one an older runner made, brought up to date,
are the same database; an update keeps what is in it; a migration that fails leaves the database as it was."""

from __future__ import annotations

import sqlite3

import pytest

from arceus_runner import schema
from arceus_runner.db import Store, TaskStore, _split


def _shape(path) -> tuple[int, list]:
    con = sqlite3.connect(path)
    try:
        version = con.execute("PRAGMA user_version").fetchone()[0]
        tables = con.execute("SELECT type, name, sql FROM sqlite_master WHERE name NOT LIKE 'sqlite_%' "
                             "ORDER BY type, name").fetchall()
        return version, tables
    finally:
        con.close()


def _made_by_an_older_runner(path, upto: int) -> None:
    con = sqlite3.connect(path, isolation_level=None)
    for n, migration in enumerate(schema.MIGRATIONS[:upto], 1):
        for stmt in _split(migration):
            con.execute(stmt)
        con.execute(f"PRAGMA user_version = {n}")
    con.execute("INSERT INTO trigger_decisions (issue_key, tag_activity_id, author, accepted, tagged_at_ms) "
                "VALUES ('ACME-1', 'a-1', 'j.doe', 1, 1)")
    con.close()


@pytest.mark.parametrize("upto", [1, 4, 19, len(schema.MIGRATIONS) - 1])
def test_an_older_database_brought_up_to_date_is_the_database_made_today_and_keeps_its_rows(tmp_path, upto):
    Store(tmp_path / "new.db").close()
    old = tmp_path / "old.db"
    _made_by_an_older_runner(old, upto)
    Store(old).close()
    assert _shape(old) == _shape(tmp_path / "new.db")
    assert _shape(old)[0] == len(schema.MIGRATIONS)
    con = sqlite3.connect(old)
    row = con.execute("SELECT issue_key, tag_activity_id, author, accepted, tagged_at_ms FROM trigger_decisions"
                      ).fetchall()
    con.close()
    assert row == [("ACME-1", "a-1", "j.doe", 1, 1)]  # the row as the older runner wrote it, every value


def test_a_ticket_queued_before_the_update_that_records_let_go_tickets_is_still_queued_after_it(tmp_path):
    """Migration 28 (trigger_decisions.let_go_at): a decision an older runner accepted is queued as it was; only its
    turn lets it go."""
    old = tmp_path / "old.db"
    _made_by_an_older_runner(old, 27)
    store = TaskStore(old)
    assert store.version == len(schema.MIGRATIONS)
    assert [(d.issue_key, d.tag_activity_id) for d in store.accepted_untaken()] == [("ACME-1", "a-1")]
    store.mark_let_go("ACME-1", "a-1", "2026-10-20T07:00:00+00:00")
    assert store.accepted_untaken() == []
    store.close()


def test_a_migration_that_fails_leaves_the_database_at_the_version_before_it(tmp_path, monkeypatch):
    db = tmp_path / "runner.db"
    _made_by_an_older_runner(db, len(schema.MIGRATIONS))
    before = _shape(db)
    broken = "CREATE TABLE half_done (x INTEGER); INSERT INTO no_such_table VALUES (1);"
    monkeypatch.setattr(schema, "MIGRATIONS", [*schema.MIGRATIONS, broken])
    monkeypatch.setattr("arceus_runner.db.MIGRATIONS", schema.MIGRATIONS)
    with pytest.raises(sqlite3.OperationalError):
        Store(db)
    assert _shape(db) == before  # neither the table it made nor a new version

