"""Migrations 0003 and 0004 only add tables, and 0005 adds one optional column."""

import sqlite3

from alembic import command

from services import database
from tests.test_database import table_names

NEW = {"dataset_parents", "agent_sessions", "agent_steps", "agent_proposals", "agent_llm_requests"}


def test_new_tables_can_be_added_and_removed_without_touching_the_others(storage, monkeypatch):
    path = storage / "old.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{path}")
    config = database.migration_config()

    def migrate(change, revision):
        with database.get_engine().execution_options(writes=True).begin() as connection:
            config.attributes["connection"] = connection
            change(config, revision)

    def schema():
        with sqlite3.connect(path) as connection:
            return {name: sql for name, sql in connection.execute("SELECT name, sql FROM sqlite_master WHERE type = 'table'")}

    migrate(command.upgrade, "0002")
    before = schema()
    migrate(command.upgrade, "head")
    after = schema()

    assert after.keys() - before.keys() == NEW == table_names(path) - before.keys()
    assert {name: after[name] for name in before} == before
    migrate(command.downgrade, "0002")
    assert schema() == before


def test_proposals_from_before_found_by_are_kept(storage, monkeypatch):
    path = storage / "old.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{path}")
    config = database.migration_config()

    def migrate(change, revision):
        with database.get_engine().execution_options(writes=True).begin() as connection:
            config.attributes["connection"] = connection
            change(config, revision)

    def rows():
        with sqlite3.connect(path) as connection:
            connection.row_factory = sqlite3.Row
            return [dict(row) for row in connection.execute("SELECT * FROM agent_proposals")]

    migrate(command.upgrade, "0004")
    with sqlite3.connect(path) as connection:  # does not check foreign keys
        connection.execute(
            "INSERT INTO agent_proposals (id, session_id, position, action, reason, reason_source, evidence)"
            " VALUES ('p', 's', 0, 'remove_duplicates', 'r', 'rules', '{}')"
        )
    before = rows()
    migrate(command.upgrade, "head")
    assert rows() == [{**before[0], "found_by": None}]
    migrate(command.downgrade, "0004")
    assert rows() == before
