"""Migrations 0003 and 0004 only add tables."""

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
