"""Migration 0002 must keep everything that an older database holds."""

import sqlite3

from alembic import command
from fastapi.testclient import TestClient

import main
from services import database
from services.database import utc_now

RUN_ID, MODEL_ID, DATASET_ID = "a" * 32, "b" * 32, "c" * 32


def test_upgrade_keeps_the_existing_data(storage, monkeypatch):
    path = storage / "old.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{path}")
    with database.get_engine().execution_options(writes=True).begin() as connection:
        config = database.migration_config()
        config.attributes["connection"] = connection
        command.upgrade(config, "0001")
    now = utc_now().isoformat(sep=" ").split("+")[0]
    with sqlite3.connect(path) as connection:
        connection.execute("INSERT INTO datasets VALUES (?, 'd.csv', 'c.csv', 1, 2, 3, ?, NULL)", (DATASET_ID, now))
        connection.execute(
            "INSERT INTO training_runs (id, dataset_id, dataset_name, kind, status, target_column, task_type, "
            "metrics, created_at) VALUES (?, ?, 'd.csv', 'save', 'succeeded', 'churn', 'classification', "
            "'{\"balanced_accuracy\": 0.9}', ?)", (RUN_ID, DATASET_ID, now),
        )
        connection.execute(
            "INSERT INTO models VALUES (?, ?, 'ridge', 'r2', 0.9, 'b.joblib', 5, ?, NULL)", (MODEL_ID, RUN_ID, now)
        )

    def rows(table):
        with sqlite3.connect(path) as connection:
            connection.row_factory = sqlite3.Row
            return [dict(row) for row in connection.execute(f"SELECT * FROM {table}")]

    before = {table: rows(table) for table in ("datasets", "training_runs", "models")}

    with TestClient(main.app) as client:
        run = client.get(f"/runs/{RUN_ID}").json()["run"]

    before["training_runs"][0]["current_step"] = None
    assert {table: rows(table) for table in before} == before
    assert run["status"] == "succeeded" and run["model_id"] == MODEL_ID
    assert run["score"] == 0.9 and run["current_step"] is None
