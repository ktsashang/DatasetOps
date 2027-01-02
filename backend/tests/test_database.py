"""Migrations, connection settings and column types."""

import io
import sqlite3
import threading
import time

import pytest
from alembic import command
from fastapi.testclient import TestClient
from sqlalchemy import text

from main import app
from services import database, dataset_store, predictor
from services.database import Dataset, TrainingRun, read_session, utc_now, write_session

TABLES = {
    "datasets", "training_runs", "models", "alembic_version", "dataset_parents",
    "agent_sessions", "agent_steps", "agent_proposals", "agent_llm_requests",
}


@pytest.fixture
def new_path(storage, monkeypatch):
    """Point the app at a database file that does not exist yet."""
    path = storage / "new.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{path}")
    return path


def table_names(path):
    with sqlite3.connect(path) as connection:
        rows = connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
        return {name for (name,) in rows}


def make_dataset(number=0):
    return Dataset(
        id=f"{number:032x}", original_filename="d.csv", file_path=f"{number:032x}.csv",
        file_size_bytes=1, row_count=1, column_count=1, created_at=utc_now(),
    )


def make_run(**fields):
    return TrainingRun(**{
        "id": "a" * 32, "dataset_name": "d.csv", "kind": "save", "status": "succeeded",
        "target_column": "y", "created_at": utc_now(), **fields,
    })


def test_tests_never_use_the_real_storage(storage):
    for path in (dataset_store.DATASET_DIR, predictor.MODEL_DIR, database.database_url().database):
        assert str(path).startswith(str(storage))
        assert not str(path).startswith(str(database.BACKEND_DIR))


def test_startup_creates_the_tables_in_an_empty_database(new_path):
    with TestClient(app) as client:
        assert client.get("/datasets").json()["datasets"] == []

    assert table_names(new_path) == TABLES


def test_migrations_match_the_table_classes_and_can_run_twice(new_path):
    database.run_migrations()
    with write_session() as session:
        session.add(make_dataset())
    database.run_migrations()

    command.check(database.migration_config())
    with read_session() as session:
        assert session.get(Dataset, f"{0:032x}") is not None


def test_migrations_also_give_valid_postgresql(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql://user:secret@localhost/name")
    config = database.migration_config()
    config.output_buffer = io.StringIO()

    command.upgrade(config, "head", sql=True)

    sql = config.output_buffer.getvalue()
    assert "CREATE TABLE training_runs" in sql
    assert "TIMESTAMP WITH TIME ZONE" in sql and "JSON" in sql
    assert "secret" not in sql


def test_failed_migration_stops_the_app_and_changes_no_files(new_path, storage):
    with sqlite3.connect(new_path) as connection:
        # The first migration creates two tables before it reaches this one.
        connection.execute("CREATE TABLE models (something_else TEXT)")
    for folder in (dataset_store.DATASET_DIR, predictor.MODEL_DIR):
        folder.mkdir()
        (folder / f"{'b' * 32}.csv").write_bytes(b"keep me")
    before = {path: path.read_bytes() for path in storage.rglob("*") if path.is_file()}

    with pytest.raises(database.MigrationError, match="did not start") as caught:
        with TestClient(app):
            pass

    assert str(caught.value).endswith("Cause: table models already exists")

    assert {path: path.read_bytes() for path in storage.rglob("*") if path.is_file()} == before


def test_failed_first_migration_leaves_no_database_file(new_path, monkeypatch):
    def fail(config, revision):
        config.attributes["connection"].execute(text("CREATE TABLE half (id INTEGER)"))
        raise RuntimeError("broken migration")

    monkeypatch.setattr(database.command, "upgrade", fail)

    with pytest.raises(database.MigrationError):
        database.run_migrations()

    assert not new_path.exists()


def test_database_of_a_newer_version_is_refused(new_path):
    database.run_migrations()
    with write_session() as session:
        session.execute(text("UPDATE alembic_version SET version_num = 'from_the_future'"))

    with pytest.raises(database.MigrationError):
        database.run_migrations()


@pytest.mark.parametrize("url, driver", [
    ("postgres://u:p@h/d", "postgresql+psycopg"),
    ("postgresql://u:p@h/d", "postgresql+psycopg"),
    ("sqlite:///x.db", "sqlite"),
])
def test_database_url_chooses_the_driver(monkeypatch, url, driver):
    monkeypatch.setenv("DATABASE_URL", url)

    assert database.database_url().drivername == driver


@pytest.mark.parametrize("url", ["mysql://u:secret@h/d", "secret-nonsense"])
def test_unsupported_url_gives_a_clear_error_without_the_password(monkeypatch, url):
    monkeypatch.setenv("DATABASE_URL", url)

    with pytest.raises(ValueError, match="DATABASE_URL") as caught:
        database.database_url()

    assert "secret" not in str(caught.value)


def test_default_database_is_sqlite_in_the_backend_folder(monkeypatch):
    monkeypatch.delenv("DATABASE_URL")

    assert database.database_url().database == str(database.BACKEND_DIR / "datasetops.db")


def test_every_connection_checks_foreign_keys_and_waits_for_locks():
    with database.get_engine().connect() as first, database.get_engine().connect() as second:
        for connection in (first, second):
            assert connection.scalar(text("PRAGMA foreign_keys")) == 1
            assert connection.scalar(text("PRAGMA busy_timeout")) == database.BUSY_TIMEOUT_MS


def test_run_cannot_point_to_an_unknown_dataset():
    with pytest.raises(database.IntegrityError):
        with write_session() as session:
            session.add(make_run(dataset_id="c" * 32))


def test_second_writer_waits_for_the_first():
    first_is_writing, order = threading.Event(), []

    def slow_writer():
        with write_session() as session:
            session.add(make_dataset(1))
            session.flush()
            first_is_writing.set()
            time.sleep(0.3)
            order.append("first")

    thread = threading.Thread(target=slow_writer)
    thread.start()
    assert first_is_writing.wait(5)
    with write_session() as session:
        session.add(make_dataset(2))
        session.flush()
        order.append("second")
    thread.join()

    assert order == ["first", "second"]
    with read_session() as session:
        assert session.query(Dataset).count() == 2


def test_nan_and_infinite_scores_are_stored_as_null():
    nan, infinite = float("nan"), float("inf")
    with write_session() as session:
        session.add(make_run(
            metrics={"r2": nan, "mae": 1.5},
            leaderboard=[{"model": "ridge", "mean_score": -infinite}],
        ))

    with read_session() as session:
        run = session.get(TrainingRun, "a" * 32)
        raw = session.execute(text("SELECT metrics, settings FROM training_runs")).one()

    assert run.metrics == {"r2": None, "mae": 1.5}
    assert run.leaderboard == [{"model": "ridge", "mean_score": None}]
    assert "NaN" not in raw.metrics
    assert raw.settings is None  # a missing value is a real NULL, not the JSON word null


def test_times_come_back_in_utc_and_a_run_may_not_have_started():
    created = utc_now()
    with write_session() as session:
        session.add(make_run(created_at=created))

    with read_session() as session:
        run = session.get(TrainingRun, "a" * 32)

    assert run.created_at == created and run.created_at.utcoffset().total_seconds() == 0
    assert run.started_at is None and run.finished_at is None
