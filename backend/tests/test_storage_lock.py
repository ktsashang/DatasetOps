"""Only one copy of the app may use a storage folder."""

import importlib.util
import logging
import sys

import pytest
from fastapi.testclient import TestClient

import main
from services import database, storage_lock
from services.storage_lock import AlreadyRunningError, hold_storage
from tests.test_database import table_names


def test_second_holder_is_refused_until_the_first_one_ends(tmp_path):
    first = hold_storage(tmp_path)
    with pytest.raises(AlreadyRunningError, match="DatasetOps is already running"):
        hold_storage(tmp_path)

    first.release()

    hold_storage(tmp_path).release()
    assert list(tmp_path.iterdir()) == []


def test_lock_is_taken_before_the_migrations(storage, monkeypatch):
    path = storage / "new.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{path}")
    lock = hold_storage(storage)

    with pytest.raises(AlreadyRunningError):
        with TestClient(main.app):
            pass
    assert not path.exists()

    lock.release()
    with TestClient(main.app):
        assert table_names(path)


def test_failed_start_releases_the_lock(storage, monkeypatch):
    def fail():
        raise database.MigrationError("broken")

    with monkeypatch.context() as patch:
        patch.setattr(database, "run_migrations", fail)
        with pytest.raises(database.MigrationError):
            with TestClient(main.app):
                pass

    hold_storage(storage).release()


@pytest.fixture
def lock_without_fcntl(monkeypatch):
    """Load the module as Windows would, where Python has no fcntl."""
    monkeypatch.setitem(sys.modules, "fcntl", None)  # importing it now fails
    spec = importlib.util.spec_from_file_location("storage_lock_on_windows", storage_lock.__file__)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # Windows cannot open a folder like a file either.
    monkeypatch.setattr(module, "StorageLock", lambda folder: pytest.fail("The folder was opened"))
    return module


def test_app_starts_with_one_warning_when_fcntl_is_unavailable(lock_without_fcntl, monkeypatch, caplog):
    monkeypatch.setattr(main, "hold_storage", lock_without_fcntl.hold_storage)

    with caplog.at_level(logging.WARNING), TestClient(main.app) as client:
        assert client.get("/runs").status_code == 200

    (warning,) = [record for record in caplog.records if "twice" in record.getMessage()]
    assert warning.levelno == logging.WARNING and "DatasetOps" in warning.getMessage()


def test_no_warning_when_the_lock_works(tmp_path, caplog):
    hold_storage(tmp_path).release()

    assert caplog.records == []
