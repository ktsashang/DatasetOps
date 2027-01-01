"""Every test gets its own database and folders, so no test can touch the real ones."""

import os
import shutil
from collections.abc import Iterator
from pathlib import Path

import pytest

# Set before the app is imported. Work outside a test then fails instead of using
# the real database, because this folder does not exist.
os.environ["DATABASE_URL"] = "sqlite:////folder-that-does-not-exist/tests.db"

from services import database, dataset_store, predictor  # noqa: E402



def use_folder(patch: pytest.MonkeyPatch, folder: Path) -> None:
    """Point the app at a temporary folder."""
    patch.setenv("DATABASE_URL", f"sqlite:///{folder / 'test.db'}")
    patch.setattr(dataset_store, "DATASET_DIR", folder / "datasets")
    patch.setattr(predictor, "MODEL_DIR", folder / "models")


@pytest.fixture(scope="session", autouse=True)
def shared_storage(tmp_path_factory) -> Iterator[Path]:
    """Storage for fixtures that run once per module, before any single test.

    The migrations also run only once, because copying an empty database is much faster.
    """
    folder = tmp_path_factory.mktemp("shared_storage")
    with pytest.MonkeyPatch.context() as patch:
        use_folder(patch, folder)
        database.run_migrations()
        database.close_engine()
        shutil.copy(folder / "test.db", folder / "empty.db")
        yield folder
        database.close_engine()


@pytest.fixture(autouse=True)
def storage(shared_storage, tmp_path_factory, monkeypatch) -> Iterator[Path]:
    """Return the folder with this test's own database, datasets and models.

    It is not tmp_path, because some tests check that tmp_path holds only models.
    """
    folder = tmp_path_factory.mktemp("storage")
    shutil.copy(shared_storage / "empty.db", folder / "test.db")
    chosen_by_module = predictor.MODEL_DIR
    use_folder(monkeypatch, folder)
    if chosen_by_module != shared_storage / "models":
        monkeypatch.setattr(predictor, "MODEL_DIR", chosen_by_module)
    yield folder
    database.close_engine()
    shutil.rmtree(folder)
