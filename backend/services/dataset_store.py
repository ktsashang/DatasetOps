"""Keep uploaded CSV files: the exact bytes on disk, their description in the database."""

import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session, joinedload

from services.csv_service import ParsedCSVUpload, parse_csv_contents
from services.database import (
    BACKEND_DIR,
    Dataset,
    DatasetParent,
    read_session,
    utc_now,
    write_session,
)
from services.dataset_summary import summarize_dataset
from services.predictor import MODEL_ID_PATTERN, write_atomically

DATASET_DIR = BACKEND_DIR / "datasets"


class DatasetNotFoundError(LookupError):
    """Raised when there is no saved dataset, or no file, for the given ID."""


def _path(dataset: Dataset) -> Path:
    return DATASET_DIR / dataset.file_path


def _find(session: Any, dataset_id: str) -> Dataset:
    """Return a dataset that was not deleted. All IDs are generated the same way."""
    valid = MODEL_ID_PATTERN.fullmatch(dataset_id)
    dataset = session.get(Dataset, dataset_id) if valid else None
    if dataset is None or dataset.deleted_at:
        raise DatasetNotFoundError("No saved dataset has that ID. It may have been deleted.")
    return dataset


def _describe(dataset: Dataset) -> dict[str, Any]:
    return {
        "dataset_id": dataset.id,
        "filename": dataset.original_filename,
        "file_size_bytes": dataset.file_size_bytes,
        "row_count": dataset.row_count,
        "column_count": dataset.column_count,
        "created_at": dataset.created_at.isoformat(),
        "parent_dataset_id": dataset.origin.parent_id if dataset.origin else None,
        "removed_rows": dataset.origin.removed_rows if dataset.origin else None,
        "file_missing": not _path(dataset).is_file(),
    }


def save_dataset(
    contents: bytes,
    filename: str,
    dataset_id: str | None = None,
    store_with_it: Callable[[Session, str], None] | None = None,
) -> dict[str, Any]:
    """Check a CSV completely, then store its bytes and description, or neither.

    ``store_with_it`` makes other changes in the same transaction. If it raises an
    error, the dataset is not saved either. With a fixed ``dataset_id``, a file that a
    killed server left behind is replaced instead of staying there unnoticed.
    """
    df = parse_csv_contents(contents, filename).dataframe
    dataset_id = dataset_id or uuid.uuid4().hex
    dataset = Dataset(
        id=dataset_id,
        original_filename=filename,
        file_path=f"{dataset_id}.csv",
        file_size_bytes=len(contents),
        row_count=len(df),
        column_count=len(df.columns),
        created_at=utc_now(),
    )
    path = _path(dataset)
    DATASET_DIR.mkdir(exist_ok=True)
    write_atomically(path, lambda file: file.write(contents))
    try:
        with write_session() as session:
            session.add(dataset)
            session.flush()
            if store_with_it:
                store_with_it(session, dataset_id)
                session.flush()
            description = _describe(dataset)
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return description


def list_datasets() -> list[dict[str, Any]]:
    """Return all saved datasets, newest first."""
    with read_session() as session:
        query = (
            select(Dataset)
            .options(joinedload(Dataset.origin))
            .where(Dataset.deleted_at.is_(None))
            .order_by(Dataset.created_at.desc(), Dataset.id)
        )
        return [_describe(dataset) for dataset in session.scalars(query)]


def read_dataset_file(dataset_id: str) -> tuple[bytes, str]:
    """Return the saved bytes of a dataset and its filename."""
    with read_session() as session:
        dataset = _find(session, dataset_id)
        path, filename = _path(dataset), dataset.original_filename
    try:
        return path.read_bytes(), filename
    except FileNotFoundError:
        raise DatasetNotFoundError("The file of this dataset is missing.") from None


def read_dataset(
    dataset_id: str, as_text: bool = False, keep_original: bool = False
) -> ParsedCSVUpload:
    """Read a saved file exactly as if it had just been uploaded."""
    return parse_csv_contents(*read_dataset_file(dataset_id), as_text, keep_original)


def view_dataset(dataset_id: str) -> dict[str, Any]:
    """Return the description of a dataset with the same summary as a preview."""
    df = read_dataset(dataset_id).dataframe
    with read_session() as session:
        description = _describe(_find(session, dataset_id))
    return {**description, **summarize_dataset(df)}


def record_parent(session: Session, dataset_id: str, parent_id: str, removed_rows: int) -> None:
    """Link a new dataset to the one it was made from, which must still exist.

    The parent's row is locked, so it cannot be deleted until this is stored.
    """
    session.scalar(select(Dataset).where(Dataset.id == parent_id).with_for_update())
    _find(session, parent_id)
    session.add(DatasetParent(
        dataset_id=dataset_id, parent_id=parent_id, removed_rows=removed_rows
    ))


def delete_dataset(dataset_id: str) -> None:
    """Remove the file and the list entry. The row stays, because runs refer to it.

    The file is removed before the commit. If that fails, nothing has changed. If
    the commit fails, the entry is still listed and can be deleted again.
    """
    with write_session() as session:
        dataset = _find(session, dataset_id)
        dataset.deleted_at = utc_now()
        session.flush()
        _path(dataset).unlink(missing_ok=True)
