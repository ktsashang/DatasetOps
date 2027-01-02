"""Record every attempt to train, so that it can be explained later.

Direct training is recorded once, when it ends. Background runs are stored as queued
first, and training_worker.py then moves them on. Both describe results and errors
with the same functions.
"""

import logging
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from threading import Lock
from typing import Any

import pandas as pd
import sklearn
from sqlalchemy import func, select, update
from sqlalchemy.orm import Session, joinedload

from services.database import SQLAlchemyError, TrainingRun, read_session, utc_now, write_session
from services.errors import UserInputError, describe_error
from services.model_comparer import SELECTION_SCORES
from services.model_store import build_model_entry
from services.model_trainer import RANDOM_SEED, TEST_SIZE, NoUsableColumnsError, list_excluded
from services.predictor import MODEL_ID_PATTERN, NoBetterThanGuessingError, model_path

logger = logging.getLogger(__name__)

UNEXPECTED_ERROR = "Training failed because of an unexpected error."
HISTORY_WARNING = "This run could not be saved in the history."
STOPPED_MESSAGE = "The server was stopped before this run finished."
MAX_WAITING_RUNS = 10
UNFINISHED = ("queued", "running")

# Counting the waiting runs and adding one must not be split by another request.
_queue_lock = Lock()


class RunNotFoundError(LookupError):
    """Raised when there is no training run with the given ID."""


class UnexpectedTrainingError(RuntimeError):
    """Raised instead of an error whose message could contain cell values."""


class QueueFullError(RuntimeError):
    """Raised when too many background runs are already waiting."""


class RunEndedError(RuntimeError):
    """Raised when a result arrives for a run that is no longer running."""


def _describe_result(settings: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    """Return the columns to store. The three training functions differ a little."""
    return {
        "task_type": result.get("task_type"),
        "features_used": result.get("features_used"),
        "date_formats": result.get("date_formats"),
        "excluded_columns": result.get("excluded_columns"),
        "leaderboard": result.get("leaderboard"),
        "best_model": result.get("best_model") or result.get("model"),
        "metrics": result.get("test_metrics") or result.get("metrics"),
        "simple_guess_metrics": result.get("simple_guess_metrics"),
        "warnings": result.get("warnings"),
        "settings": {
            **settings,
            **{
                name: result.get(name)
                for name in ("cv_folds", "selection_score", "train_rows", "test_rows")
            },
        },
    }


def describe_failure(settings: dict[str, Any], error: Exception) -> dict[str, Any]:
    """Return the columns to store. Only messages written by this app are stored."""
    if isinstance(error, UserInputError):
        failure = {"error": str(error)}
    else:
        failure = {"error": UNEXPECTED_ERROR}
        logger.error("Training failed: %s", describe_error(error))
    if isinstance(error, NoBetterThanGuessingError):
        failure |= _describe_result(settings, error.comparison)
    elif isinstance(error, NoUsableColumnsError):
        failure["excluded_columns"] = list_excluded(error.decisions)
    return failure


def _save(run: TrainingRun) -> bool:
    """Store a run that has no model file. Return whether that worked."""
    try:
        with write_session() as session:
            session.add(run)
    except SQLAlchemyError as error:
        logger.error("A training run was not saved: %s", describe_error(error))
        return False
    return True


@contextmanager
def _keep_model_file_only_if_stored(model_id: str) -> Iterator[None]:
    """Remove the model file if its database row cannot be saved."""
    try:
        yield
    except BaseException:
        model_path(model_id).unlink(missing_ok=True)
        raise


def _describe_request(
    target_column: str,
    task_type: str | None,
    include_columns: list[str] | None,
    exclude_columns: list[str] | None,
    **details: str | None,
) -> dict[str, Any]:
    """Return the columns that are known before training starts."""
    return {
        "id": uuid.uuid4().hex,
        "target_column": target_column,
        "requested_task_type": task_type,
        # Forms send an empty list as one empty name.
        "include_columns": [name for name in include_columns or [] if name],
        "exclude_columns": [name for name in exclude_columns or [] if name],
        "settings": {
            "random_seed": RANDOM_SEED,
            "test_size": TEST_SIZE,
            "sklearn_version": sklearn.__version__,
        },
        "created_at": utc_now(),
        **details,
    }


def train_and_record(
    train: Callable[..., dict[str, Any]],
    df: pd.DataFrame,
    target_column: str,
    task_type: str | None = None,
    include_columns: list[str] | None = None,
    exclude_columns: list[str] | None = None,
    *,
    kind: str,
    dataset_name: str,
    dataset_id: str | None = None,
) -> dict[str, Any]:
    """Call a training function and store the run, whether it succeeds or fails.

    If the history cannot be saved, the result has a warning. With a model file, that
    is an error instead, because nothing would keep track of the file.
    """
    request = _describe_request(
        target_column, task_type, include_columns, exclude_columns,
        kind=kind, dataset_name=dataset_name, dataset_id=dataset_id,
    )
    request["started_at"] = request["created_at"]
    settings = request.pop("settings")
    try:
        result = train(df, target_column, task_type, include_columns, exclude_columns)
    except Exception as error:
        outcome = {"settings": settings, **describe_failure(settings, error)}
        _save(TrainingRun(**request, **outcome, status="failed", finished_at=utc_now()))
        if isinstance(error, ValueError):
            raise
        raise UnexpectedTrainingError(UNEXPECTED_ERROR) from None

    run = TrainingRun(
        **request, **_describe_result(settings, result), status="succeeded", finished_at=utc_now()
    )
    if "model_id" in result:
        with _keep_model_file_only_if_stored(result["model_id"]):
            run.model = build_model_entry(result)
            with write_session() as session:
                session.add(run)
    elif not _save(run):
        return {**result, "warnings": [*result.get("warnings", []), HISTORY_WARNING]}
    return result


def _count_waiting(session: Session) -> int:
    return session.scalar(
        select(func.count()).select_from(TrainingRun).where(TrainingRun.status == "queued")
    )


def queue_run(
    target_column: str,
    task_type: str | None,
    include_columns: list[str] | None,
    exclude_columns: list[str] | None,
    *,
    dataset_id: str,
    dataset_name: str,
    store_with_it: Callable[[Session, str], None] | None = None,
) -> str:
    """Store a run that the worker will train, and return its ID.

    ``store_with_it`` makes other changes in the same transaction. If it raises an
    error, there is no run either.
    """
    with _queue_lock, write_session() as session:
        if _count_waiting(session) >= MAX_WAITING_RUNS:
            raise QueueFullError(
                f"{MAX_WAITING_RUNS} training runs are already waiting. "
                "Please try again when one of them has started."
            )
        run = TrainingRun(
            **_describe_request(
                target_column, task_type, include_columns, exclude_columns,
                kind="save", dataset_name=dataset_name, dataset_id=dataset_id,
            ),
            status="queued",
        )
        session.add(run)
        if store_with_it:
            session.flush()
            store_with_it(session, run.id)
        return run.id


def has_free_place() -> bool:
    """Return whether another run may wait."""
    with read_session() as session:
        return _count_waiting(session) < MAX_WAITING_RUNS


def _change_run(session: Session, run_id: str, expected: str, **values: Any) -> bool:
    """Change a run only if it still has the expected status. Return whether it had.

    One statement checks and changes the row, so nothing can happen in between.
    """
    change = update(TrainingRun).where(TrainingRun.id == run_id, TrainingRun.status == expected)
    return session.execute(
        change.values(**values).execution_options(synchronize_session=False)
    ).rowcount == 1


def start_next_run() -> dict[str, Any] | None:
    """Mark the oldest waiting run as running. Return what training needs, or None."""
    with write_session() as session:
        run = session.scalar(
            select(TrainingRun)
            .where(TrainingRun.status == "queued")
            .order_by(TrainingRun.created_at, TrainingRun.id)
            .limit(1)
        )
        if run is None:
            return None
        details = {
            "run_id": run.id,
            "dataset_id": run.dataset_id,
            "settings": run.settings,
            "choices": (
                run.target_column, run.requested_task_type, run.include_columns, run.exclude_columns
            ),
        }
        started = _change_run(session, run.id, "queued", status="running", started_at=utc_now())
        return details if started else None


def save_step(run_id: str, step: str) -> None:
    """Store what a running run is doing."""
    with write_session() as session:
        _change_run(session, run_id, "running", current_step=step)


def finish_run(run_id: str, settings: dict[str, Any], result: dict[str, Any]) -> None:
    """Store the result and its model together. Remove the model file if that fails.

    The file must already exist, under the ID of the run.
    """
    with _keep_model_file_only_if_stored(run_id):
        model = build_model_entry({**result, "model_id": run_id})
        model.run_id = run_id
        with write_session() as session:
            if not _change_run(
                session, run_id, "running", **_describe_result(settings, result),
                status="succeeded", current_step=None, finished_at=utc_now(),
            ):
                raise RunEndedError("The run is no longer running.")
            session.add(model)


def fail_run(run_id: str, message: str, **details: Any) -> bool:
    """Mark a running run as failed. Return False if it had already ended."""
    with write_session() as session:
        return _change_run(
            session, run_id, "running", **{"error": message, **details},
            status="failed", finished_at=utc_now(),
        )


def fail_unfinished_runs(message: str, statuses: tuple[str, ...] = UNFINISHED) -> int:
    """Mark all runs with these statuses as failed. Return how many there were."""
    with write_session() as session:
        return session.execute(
            update(TrainingRun)
            .where(TrainingRun.status.in_(statuses))
            .values(status="failed", error=message, finished_at=utc_now())
            .execution_options(synchronize_session=False)
        ).rowcount


def clean_up_after_stop() -> None:
    """Fail the runs that an earlier server left unfinished, and delete their files.

    A background model has the ID of its run. So a file belongs to an unfinished run
    only if the names match. Any other unlisted file can be an older model of the user.
    """
    with read_session() as session:
        unfinished = session.scalars(
            select(TrainingRun.id)
            .where(TrainingRun.status.in_(UNFINISHED), ~TrainingRun.model.has())
        ).all()
    for run_id in unfinished:
        model_path(run_id).unlink(missing_ok=True)
    fail_unfinished_runs(STOPPED_MESSAGE)


def _find_score(run: TrainingRun) -> dict[str, Any]:
    """Return the score that models are compared by, from the stored metrics."""
    name = SELECTION_SCORES.get(run.task_type)
    return {"score_name": name, "score": (run.metrics or {}).get(name)}


def _describe_briefly(run: TrainingRun) -> dict[str, Any]:
    return {
        "run_id": run.id,
        "dataset_id": run.dataset_id,
        "dataset_name": run.dataset_name,
        "dataset_deleted": bool(run.dataset and run.dataset.deleted_at),
        "kind": run.kind,
        "status": run.status,
        "target_column": run.target_column,
        "task_type": run.task_type,
        "current_step": run.current_step,
        "best_model": run.best_model,
        **_find_score(run),
        "model_id": run.model.id if run.model else None,
        "model_deleted": bool(run.model and run.model.deleted_at),
        "error": run.error,
        **{
            name: moment.isoformat() if (moment := getattr(run, name)) else None
            for name in ("created_at", "started_at", "finished_at")
        },
    }


def _with_dataset_and_model() -> Any:
    return select(TrainingRun).options(
        joinedload(TrainingRun.dataset), joinedload(TrainingRun.model)
    )


def list_runs() -> list[dict[str, Any]]:
    """Return a short description of every run, newest first."""
    query = _with_dataset_and_model().order_by(TrainingRun.created_at.desc(), TrainingRun.id)
    with read_session() as session:
        return [_describe_briefly(run) for run in session.scalars(query)]


def view_run(run_id: str) -> dict[str, Any]:
    """Return everything that is known about one run."""
    valid = MODEL_ID_PATTERN.fullmatch(run_id)
    with read_session() as session:
        query = _with_dataset_and_model().where(TrainingRun.id == run_id)
        run = session.scalar(query) if valid else None
        if run is None:
            raise RunNotFoundError("No training run has that ID.")
        return {
            **_describe_briefly(run),
            **{
                name: getattr(run, name)
                for name in (
                    "requested_task_type", "include_columns", "exclude_columns", "features_used",
                    "date_formats", "excluded_columns", "settings", "leaderboard", "metrics",
                    "simple_guess_metrics", "warnings",
                )
            },
        }
