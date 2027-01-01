"""Train, and record every attempt so that it can be explained later."""

import logging
import uuid
from collections.abc import Callable
from typing import Any

import pandas as pd
import sklearn
from sqlalchemy import select
from sqlalchemy.orm import joinedload

from services.database import SQLAlchemyError, TrainingRun, read_session, utc_now, write_session
from services.errors import UserInputError, describe_error
from services.model_store import build_model_entry
from services.model_trainer import RANDOM_SEED, TEST_SIZE, NoUsableColumnsError, list_excluded
from services.predictor import MODEL_ID_PATTERN, NoBetterThanGuessingError, model_path

logger = logging.getLogger(__name__)

UNEXPECTED_ERROR = "Training failed because of an unexpected error."
HISTORY_WARNING = "This run could not be saved in the history."


class RunNotFoundError(LookupError):
    """Raised when there is no training run with the given ID."""


class UnexpectedTrainingError(RuntimeError):
    """Raised instead of an error whose message could contain cell values."""


def _add_result(run: TrainingRun, result: dict[str, Any]) -> None:
    """Copy what a training function returned. The three functions differ a little."""
    run.task_type = result.get("task_type")
    run.features_used = result.get("features_used")
    run.date_formats = result.get("date_formats")
    run.excluded_columns = result.get("excluded_columns")
    run.leaderboard = result.get("leaderboard")
    run.best_model = result.get("best_model") or result.get("model")
    run.metrics = result.get("test_metrics") or result.get("metrics")
    run.simple_guess_metrics = result.get("simple_guess_metrics")
    run.warnings = result.get("warnings")
    run.settings = {
        **run.settings,
        **{
            name: result.get(name)
            for name in ("cv_folds", "selection_score", "train_rows", "test_rows")
        },
    }


def _add_error(run: TrainingRun, error: Exception) -> None:
    """Describe a failure. Only messages written by this app are stored."""
    run.status = "failed"
    if isinstance(error, UserInputError):
        run.error = str(error)
    else:
        run.error = UNEXPECTED_ERROR
        logger.error("Training failed: %s", describe_error(error))
    if isinstance(error, NoBetterThanGuessingError):
        _add_result(run, error.comparison)
    elif isinstance(error, NoUsableColumnsError):
        run.excluded_columns = list_excluded(error.decisions)


def _save(run: TrainingRun) -> bool:
    """Store a run that has no model file. Return whether that worked."""
    try:
        with write_session() as session:
            session.add(run)
    except SQLAlchemyError as error:
        logger.error("A training run was not saved: %s", describe_error(error))
        return False
    return True


def _save_with_model(run: TrainingRun, result: dict[str, Any]) -> None:
    """Store a run and its model together. Remove the model file if that fails."""
    try:
        run.model = build_model_entry(result)
        with write_session() as session:
            session.add(run)
    except BaseException:
        model_path(result["model_id"]).unlink(missing_ok=True)
        raise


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
    now = utc_now()
    run = TrainingRun(
        id=uuid.uuid4().hex,
        dataset_id=dataset_id,
        dataset_name=dataset_name,
        kind=kind,
        status="succeeded",
        target_column=target_column,
        requested_task_type=task_type,
        # Forms send an empty list as one empty name.
        include_columns=[name for name in include_columns or [] if name],
        exclude_columns=[name for name in exclude_columns or [] if name],
        settings={
            "random_seed": RANDOM_SEED,
            "test_size": TEST_SIZE,
            "sklearn_version": sklearn.__version__,
        },
        created_at=now,
        started_at=now,
    )
    try:
        result = train(df, target_column, task_type, include_columns, exclude_columns)
    except Exception as error:
        _add_error(run, error)
        run.finished_at = utc_now()
        _save(run)
        if isinstance(error, ValueError):
            raise
        raise UnexpectedTrainingError(UNEXPECTED_ERROR) from None

    _add_result(run, result)
    run.finished_at = utc_now()
    if "model_id" in result:
        _save_with_model(run, result)
    elif not _save(run):
        return {**result, "warnings": [*result.get("warnings", []), HISTORY_WARNING]}
    return result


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
        "best_model": run.best_model,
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
