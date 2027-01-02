"""Save the winning model on this computer and use it on new rows."""

import logging
import os
import re
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import BinaryIO

import joblib
import numpy as np
import pandas as pd
import sklearn

from services.data_type_utils import (
    COMMA_NUMBER_ADVICE,
    find_comma_numbers,
    has_unclear_commas,
    is_comma_number_column,
    read_amounts,
)
from services.date_features import date_format_label, describe_bad_dates, read_dates
from services.errors import UserInputError, describe_error
from services.input_schema import (
    build_input_schema,
    find_new_columns,
    read_like_training,
    schema_for_older_model,
)
from services.model_comparer import _candidates, compare_models, ignore_step
from services.model_trainer import _build_pipeline, prepare_training_data

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
MODEL_ID_PATTERN = re.compile(r"[0-9a-f]{32}")
# The names that write_atomically uses until a file is complete.
TEMPORARY_NAME_PATTERN = re.compile(r"[0-9a-f]{32}\.[0-9a-f]{32}\.tmp")
# What every version of the app has stored in a model file.
MODEL_CONTENTS = {
    "pipeline", "task_type", "model", "target_column", "features", "numeric",
    "known_categories", "sklearn_version",
}

logger = logging.getLogger(__name__)


class ModelNotFoundError(ValueError):
    """Raised when there is no saved model with the given ID."""

    def __init__(self) -> None:
        super().__init__(
            "No saved model has that ID. It was deleted, or its file is missing."
        )


class DamagedModelError(ValueError):
    """Raised when a model file exists but cannot be used."""

    def __init__(self) -> None:
        super().__init__(
            "This model cannot be used, because its file is damaged or incomplete. "
            "Train the model again."
        )


class NoBetterThanGuessingError(UserInputError):
    """Raised when no model is worth saving. ``comparison`` still has all scores."""

    def __init__(self, comparison: dict) -> None:
        super().__init__("Not saved: no model was clearly better than simple guessing.")
        self.comparison = comparison


def _unused_name(name: str, taken) -> str:
    """Return a column name that will not replace one of the user's columns."""
    while name in taken:
        name = f"model_{name}"
    return name


def model_path(model_id: str) -> Path:
    """Return where a model is stored. Refuse anything but a generated ID."""
    if not MODEL_ID_PATTERN.fullmatch(model_id):
        raise ModelNotFoundError()
    return MODEL_DIR / f"{model_id}.joblib"


def write_atomically(path: Path, write: Callable[[BinaryIO], object]) -> None:
    """Save a file completely or not at all. ``write`` receives the open file.

    A failed save never touches ``path``, because the file is written under a
    temporary name first. Replacing a file in the same folder is atomic.
    """
    temporary = path.with_name(f"{path.stem}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("xb") as file:
            write(file)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)
    finally:
        # After a successful replace this file no longer exists.
        temporary.unlink(missing_ok=True)


def remove_temporary_files(folder: Path) -> None:
    """Delete what write_atomically left in a folder when the process was killed."""
    for path in folder.glob("*.tmp"):
        if TEMPORARY_NAME_PATTERN.fullmatch(path.name):
            path.unlink(missing_ok=True)


def _write_model(contents: dict, path: Path) -> None:
    """Save a model completely or not at all."""
    write_atomically(path, lambda file: joblib.dump(contents, file))


def fit_best_model(
    df: pd.DataFrame,
    target_column: str,
    task_type: str | None = None,
    include_columns: list[str] | None = None,
    exclude_columns: list[str] | None = None,
    on_step: Callable[[str], None] = ignore_step,
) -> tuple[dict, dict]:
    """Compare models and refit the winner on all labelled rows, without saving it.

    Returns the contents of the model file, and the result to show.
    """
    comparison = compare_models(
        df, target_column, task_type, include_columns, exclude_columns, on_step
    )
    best = comparison["best_model"]
    if best == "simple_guess":
        raise NoBetterThanGuessingError(comparison)

    on_step("Training the best model on all rows")
    prepared = prepare_training_data(
        df, target_column, task_type, include_columns, exclude_columns
    )
    features = prepared["features"]
    pipeline = _build_pipeline(
        _candidates(prepared["task_type"], len(features))[best],
        prepared["numeric"],
        prepared["categorical"],
        prepared["dates"],
    )
    pipeline.fit(features, prepared["target"])

    contents = {
        "pipeline": pipeline,
        "task_type": prepared["task_type"],
        "model": best,
        "target_column": target_column,
        "features": list(features.columns),
        "numeric": prepared["numeric"],
        "known_categories": {
            name: set(features[name].dropna())
            for name in prepared["categorical"]
        },
        "schema": build_input_schema(prepared, target_column),
        "sklearn_version": sklearn.__version__,
    }
    return contents, {
        **comparison,
        "model": best,
        "required_columns": [str(name) for name in features.columns],
    }


def write_model_file(contents: dict, model_id: str) -> None:
    """Store a fitted model under its ID."""
    MODEL_DIR.mkdir(exist_ok=True)
    _write_model(contents, model_path(model_id))


def save_best_model(
    df: pd.DataFrame,
    target_column: str,
    task_type: str | None = None,
    include_columns: list[str] | None = None,
    exclude_columns: list[str] | None = None,
) -> dict:
    """Compare models, refit the winner on all labelled rows and save it."""
    contents, result = fit_best_model(
        df, target_column, task_type, include_columns, exclude_columns
    )
    model_id = uuid.uuid4().hex
    write_model_file(contents, model_id)
    return {**result, "model_id": model_id}


def _damaged(error: Exception) -> DamagedModelError:
    """Log why a model cannot be used. The user never sees the original text."""
    logger.error("A model file cannot be used: %s", describe_error(error))
    return DamagedModelError()


def _load(model_id: str) -> dict:
    """Load only a file this app created. Never load uploaded model files."""
    path = model_path(model_id)
    if not path.is_file():
        raise ModelNotFoundError()
    try:
        saved = joblib.load(path)
    except FileNotFoundError:
        # It was deleted by another request just now.
        raise ModelNotFoundError() from None
    except Exception as error:
        # A damaged file can cause almost any error. Only a disk problem has a number.
        if isinstance(error, OSError) and error.errno:
            raise
        raise _damaged(error) from None
    if not isinstance(saved, dict) or not MODEL_CONTENTS <= saved.keys():
        raise DamagedModelError()
    if saved["sklearn_version"] != sklearn.__version__:
        raise ValueError("This model was saved with another scikit-learn version. Save it again.")
    if "schema" not in saved:
        saved["schema"] = schema_for_older_model(saved)
    return saved


def _check_dates(column: pd.Series, name: str, date_format: str) -> str | None:
    """Return a warning about dates that do not fit the saved format, if any.

    Raise ValueError if most do not fit, because the answers would then be based
    on filled values instead of the user's dates.
    """
    dates = column.dropna()
    bad_values = dates[read_dates(dates, date_format).isna()]
    if bad_values.empty:
        return None
    problem, hint = describe_bad_dates(bad_values, date_format)
    if len(bad_values) > len(dates) / 2:
        raise ValueError(
            f"Column {name} must contain dates written as {date_format_label(date_format)}, "
            f"as in training. {len(bad_values)} of {len(dates)} date(s) are not.{hint}"
        )
    return f"{name}: {problem} and were treated as blank.{hint}"


def predict_rows(model_id: str, df: pd.DataFrame) -> dict:
    """Return one prediction per row without changing the input."""
    saved = _load(model_id)
    schema = saved["schema"]
    if df.columns.duplicated().any():
        raise ValueError("Column names must be unique.")
    missing = [str(name) for name in schema["features"] if name not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}.")

    features = pd.DataFrame(index=df.index)
    unclear_commas = has_unclear_commas(df)
    # Models saved before dates were supported have no formats.
    date_formats = schema.get("dates", {})
    warnings = []
    new_columns = find_new_columns(df, schema)
    if new_columns:
        warnings.append(
            f"Ignored columns that were not in the training data: {', '.join(new_columns)}."
        )
    for name in schema["features"]:
        column = read_like_training(df[name], name, schema)
        blank_count = int(column.isna().sum())
        if blank_count:
            warnings.append(
                f"{name}: {blank_count} blank value(s) filled using the training data."
            )
        if name in date_formats:
            if warning := _check_dates(column, name, date_formats[name]):
                warnings.append(warning)
            features[name] = column
        elif name in schema["numeric"]:
            if unclear_commas and find_comma_numbers(column).any():
                raise ValueError(f"Column {name} {COMMA_NUMBER_ADVICE}")
            messy = name in schema.get("messy_numbers", [])
            numbers = read_amounts(column) if messy else pd.to_numeric(column, errors="coerce")
            bad_count = int((numbers.isna() & column.notna()).sum())
            if bad_count and not messy:
                raise ValueError(f"Column {name} must contain only numbers.")
            if bad_count:
                warnings.append(
                    f"{name}: {bad_count} cell(s) are not numbers and were treated as blank."
                )
            numbers = numbers.astype("float64")
            infinite_count = int(np.isinf(numbers).sum())
            if infinite_count:
                warnings.append(
                    f"{name}: {infinite_count} infinite value(s) were treated as blank."
                )
            features[name] = numbers.replace([np.inf, -np.inf], np.nan)
        else:
            unseen = set(column.dropna()) - saved["known_categories"][name]
            if unseen:
                warnings.append(f"{name}: contains values the model never saw.")
            if unclear_commas and is_comma_number_column(column):
                warnings.append(f"{name}: {COMMA_NUMBER_ADVICE}")
            features[name] = column

    pipeline = saved["pipeline"]
    is_category = saved["task_type"] == "classification"
    try:
        predicted = pipeline.predict(features)
        probabilities = pipeline.predict_proba(features) if is_category else []
    except Exception as error:
        # The features were checked above, so the cause is inside the model.
        raise _damaged(error) from None
    if is_category:
        answers = [str(value) for value in predicted]
        confidence = [round(float(row.max()), 4) for row in probabilities]
    else:
        answers = [round(float(value), 4) for value in predicted]
        confidence = [None] * len(answers)

    output = df.copy()
    answer_columns = {f"predicted_{saved['target_column']}": answers}
    if saved["task_type"] == "classification":
        answer_columns["confidence"] = confidence
    for name, values in answer_columns.items():
        free_name = _unused_name(name, output.columns)
        if free_name != name:
            warnings.append(
                f"Your file already has a {name} column, so the new one is named {free_name}."
            )
        output[free_name] = values

    return {
        "model": saved["model"],
        "target_column": saved["target_column"],
        # How each date was read. A file with the other order of day and month may
        # fit the format too, so only a person can notice that it is wrong.
        "date_formats": {
            str(name): date_format_label(date_format)
            for name, date_format in date_formats.items()
        },
        "predictions": [
            {"row_number": number, "prediction": answer, "confidence": score}
            for number, (answer, score) in enumerate(zip(answers, confidence), start=1)
        ],
        "warnings": warnings,
        "predictions_csv": output.to_csv(index=False),
    }
