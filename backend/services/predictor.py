"""Save the winning model on this computer and use it on new rows."""

import os
import re
import uuid
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from services.data_type_utils import read_amounts
from services.input_schema import (
    build_input_schema,
    find_new_columns,
    read_like_training,
    schema_for_older_model,
)
from services.model_comparer import _candidates, compare_models
from services.model_trainer import _build_pipeline, prepare_training_data

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
MODEL_ID_PATTERN = re.compile(r"[0-9a-f]{32}")


class ModelNotFoundError(ValueError):
    """Raised when there is no saved model with the given ID."""


def _unused_name(name: str, taken) -> str:
    """Return a column name that will not replace one of the user's columns."""
    while name in taken:
        name = f"model_{name}"
    return name


def _write_model(contents: dict, path: Path) -> None:
    """Save a model completely or not at all.

    A failed save never touches ``path``, because the file is written under a
    temporary name first. Replacing a file in the same folder is atomic.
    """
    temporary = path.with_name(f"{path.stem}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("xb") as file:
            joblib.dump(contents, file)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)
    finally:
        # After a successful replace this file no longer exists.
        temporary.unlink(missing_ok=True)


def save_best_model(
    df: pd.DataFrame,
    target_column: str,
    task_type: str | None = None,
    include_columns: list[str] | None = None,
    exclude_columns: list[str] | None = None,
) -> dict:
    """Compare models, refit the winner on all labelled rows and save it."""
    comparison = compare_models(
        df, target_column, task_type, include_columns, exclude_columns
    )
    best = comparison["best_model"]
    if best == "simple_guess":
        raise ValueError("Not saved: no model was clearly better than simple guessing.")

    prepared = prepare_training_data(
        df, target_column, task_type, include_columns, exclude_columns
    )
    features = prepared["features"]
    pipeline = _build_pipeline(
        _candidates(prepared["task_type"], len(features))[best],
        prepared["numeric"],
        prepared["categorical"],
    )
    pipeline.fit(features, prepared["target"])

    model_id = uuid.uuid4().hex
    MODEL_DIR.mkdir(exist_ok=True)
    _write_model(
        {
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
        },
        MODEL_DIR / f"{model_id}.joblib",
    )
    return {
        "model_id": model_id,
        "model": best,
        "task_type": prepared["task_type"],
        "excluded_columns": prepared["excluded"],
        "required_columns": [str(name) for name in features.columns],
        "test_metrics": comparison["test_metrics"],
        "warnings": comparison["warnings"],
    }


def _load(model_id: str) -> dict:
    """Load only a file this app created. Never load uploaded model files."""
    if not MODEL_ID_PATTERN.fullmatch(model_id):
        raise ModelNotFoundError("No saved model has that ID.")
    path = MODEL_DIR / f"{model_id}.joblib"
    if not path.is_file():
        raise ModelNotFoundError("No saved model has that ID.")
    saved = joblib.load(path)
    if saved["sklearn_version"] != sklearn.__version__:
        raise ValueError("This model was saved with another scikit-learn version. Save it again.")
    if "schema" not in saved:
        saved["schema"] = schema_for_older_model(saved)
    return saved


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
        if name in schema["numeric"]:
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
            features[name] = column

    pipeline = saved["pipeline"]
    predicted = pipeline.predict(features)
    if saved["task_type"] == "classification":
        answers = [str(value) for value in predicted]
        confidence = [round(float(row.max()), 4) for row in pipeline.predict_proba(features)]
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
        "predictions": [
            {"row_number": number, "prediction": answer, "confidence": score}
            for number, (answer, score) in enumerate(zip(answers, confidence), start=1)
        ],
        "warnings": warnings,
        "predictions_csv": output.to_csv(index=False),
    }
