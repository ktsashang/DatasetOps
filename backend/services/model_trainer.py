"""Train a simple baseline model without leaking test data into training."""

import math

import numpy as np
import pandas as pd
from pandas.api.types import (
    infer_dtype,
    is_bool_dtype,
    is_numeric_dtype,
)
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from services.data_type_utils import (
    is_complex_column,
    is_datetime_column,
    is_number_column_with_bad_cells,
    read_amounts,
)
from services.identifier_utils import (
    has_identifier_name_hint,
    is_postal_code_name,
    is_unnamed_column,
)
from services.quality_analyzer import analyze_dataset_quality
from services.target_analyzer import analyze_target

MIN_LABELLED_ROWS = 50
MIN_ROWS_PER_CLASS = 5
# Fewer equal rows than this are usually chance, and hardly change a score.
MIN_COPIED_SHARE = 0.05
# The scores square the errors, and larger numbers would overflow.
MAX_TARGET_SIZE = 1e100
TEST_SIZE = 0.2
RANDOM_SEED = 42
TASK_TYPES = ("classification", "regression")
EXCLUSION_REASONS = {
    "identifier": "Looks like an identifier.",
    "row_numbers": "Looks like row numbers.",
    "constant": "Empty or has only one value.",
    "date": "Dates need separate preparation.",
    "free_text": "Too many different text values.",
}


def _has_unique_whole_numbers(column):
    """Ignore blanks: one blank cell makes Pandas store whole numbers as floats."""
    values = column.dropna()
    if values.empty or is_bool_dtype(values) or not is_numeric_dtype(values):
        return False
    return values.is_unique and all(float(value).is_integer() for value in values)


def _looks_like_row_numbers(column):
    """Return whether the column counts up row by row, allowing for blank cells."""
    values = column.dropna()
    if len(values) < 3 or len(values) < len(column) / 2:
        return False
    return (
        _has_unique_whole_numbers(column)
        and values.max() - values.min() < len(column)
    )


def _excluded_role(name, column, identifier_columns):
    """Return the EXCLUSION_REASONS key for a column, or None to keep it."""
    values = column.dropna()
    distinct = values.nunique()
    # A yes/no column such as id_verified cannot tell rows apart.
    if distinct > 2 and (str(name) in identifier_columns or has_identifier_name_hint(name)):
        return "identifier"
    if is_unnamed_column(name) and _has_unique_whole_numbers(column):
        return "row_numbers"
    if distinct <= 1:
        return "constant"
    if is_datetime_column(column, infer_dtype(column, skipna=True)):
        return "date"
    is_text = is_bool_dtype(column) or not is_numeric_dtype(column)
    if is_text and distinct > 20 and distinct / len(values) > 0.5:
        return "free_text"
    return None


def _correct_column_type(name, column):
    """Return the column with the type a person would give it, and what changed.

    One bad cell makes Pandas read a number column as text, and postal codes look
    like numbers although they are labels. Nothing is learned from the data here.
    """
    if is_bool_dtype(column):
        return column, None
    if is_numeric_dtype(column):
        values = column.dropna()
        if is_postal_code_name(name) and all(float(value).is_integer() for value in values):
            text = column.astype(object).map(
                lambda value: np.nan if pd.isna(value) else str(int(value))
            )
            return text.astype(object), "code"
        return column, None
    numbers = read_amounts(column)
    if is_number_column_with_bad_cells(column, numbers):
        return numbers, "messy_number"
    return column, None


def _prepare_features(features):
    """Split columns into numeric and categorical, without filling anything."""
    features = features.copy()
    numeric, categorical = [], []
    for name in features.columns:
        column = features[name]
        if is_numeric_dtype(column) and not is_bool_dtype(column):
            features[name] = column.astype("float64").replace(
                [np.inf, -np.inf], np.nan
            )
            numeric.append(name)
        else:
            text = column.astype(object)
            features[name] = text.map(
                lambda value: np.nan if pd.isna(value) else str(value)
            ).astype(object)
            categorical.append(name)
    return features, numeric, categorical


def _build_pipeline(model, numeric, categorical):
    """Every fill value and encoding is learned inside the pipeline."""
    numeric_steps = Pipeline([
        ("fill", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scale", StandardScaler()),
    ])
    categorical_steps = Pipeline([
        ("fill", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
        ("encode", OneHotEncoder(handle_unknown="ignore")),
    ])
    prepare = ColumnTransformer([
        ("numeric", numeric_steps, numeric),
        ("categorical", categorical_steps, categorical),
    ])
    return Pipeline([("prepare", prepare), ("model", model)])


def _scores(task_type, actual, predicted):
    if task_type == "classification":
        scores = {
            "accuracy": accuracy_score(actual, predicted),
            "balanced_accuracy": balanced_accuracy_score(actual, predicted),
            "f1_macro": f1_score(actual, predicted, average="macro", zero_division=0),
        }
    else:
        scores = {
            "mae": mean_absolute_error(actual, predicted),
            "rmse": mean_squared_error(actual, predicted) ** 0.5,
            "r2": r2_score(actual, predicted),
        }
    return {name: round(float(value), 4) for name, value in scores.items()}


def _choose_task_type(df, target_column, requested):
    """Use the requested task type when the target allows it, else detect it."""
    detected = analyze_target(df, target_column)["task_type"]
    if requested is None or detected == "unusable":
        if detected not in TASK_TYPES:
            raise ValueError(f"Cannot train: the target type is {detected}.")
        return detected
    if requested not in TASK_TYPES:
        raise ValueError(f"task_type must be one of: {', '.join(TASK_TYPES)}.")
    target = df[target_column]
    if requested == "regression" and (
        is_bool_dtype(target) or not is_numeric_dtype(target)
    ):
        raise ValueError("Cannot train: regression needs a target with only numbers.")
    return requested


def _class_labels(target):
    """Return text labels. A blank cell turns 1 into 1.0, so undo that here."""
    if is_numeric_dtype(target) and not is_bool_dtype(target):
        if all(float(value).is_integer() for value in target):
            return target.map(lambda value: str(int(value)))
    return target.astype(str)


def _rarely_repeats_by_chance(column):
    """Return whether a number column has more possible values than rows.

    Ages repeat all the time, but amounts such as 1203.57 hardly ever do. The
    smallest step between two values shows how precise the column is.
    """
    values = np.unique(column.dropna())
    if len(values) < 2:
        return False
    with np.errstate(over="ignore"):
        return (values[-1] - values[0]) / np.diff(values).min() + 1 >= len(column)


def _find_copies(features, target, numeric):
    """Return which rows are later copies of an earlier row, or None if none are.

    A copy in both the training and the test rows makes scores look too good.
    Equal rows are normal when columns have few different values, so rows only
    count as copies if most repeated rows hold a precise number that is found
    nowhere else.
    """
    rows = pd.concat([features, target], axis=1)
    row_keys = pd.util.hash_pandas_object(rows, index=False)
    copies = row_keys.duplicated()
    if copies.mean() < MIN_COPIED_SHARE:
        return None

    repeats = row_keys.map(row_keys.value_counts())
    numbers = [features[name] for name in numeric]
    if is_numeric_dtype(target):
        numbers.append(target)
    found_nowhere_else = pd.Series(False, index=rows.index)
    for column in filter(_rarely_repeats_by_chance, numbers):
        found_nowhere_else |= column.map(column.value_counts()) == repeats
    if found_nowhere_else[repeats > 1].mean() < 0.5:
        return None

    left = target[~copies]
    if len(left) < MIN_LABELLED_ROWS or (
        not is_numeric_dtype(target)
        and left.value_counts().reindex(target.unique(), fill_value=0).min() < MIN_ROWS_PER_CLASS
    ):
        return None
    return copies


def prepare_training_data(
    df: pd.DataFrame,
    target_column: str,
    task_type: str | None = None,
) -> dict:
    """Check the data and choose features. Nothing is filled or fitted here."""
    complex_columns = [
        str(column_name)
        for position, column_name in enumerate(df.columns)
        if is_complex_column(df.iloc[:, position])
    ]
    if complex_columns:
        raise ValueError(
            "Cannot train with complex-valued columns: "
            f"{', '.join(complex_columns)}."
        )
    if df.columns.duplicated().any():
        raise ValueError("Column names must be unique.")
    task_type = _choose_task_type(df, target_column, task_type)

    # A copy, because corrected columns replace the original ones below.
    data = df[df[target_column].notna()].copy()
    if len(data) < MIN_LABELLED_ROWS:
        raise ValueError(
            f"Cannot train: at least {MIN_LABELLED_ROWS} labelled rows are needed."
        )

    if task_type == "classification":
        target = _class_labels(data[target_column])
        if target.value_counts().min() < MIN_ROWS_PER_CLASS:
            raise ValueError(
                f"Cannot train: every class needs at least {MIN_ROWS_PER_CLASS} rows."
            )
    else:
        target = data[target_column].astype("float64")
        if not np.isfinite(target).all():
            raise ValueError("Cannot train: the target contains infinite values.")
        if target.abs().max() > MAX_TARGET_SIZE:
            raise ValueError("Cannot train: the target contains numbers that are too large.")

    identifiers = analyze_dataset_quality(data)["identifier_columns"]
    used, excluded, warnings = [], [], []
    corrected = {"code": [], "messy_number": []}
    for name in data.columns:
        if name == target_column:
            continue
        original = data[name]
        column, correction = _correct_column_type(name, original)
        if correction:
            data[name] = column
        role = _excluded_role(name, data[name], identifiers)
        if role:
            excluded.append({
                "column_name": str(name),
                "role": role,
                "reason": EXCLUSION_REASONS[role],
            })
        else:
            used.append(name)
            if correction:
                corrected[correction].append(name)
            bad_cells = column.isna() & original.notna()
            if bad_cells.any():
                position = np.flatnonzero(df[target_column].notna())[bad_cells.argmax()]
                warnings.append(
                    f"{name}: {int(bad_cells.sum())} cell(s) are not numbers and are treated "
                    f"as blank. The first is in data row {position + 1}."
                )
            if is_numeric_dtype(column) and (infinite := int(np.isinf(column).sum())):
                warnings.append(f"{name}: {infinite} infinite value(s) are treated as blank.")
            # Check every row: leaving out unlabelled rows would create gaps.
            if _looks_like_row_numbers(df[name]):
                warnings.append(
                    f"{name}: looks like row numbers. Remove it if it is not a real measurement."
                )
    if not used:
        raise ValueError("Cannot train: no usable feature columns.")

    features, numeric, categorical = _prepare_features(data[used])
    copies = _find_copies(features, target, numeric)
    if copies is not None:
        features, target = features[~copies], target[~copies]
        warnings.append(
            f"{int(copies.sum())} row(s) are exact copies, so each is used only once. "
            "Copies would make the scores look better than they are."
        )
    elif data.duplicated().any():
        warnings.append("Duplicate rows can make scores look better than they are.")
    # train_test_split rounds the number of test rows up in the same way.
    if math.ceil(len(target) * TEST_SIZE) < 30:
        warnings.append("Fewer than 30 test rows, so scores may change a lot.")
    return {
        "task_type": task_type,
        "data": data,
        "features": features,
        "target": target,
        "numeric": numeric,
        "categorical": categorical,
        "codes": corrected["code"],
        "messy_numbers": corrected["messy_number"],
        "used": used,
        "excluded": excluded,
        "warnings": warnings,
    }


def split_data(prepared: dict):
    """Hold back the same 20% of rows every time."""
    stratify = prepared["task_type"] == "classification"
    return train_test_split(
        prepared["features"],
        prepared["target"],
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED,
        stratify=prepared["target"] if stratify else None,
    )


def train_baseline_model(
    df: pd.DataFrame,
    target_column: str,
    task_type: str | None = None,
) -> dict:
    """Train on 80% of labelled rows and score on the other 20%."""
    prepared = prepare_training_data(df, target_column, task_type)
    task_type, data = prepared["task_type"], prepared["data"]
    numeric, categorical = prepared["numeric"], prepared["categorical"]
    used, excluded = prepared["used"], prepared["excluded"]
    x_train, x_test, y_train, y_test = split_data(prepared)

    if task_type == "classification":
        model_name = "logistic_regression"
        model = LogisticRegression(max_iter=1000)
        dummy = DummyClassifier(strategy="most_frequent")
        main_score = "balanced_accuracy"
    else:
        model_name = "ridge_regression"
        model = Ridge()
        dummy = DummyRegressor(strategy="mean")
        main_score = "r2"

    pipeline = _build_pipeline(model, numeric, categorical)
    pipeline.fit(x_train, y_train)
    metrics = _scores(task_type, y_test, pipeline.predict(x_test))
    dummy.fit(x_train, y_train)
    baseline = _scores(task_type, y_test, dummy.predict(x_test))

    warnings = list(prepared["warnings"])
    if metrics[main_score] <= baseline[main_score]:
        warnings.append("The model is no better than simple guessing.")
    if metrics[main_score] >= 0.999:
        warnings.append("Near-perfect score: check for a column that reveals the answer.")

    return {
        "task_type": task_type,
        "model": model_name,
        "train_rows": len(x_train),
        "test_rows": len(x_test),
        "rows_without_target": int(len(df) - len(data)),
        "features_used": [str(name) for name in used],
        "excluded_columns": excluded,
        "metrics": metrics,
        "simple_guess_metrics": baseline,
        "warnings": warnings,
    }
