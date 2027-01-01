"""Infer a machine-learning task type from a target column."""

import pandas as pd
from pandas.api.types import (
    infer_dtype,
    is_bool_dtype,
    is_datetime64_any_dtype,
    is_complex_dtype,
    is_integer_dtype,
    is_numeric_dtype,
    is_object_dtype,
    is_string_dtype,
)

from services.data_type_utils import is_complex_column, is_datetime_column
from services.errors import UserInputError


def analyze_target(
    df: pd.DataFrame,
    target_column: str,
) -> dict[str, str | int | float | list[str] | None]:
    """Analyze target suitability without exposing target values."""
    matching_columns = [
        position
        for position, column_name in enumerate(df.columns)
        if column_name == target_column
    ]
    if not matching_columns:
        raise UserInputError(f"Target column {target_column!r} does not exist.")
    if len(matching_columns) > 1:
        raise UserInputError(f"Target column {target_column!r} is ambiguous.")

    target = df.iloc[:, matching_columns[0]]
    labelled_target = target.dropna()
    total_rows = len(df)
    missing_target_count = int(target.isna().sum())
    unique_count = int(labelled_target.nunique())

    kind = infer_dtype(target, skipna=True)
    complex_target = is_complex_column(target)
    datetime_categorical_target = isinstance(
        target.dtype, pd.CategoricalDtype
    ) and (
        is_datetime64_any_dtype(target.cat.categories.dtype)
        or infer_dtype(target.cat.categories, skipna=True) in {"date", "datetime"}
    )

    if complex_target:
        task_type = "unclear"
    elif datetime_categorical_target:
        task_type = "unclear"
    elif unique_count < 2:
        task_type = "unusable"
    elif isinstance(target.dtype, pd.CategoricalDtype):
        task_type = "classification"
    elif is_bool_dtype(target.dtype) or kind == "boolean":
        task_type = "classification"
    elif is_datetime_column(target, kind):
        task_type = "unclear"
    elif is_numeric_dtype(target.dtype):
        whole_number_target = is_integer_dtype(target.dtype) or (
            not is_complex_dtype(target.dtype)
            and all(float(value).is_integer() for value in labelled_target)
        )
        task_type = (
            "classification"
            if whole_number_target and unique_count <= 10
            else "regression"
        )
    elif pd.to_numeric(labelled_target, errors="coerce").notna().mean() > 0.5:
        task_type = "unclear"
    elif is_string_dtype(target.dtype) or is_object_dtype(target.dtype):
        high_cardinality_text = (
            unique_count > 20
            and unique_count / len(labelled_target) > 0.5
        )
        task_type = "unclear" if high_cardinality_text else "classification"
    else:
        task_type = "unclear"

    smallest_class_percentage: float | None = None
    if task_type == "classification":
        class_counts = labelled_target.value_counts()
        class_counts = class_counts[class_counts > 0]
        smallest_class_percentage = round(
            float(class_counts.min() / len(labelled_target) * 100),
            2,
        )

    warnings: list[str] = []
    if complex_target:
        warnings.append("Complex-valued targets are unsupported.")
    if missing_target_count:
        warnings.append("Target contains missing values.")
    if task_type == "unusable":
        warnings.append("Target has fewer than two distinct values and is unusable.")
    if (
        smallest_class_percentage is not None
        and smallest_class_percentage < 20
    ):
        warnings.append("The smallest class represents less than 20% of labelled rows.")
    if len(labelled_target) < 50:
        warnings.append("Target has fewer than 50 labelled rows.")

    return {
        "task_type": task_type,
        "total_rows": total_rows,
        "missing_target_count": missing_target_count,
        "unique_count": unique_count,
        "smallest_class_percentage": smallest_class_percentage,
        "warnings": warnings,
    }
