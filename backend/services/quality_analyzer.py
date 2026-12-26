from typing import Any

import pandas as pd
from pandas.api.types import (
    is_bool_dtype,
    is_numeric_dtype,
    is_object_dtype,
    is_string_dtype,
)
from services.identifier_utils import has_identifier_name_hint


def _has_identifier_name_hint(column_name: object) -> bool:
    """Retain the existing private helper as a compatibility wrapper."""
    return has_identifier_name_hint(column_name)


def _is_likely_identifier(column_name: object, column: pd.Series) -> bool:
    """Require both an identifier-like name and high non-null uniqueness."""
    if not _has_identifier_name_hint(column_name):
        return False

    non_null_count = int(column.notna().sum())
    if non_null_count < 2:
        return False

    uniqueness_ratio = column.nunique(dropna=True) / non_null_count
    return uniqueness_ratio >= 0.9


def analyze_dataset_quality(df: pd.DataFrame) -> dict[str, Any]:
    """
    Summarize basic structural and missing-value quality for a dataset.

    Numerical columns use Pandas numeric dtypes. Categorical columns use
    boolean, object, string, or Pandas categorical dtypes; datetime columns
    are not classified as either. Missing percentages are based on total rows
    and are zero when the DataFrame has no rows. A constant column has exactly
    one distinct non-null value. A column is considered a likely identifier
    only when its name contains an identifier hint and at least 90% of its
    non-null values are distinct; at least two non-null values are required.
    """
    total_rows = len(df)
    column_missing_values = []
    numerical_columns = []
    categorical_columns = []
    constant_columns = []
    identifier_columns = []

    for position, column_name in enumerate(df.columns):
        column = df.iloc[:, position]
        missing_count = int(column.isna().sum())
        missing_percentage = (
            round((missing_count / total_rows) * 100, 2)
            if total_rows
            else 0.0
        )

        column_missing_values.append({
            "column_name": column_name,
            "count": missing_count,
            "percentage": missing_percentage,
        })

        dtype = column.dtype
        if is_numeric_dtype(dtype):
            numerical_columns.append(column_name)
        elif (
            is_bool_dtype(dtype)
            or is_object_dtype(dtype)
            or is_string_dtype(dtype)
            or isinstance(dtype, pd.CategoricalDtype)
        ):
            categorical_columns.append(column_name)

        if column.nunique(dropna=True) == 1:
            constant_columns.append(column_name)

        if _is_likely_identifier(column_name, column):
            identifier_columns.append(column_name)

    return {
        "total_rows": total_rows,
        "total_columns": len(df.columns),
        "total_missing_values": int(df.isna().sum().sum()),
        "missing_values_by_column": column_missing_values,
        "duplicate_rows": int(df.duplicated().sum()),
        "numerical_columns": numerical_columns,
        "categorical_columns": categorical_columns,
        "constant_columns": constant_columns,
        "identifier_columns": identifier_columns,
    }
