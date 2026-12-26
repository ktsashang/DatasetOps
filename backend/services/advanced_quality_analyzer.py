"""Independent, statistics-only diagnostics for dataset quality."""

import math
import re
from typing import Any

import numpy as np
import pandas as pd
from pandas.api.types import (
    is_bool_dtype,
    is_numeric_dtype,
    is_string_dtype,
)


NEAR_CONSTANT_THRESHOLD = 0.98
NEAR_CONSTANT_MIN_NON_NULL = 10
HIGH_CARDINALITY_MIN_UNIQUE = 20
HIGH_CARDINALITY_MIN_RATIO = 0.50
MIN_OUTLIER_OBSERVATIONS = 5


def _json_safe(value: Any) -> Any:
    """Convert common Pandas and NumPy scalar values to JSON-safe values."""
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()

    item_method = getattr(value, "item", None)
    if callable(item_method):
        try:
            return _json_safe(item_method())
        except (TypeError, ValueError):
            pass

    if isinstance(value, (str, int, float, bool)):
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return value
    if hasattr(value, "isoformat") and callable(value.isoformat):
        return value.isoformat()
    return str(value)


def _column_name_and_index(
    column_name: object,
    column_index: int,
) -> dict[str, Any]:
    """Create common JSON-safe column identity fields."""
    return {
        "column_name": _json_safe(column_name),
        "column_index": column_index,
    }


def _all_null_columns(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Find columns containing no values, excluding zero-row dataframes."""
    diagnostics = []
    total_rows = len(df)
    if total_rows == 0:
        return diagnostics

    for column_index, column_name in enumerate(df.columns):
        column = df.iloc[:, column_index]
        missing_count = int(column.isna().sum())
        if missing_count == total_rows:
            diagnostics.append({
                **_column_name_and_index(column_name, column_index),
                "missing_count": missing_count,
                "total_rows": total_rows,
            })
    return diagnostics


def _near_constant_columns(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Find columns dominated by one, but not all, non-null values."""
    diagnostics = []
    for column_index, column_name in enumerate(df.columns):
        column = df.iloc[:, column_index].dropna()
        non_null_count = len(column)
        if non_null_count < NEAR_CONSTANT_MIN_NON_NULL:
            continue

        dominant_count = int(column.value_counts().max())
        dominant_ratio = dominant_count / non_null_count
        if NEAR_CONSTANT_THRESHOLD <= dominant_ratio < 1.0:
            diagnostics.append({
                **_column_name_and_index(column_name, column_index),
                "dominant_count": dominant_count,
                "dominant_percentage": round(dominant_ratio * 100, 2),
                "non_null_count": non_null_count,
            })
    return diagnostics


def _is_categorical_column(column: pd.Series) -> bool:
    """Return whether a column has string or Pandas categorical values."""
    dtype = column.dtype
    if isinstance(dtype, pd.CategoricalDtype):
        return True
    if is_bool_dtype(dtype) or is_numeric_dtype(dtype):
        return False
    if is_string_dtype(dtype):
        values = column.dropna()
        return all(isinstance(value, str) for value in values)
    return False


def _high_cardinality_columns(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Find string or categorical columns with many distinct values."""
    diagnostics = []
    for column_index, column_name in enumerate(df.columns):
        column = df.iloc[:, column_index]
        if not _is_categorical_column(column):
            continue

        non_null_count = int(column.notna().sum())
        unique_count = int(column.nunique(dropna=True))
        uniqueness_ratio = (
            unique_count / non_null_count
            if non_null_count
            else 0.0
        )
        if (
            unique_count >= HIGH_CARDINALITY_MIN_UNIQUE
            and uniqueness_ratio >= HIGH_CARDINALITY_MIN_RATIO
        ):
            diagnostics.append({
                **_column_name_and_index(column_name, column_index),
                "unique_count": unique_count,
                "non_null_count": non_null_count,
                "uniqueness_ratio": round(uniqueness_ratio, 4),
            })
    return diagnostics


def _normalize_category(value: str) -> str:
    """Normalize whitespace and case for comparing category spellings."""
    return re.sub(r"\s+", " ", value.strip()).casefold()


def _inconsistent_categories(
    df: pd.DataFrame,
    include_examples: bool = False,
) -> list[dict[str, Any]]:
    """Find normalized category collisions, exposing examples only on request."""
    diagnostics = []
    for column_index, column_name in enumerate(df.columns):
        column = df.iloc[:, column_index]
        if not _is_categorical_column(column):
            continue

        normalized_groups: dict[str, dict[str, int]] = {}
        for value in column.dropna():
            if not isinstance(value, str):
                continue
            normalized = _normalize_category(value)
            variants = normalized_groups.setdefault(normalized, {})
            variants[value] = variants.get(value, 0) + 1

        for normalized_value, variants in normalized_groups.items():
            if len(variants) < 2:
                continue
            diagnostics.append({
                **_column_name_and_index(column_name, column_index),
                "normalized_value": (
                    normalized_value if include_examples else None
                ),
                "variants": list(variants)[:5] if include_examples else [],
                "variant_count": len(variants),
                "affected_rows": sum(variants.values()),
            })
    return diagnostics


def _finite_numeric_values(column: pd.Series) -> list[float]:
    """Return finite numeric values as floats for percentile analysis."""
    finite_values = []
    for value in column.dropna():
        try:
            numeric_value = float(value)
        except (TypeError, ValueError, OverflowError):
            continue
        if math.isfinite(numeric_value):
            finite_values.append(numeric_value)
    return finite_values


def _numeric_outliers(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Find IQR outlier candidates among finite, non-Boolean numbers."""
    diagnostics = []
    for column_index, column_name in enumerate(df.columns):
        column = df.iloc[:, column_index]
        if is_bool_dtype(column.dtype) or not is_numeric_dtype(column.dtype):
            continue

        finite_values = _finite_numeric_values(column)
        analyzed_count = len(finite_values)
        if analyzed_count < MIN_OUTLIER_OBSERVATIONS:
            continue

        values = np.asarray(finite_values, dtype=float)
        q1, q3 = np.percentile(values, [25, 75])
        interquartile_range = q3 - q1
        if interquartile_range == 0:
            continue

        lower_bound = float(q1 - 1.5 * interquartile_range)
        upper_bound = float(q3 + 1.5 * interquartile_range)
        outlier_count = int(
            np.count_nonzero((values < lower_bound) | (values > upper_bound))
        )
        if not outlier_count:
            continue

        diagnostics.append({
            **_column_name_and_index(column_name, column_index),
            "method": "interquartile_range",
            "lower_bound": lower_bound,
            "upper_bound": upper_bound,
            "outlier_count": outlier_count,
            "outlier_percentage": round(
                outlier_count / analyzed_count * 100,
                2,
            ),
            "analyzed_count": analyzed_count,
        })
    return diagnostics


def analyze_advanced_quality(
    df: pd.DataFrame,
    include_examples: bool = False,
) -> dict[str, Any]:
    """
    Run independent advanced quality diagnostics without changing the input.

    Near-constant columns use a 98% dominant-value threshold and require at
    least 10 non-null values. High-cardinality categorical columns require
    at least 20 unique values and a uniqueness ratio of at least 50%. IQR
    outlier candidates require at least five finite numeric observations.
    Inconsistent-category examples are withheld unless include_examples=True,
    because the original category values may contain private information.
    """
    return {
        "all_null_columns": _all_null_columns(df),
        "near_constant_columns": _near_constant_columns(df),
        "high_cardinality_columns": _high_cardinality_columns(df),
        "inconsistent_categories": _inconsistent_categories(
            df,
            include_examples=include_examples,
        ),
        "numeric_outliers": _numeric_outliers(df),
    }
