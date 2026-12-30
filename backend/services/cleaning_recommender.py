"""Recommend reviewable treatments for missing dataset values."""

import re
from numbers import Real
from typing import Any

import pandas as pd
from pandas.api.types import (
    infer_dtype,
    is_bool_dtype,
    is_datetime64_any_dtype,
    is_numeric_dtype,
)

from services.quality_analyzer import (
    _has_identifier_name_hint,
    analyze_dataset_quality,
)
from services.data_type_utils import is_complex_column


DATE_TEXT = re.compile(
    r"(\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]\d{4}|\d{1,2}[ -][A-Za-z]{3,9}[ -]\d{4}"
    r"|[A-Za-z]{3,9} \d{1,2},? \d{4}|\d{1,2}:\d{2}(:\d{2})?)"
    r"([ T].*)?"
)


def _is_datetime_column(column: pd.Series, inferred_type: str) -> bool:
    """Return whether a column contains native datetimes or only date strings."""
    if is_datetime64_any_dtype(column.dtype) or inferred_type in {
        "date",
        "datetime",
    }:
        return True

    if inferred_type not in {"string", "unicode"}:
        return False

    text = column.dropna().astype(str).str.strip()
    if text.empty or not text.map(lambda value: bool(DATE_TEXT.fullmatch(value))).all():
        return False
    parsed = pd.to_datetime(text, errors="coerce", format="mixed", utc=True)
    return bool(parsed.notna().all())


def _recommendation(
    column_name: object,
    column_index: int,
    column: pd.Series,
    total_rows: int,
    missing_count: int,
    column_role: str,
    action: str,
    strategy: str,
    reason: str,
) -> dict[str, Any]:
    """Build a JSON-serializable recommendation without exposing column values."""
    return {
        "column_name": (
            column_name if isinstance(column_name, str) else str(column_name)
        ),
        "column_index": column_index,
        "data_type": str(column.dtype),
        "non_null_count": int(total_rows - missing_count),
        "missing_count": missing_count,
        "missing_percentage": round((missing_count / total_rows) * 100, 2),
        "column_role": column_role,
        "recommended_action": action,
        "recommended_strategy": strategy,
        "reason": reason,
        "requires_human_approval": True,
    }


def _has_reliable_mode(column: pd.Series) -> bool:
    """Check that exactly one observed value is the mode and occurs twice."""
    frequencies = column.value_counts(dropna=True)
    if frequencies.empty:
        return False

    highest_frequency = int(frequencies.iloc[0])
    return highest_frequency >= 2 and int((frequencies == highest_frequency).sum()) == 1


def recommend_missing_value_treatment(
    df: pd.DataFrame,
    target_column: str | None = None,
    high_missing_threshold: float = 0.50,
) -> dict[str, Any]:
    """Return missing-value recommendations without modifying ``df``.

    Recommendations require human approval and never include imputation values
    or perform a cleaning operation.
    """
    if isinstance(high_missing_threshold, bool) or not isinstance(
        high_missing_threshold, Real
    ):
        raise ValueError("high_missing_threshold must be a number greater than 0 and at most 1.")
    if not 0 < high_missing_threshold <= 1.0:
        raise ValueError("high_missing_threshold must be greater than 0 and at most 1.")

    column_names = list(df.columns)
    if target_column is not None:
        target_name_count = column_names.count(target_column)
        if target_name_count == 0:
            raise ValueError(f"Target column {target_column!r} does not exist.")
        if target_name_count > 1:
            raise ValueError(
                f"Target column {target_column!r} is ambiguous because its name is duplicated."
            )

    identifier_columns = analyze_dataset_quality(df)["identifier_columns"]
    total_rows = len(df)
    recommendations: list[dict[str, Any]] = []

    for column_index, column_name in enumerate(column_names):
        column = df.iloc[:, column_index]
        missing_count = int(column.isna().sum())
        if missing_count == 0:
            continue

        column_role = "target" if column_name == target_column else "feature"
        inferred_type = infer_dtype(column, skipna=True)

        if is_complex_column(column):
            action = "review"
            strategy = "specialized_review"
            reason = (
                "Complex-valued columns require specialized handling before "
                "a missing-value treatment can be selected."
            )
        elif column_role == "target":
            action = "review"
            strategy = "review_missing_target"
            reason = (
                "Missing target labels require investigation and should not be "
                "automatically imputed."
            )
        # A quality flag or ID-like name requires review; names catch repeated IDs.
        elif column_name in identifier_columns or _has_identifier_name_hint(
            column_name
        ):
            action = "review"
            strategy = "review_identifier"
            reason = "Identifiers should not be automatically imputed."
        elif missing_count == total_rows:
            action = "review"
            strategy = "manual_review"
            reason = "No observed values are available to estimate a replacement."
        elif missing_count / total_rows >= high_missing_threshold:
            missing_fraction = missing_count / total_rows
            action = "review"
            strategy = "manual_review"
            reason = (
                f"{missing_fraction:.2%} of values are missing, meeting or "
                "exceeding the configured threshold; investigate before "
                "choosing a treatment."
            )
        elif _is_datetime_column(column, inferred_type) or inferred_type.startswith(
            "mixed"
        ):
            action = "review"
            strategy = "specialized_review"
            reason = (
                "Datetime or mixed-type values require specialized handling "
                "before a missing-value treatment can be selected."
            )
        elif is_bool_dtype(column.dtype) or inferred_type == "boolean":
            if _has_reliable_mode(column):
                action = "impute"
                strategy = "mode"
                reason = "The mode is the most frequently occurring observed category."
            else:
                action = "review"
                strategy = "manual_review"
                reason = (
                    "There is insufficient evidence for a reliable mode "
                    "recommendation: the most frequent value is not unique "
                    "or occurs fewer than twice."
                )
        elif is_numeric_dtype(column.dtype) or inferred_type in {
            "complex",
            "decimal",
            "floating",
            "integer",
        }:
            action = "impute"
            strategy = "median"
            reason = (
                "Median imputation is a robust default that is less sensitive "
                "to extreme values."
            )
        elif isinstance(column.dtype, pd.CategoricalDtype) or inferred_type in {
            "bytes",
            "string",
            "unicode",
        }:
            if _has_reliable_mode(column):
                action = "impute"
                strategy = "mode"
                reason = "The mode is the most frequently occurring observed category."
            else:
                action = "review"
                strategy = "manual_review"
                reason = (
                    "There is insufficient evidence for a reliable mode "
                    "recommendation: the most frequent value is not unique "
                    "or occurs fewer than twice."
                )
        else:
            action = "review"
            strategy = "specialized_review"
            reason = (
                "This column type requires specialized handling before a "
                "missing-value treatment can be selected."
            )

        recommendations.append(
            _recommendation(
                column_name=column_name,
                column_index=column_index,
                column=column,
                total_rows=total_rows,
                missing_count=missing_count,
                column_role=column_role,
                action=action,
                strategy=strategy,
                reason=reason,
            )
        )

    return {
        "total_rows": total_rows,
        "total_columns": len(column_names),
        "missing_columns_count": len(recommendations),
        "recommendations": recommendations,
    }
