import math
import numbers
import re
from datetime import date, datetime
from typing import Any

import pandas as pd

from services.identifier_utils import has_identifier_name_hint


_UUID_PATTERN = re.compile(
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"
    r"[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)
_CODE_PATTERN = re.compile(r"^([A-Za-z]+)([-_]?)(\d+)$")


def _json_safe(value: Any) -> Any:
    """Convert common Pandas and Python values into JSON-serializable values."""
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, (datetime, date, pd.Timestamp)):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]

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


def _uuid_pattern_detected(values: list[Any]) -> bool:
    """Check for at least three non-null standard UUID-formatted strings."""
    return (
        len(values) >= 3
        and all(
            isinstance(value, str)
            and _UUID_PATTERN.fullmatch(value) is not None
            for value in values
        )
    )


def _code_pattern_detected(values: list[Any]) -> bool:
    """Check for a consistent alphabetic-prefix and numeric-suffix pattern."""
    if len(values) < 3 or not all(isinstance(value, str) for value in values):
        return False

    matches = [_CODE_PATTERN.fullmatch(value) for value in values]
    if any(match is None for match in matches):
        return False

    parsed = [(match.group(1).lower(), match.group(2), int(match.group(3)))
              for match in matches if match is not None]
    prefixes_and_separators = {(prefix, separator) for prefix, separator, _ in parsed}
    suffixes = [suffix for _, _, suffix in parsed]

    return (
        len(prefixes_and_separators) == 1
        and len(set(suffixes)) == len(suffixes)
    )


def _sequential_integer_pattern_detected(values: list[Any]) -> bool:
    """Check for three or more consecutive unique integers in any row order."""
    if len(values) < 3 or any(
        isinstance(value, bool) or not isinstance(value, numbers.Real)
        for value in values
    ):
        return False

    integers: list[int] = []
    for value in values:
        if isinstance(value, numbers.Integral):
            integers.append(int(value))
            continue

        numeric_value = float(value)
        try:
            numeric_value = float(value)
        except (OverflowError, TypeError, ValueError):
            return False

        if not math.isfinite(numeric_value) or not numeric_value.is_integer():
            return False

        integers.append(int(numeric_value))

    if len(set(integers)) != len(integers):
        return False

    sorted_integers = sorted(integers)
    return all(
        current == previous + 1
        for previous, current in zip(sorted_integers, sorted_integers[1:])
    )


def _identifier_assessment(
    column_name: object,
    values: list[Any],
    unique_count: int,
) -> dict[str, Any]:
    """Combine column-name and value-pattern evidence into a review result."""
    non_null_count = len(values)
    reasons: list[str] = []

    if non_null_count == 0:
        return {
            "status": "not_enough_evidence",
            "reasons": ["The column has no non-null values to assess."],
            "needs_human_review": False,
        }

    has_name_hint = has_identifier_name_hint(column_name)
    uniqueness_ratio = unique_count / non_null_count
    highly_unique = non_null_count >= 2 and uniqueness_ratio >= 0.90
    has_uuid_pattern = _uuid_pattern_detected(values)
    has_code_pattern = _code_pattern_detected(values)
    has_sequential_pattern = _sequential_integer_pattern_detected(values)

    if has_name_hint:
        reasons.append("The column name contains an identifier-related term.")
    if non_null_count == 1:
        reasons.append(
            "Only one non-null value is available; value-pattern evidence "
            "requires at least three."
        )
    if highly_unique:
        reasons.append(
            f"{uniqueness_ratio:.0%} of non-null values are unique "
            "(the high-uniqueness threshold is 90%)."
        )
    if has_uuid_pattern:
        reasons.append(
            "At least three non-null values match the standard UUID format."
        )
    if has_code_pattern:
        reasons.append(
            "Values follow a consistent alphabetic-prefix/numeric-suffix "
            "code pattern."
        )
    if has_sequential_pattern:
        reasons.append(
            "Values are consecutive integers; this may represent row order, "
            "years, or a legitimate measurement, so human review is needed."
        )

    if highly_unique and (has_name_hint or has_uuid_pattern):
        status = "likely"
    elif (
        has_name_hint
        or has_uuid_pattern
        or (
            highly_unique
            and (has_code_pattern or has_sequential_pattern)
        )
    ):
        status = "possible"
    else:
        status = "not_enough_evidence"
        if highly_unique:
            reasons.append(
                "High uniqueness alone is insufficient to identify a column."
            )
        else:
            reasons.append(
                "No combination of identifier hints and value patterns "
                "provides enough evidence."
            )

    return {
        "status": status,
        "reasons": reasons,
        "needs_human_review": status in {"likely", "possible"},
    }


def profile_columns(
    df: pd.DataFrame,
    include_samples: bool = False,
) -> list[dict[str, Any]]:
    """
    Return per-column statistics and a conservative identifier assessment.

    Sample values are omitted by default. When enabled, up to three
    non-null values are returned; these samples can contain private or
    otherwise sensitive information. The input DataFrame is never modified.
    Duplicate column names are handled positionally.
    """
    profiles: list[dict[str, Any]] = []
    total_rows = len(df)

    for position, column_name in enumerate(df.columns):
        column = df.iloc[:, position]
        non_null_values = column.dropna().tolist()
        non_null_count = len(non_null_values)
        missing_count = total_rows - non_null_count
        unique_count = int(column.nunique(dropna=True))
        uniqueness_ratio = (
            unique_count / non_null_count
            if non_null_count
            else 0.0
        )

        profiles.append({
            "column_name": _json_safe(column_name),
            "data_type": str(column.dtype),
            "non_null_count": non_null_count,
            "missing_count": missing_count,
            "missing_percentage": (
                round(missing_count / total_rows * 100, 2)
                if total_rows
                else 0.0
            ),
            "unique_count": unique_count,
            "uniqueness_ratio": round(uniqueness_ratio, 4),
            "sample_values": (
                [_json_safe(value) for value in non_null_values[:3]]
                if include_samples
                else []
            ),
            "identifier": _identifier_assessment(
                column_name,
                non_null_values,
                unique_count,
            ),
        })

    return profiles
