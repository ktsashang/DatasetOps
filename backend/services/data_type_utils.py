"""Helpers for recognizing data types that need special handling."""

import re

import pandas as pd
from pandas.api.types import (
    infer_dtype,
    is_complex_dtype,
    is_datetime64_any_dtype,
)

DATE_TEXT = re.compile(
    r"(\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]\d{4}|\d{1,2}[ -][A-Za-z]{3,9}[ -]\d{4}"
    r"|[A-Za-z]{3,9} \d{1,2},? \d{4}|\d{1,2}:\d{2}(:\d{2})?)"
    r"([ T].*)?"
)


def is_complex_column(series: pd.Series) -> bool:
    """Return whether a column uses or contains complex numbers."""
    return is_complex_dtype(series.dtype) or infer_dtype(
        series,
        skipna=True,
    ) == "complex"


def is_datetime_column(column: pd.Series, inferred_type: str) -> bool:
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
