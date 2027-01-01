"""Helpers for recognizing data types that need special handling."""

import re

import pandas as pd
from pandas.api.types import (
    infer_dtype,
    is_bool_dtype,
    is_complex_dtype,
    is_datetime64_any_dtype,
    is_numeric_dtype,
    is_object_dtype,
)

DATE_TEXT = re.compile(
    r"(\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]\d{4}|\d{1,2}[ -][A-Za-z]{3,9}[ -]\d{4}"
    r"|[A-Za-z]{3,9} \d{1,2},? \d{4}|\d{1,2}:\d{2}(:\d{2})?)"
    r"([ T].*)?"
)

# Models use decimals that are exact to 15 digits, so longer codes get rounded.
MAX_EXACT_DIGITS = 15
WHOLE_NUMBER_TEXT = r"\s*[+-]?\d+\s*"

# Commas must sit where thousands (1,200) or lakhs (12,34,567) put them. Anything
# else, such as 1,20, could mean two different numbers.
AMOUNT_TEXT = re.compile(
    r"\s*(?P<sign>[+-]?)\s*[$€£₹]?\s*"
    r"(?P<whole>\d{1,3}(,\d{3})+|\d{1,2}(,\d{2})+,\d{3}|\d+)(?P<decimals>\.\d+)?\s*"
)
MIN_NUMBER_SHARE = 0.9
MIN_DISTINCT_NUMBERS = 20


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


def is_long_code_column(column: pd.Series, original: pd.Series) -> bool:
    """Return whether reading a column as numbers would damage long codes.

    ``column`` is what Pandas inferred and ``original`` is the same column as
    text, with blanks as NaN. Decimals, negative numbers and columns that only
    contain some long whole numbers are measurements, so they stay numbers.
    """
    kind = infer_dtype(column, skipna=True)
    if kind == "string":
        # Pandas gives up on 20-digit numbers when a cell is blank.
        return is_whole_number_text(original)
    if is_object_dtype(column.dtype):
        # Too long for a 64-bit number: Pandas keeps Python integers instead.
        return kind == "integer"
    if is_bool_dtype(column.dtype) or not is_numeric_dtype(column.dtype):
        return False

    codes = original.dropna().str.strip()
    if codes.empty or not codes.str.fullmatch(r"\d+").all():
        return False
    is_long = codes.str.len() > MAX_EXACT_DIGITS
    # Measurements are never written with leading zeros.
    return bool(is_long.all() or (is_long & codes.str.startswith("0")).any())


def read_amounts(column: pd.Series) -> pd.Series:
    """Read text such as "$1,200" as numbers. Everything unclear becomes NaN."""
    def without_symbols(value):
        match = AMOUNT_TEXT.fullmatch(value) if isinstance(value, str) else None
        if match is None:
            return value
        return match["sign"] + match["whole"].replace(",", "") + (match["decimals"] or "")

    values = column.astype(object).map(without_symbols)
    return pd.to_numeric(values, errors="coerce").astype("float64")


def is_number_column_with_bad_cells(column: pd.Series, numbers: pd.Series) -> bool:
    """Return whether a text column is really numbers, apart from a few cells.

    ``numbers`` is the column after read_amounts. Columns with few different
    values work well as categories, and codes such as 007 must stay text.
    """
    values = column.dropna().astype(str).str.strip()
    return bool(
        len(values)
        and numbers.notna().sum() >= MIN_NUMBER_SHARE * len(values)
        and numbers.nunique() > MIN_DISTINCT_NUMBERS
        and not values.str.fullmatch(r"0\d+|\d{%d,}" % (MAX_EXACT_DIGITS + 1)).any()
    )


def is_whole_number_text(column: pd.Series) -> bool:
    """Return whether every value is a whole number, such as a long code."""
    values = column.dropna().astype(str)
    return not values.empty and bool(values.str.fullmatch(WHOLE_NUMBER_TEXT).all())
