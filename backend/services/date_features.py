"""Read date columns the same way in training and prediction.

Saved models contain DateParts objects, which Python loads by their import path.
Renaming or moving the class would break those models.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

DATE_PARTS = ("year", "month", "day", "day_of_week")
# Like messy numbers: a few bad cells must not spoil a whole column.
MIN_DATE_SHARE = 0.9
MONTH_NAMES = (
    "january", "february", "march", "april", "may", "june", "july", "august",
    "september", "october", "november", "december",
)
# Any shortened name with at least three letters, such as "jan" or "sept".
MONTH_NUMBERS = {
    name[:length]: number
    for number, name in enumerate(MONTH_NAMES, start=1)
    for length in range(3, len(name) + 1)
}

_YEAR, _MONTH, _DAY = r"(?P<year>\d{4})", r"(?P<month>\d{1,2})", r"(?P<day>\d{1,2})"
_MONTH_NAME = r"(?P<month>[A-Za-z]{3,9})"
# Only the date is used, so a time and a time zone may follow but are not read.
_TIME = (
    r"(?:(?:T| +)\d{1,2}:\d{2}(?::\d{2}(?:\.\d+)?)?"
    r" ?(?:[AaPp][Mm])? ?(?:Z|UTC|GMT)?(?:[+-]\d{2}(?::?\d{2})?)?)?"
)
# The name that is saved with a model -> how users see it, and its pattern.
# day_first stands before month_first, because the first one wins a tie.
DATE_FORMATS = {
    "year_first": ("year-month-day", rf"{_YEAR}[-/]{_MONTH}[-/]{_DAY}"),
    "day_first": ("day/month/year", rf"{_DAY}[-/]{_MONTH}[-/]{_YEAR}"),
    "month_first": ("month/day/year", rf"{_MONTH}[-/]{_DAY}[-/]{_YEAR}"),
    "day_month_name": ("day month year, such as 5 Jan 2026", rf"{_DAY}[ -]{_MONTH_NAME}[ -]{_YEAR}"),
    "month_name_day": ("month day year, such as Jan 5, 2026", rf"{_MONTH_NAME} {_DAY},? {_YEAR}"),
}
OTHER_ORDER = {"day_first": "month_first", "month_first": "day_first"}


def date_format_label(date_format: str) -> str:
    """Return the name of a format as users see it, such as day/month/year."""
    return DATE_FORMATS[date_format][0]


def read_dates(column: pd.Series, date_format: str) -> pd.Series:
    """Read a column in one format. Blank and invalid dates become NaT."""
    # Dates repeat a lot, so each different value is only read once.
    positions, values = pd.factorize(column.astype(object))
    text = pd.Series([str(value).strip() for value in values], dtype="str")
    parts = text.str.extract(rf"^{DATE_FORMATS[date_format][1]}{_TIME}\Z")
    if date_format in ("day_month_name", "month_name_day"):
        parts["month"] = parts["month"].str.lower().map(MONTH_NUMBERS)
    numbers = parts[["year", "month", "day"]].apply(pd.to_numeric)
    # Coerce turns days that do not exist, such as 30 February, into NaT.
    dates = pd.to_datetime(numbers, errors="coerce")
    # Blank cells have position -1, which is not in the index and gives NaT.
    return dates.reindex(positions).set_axis(column.index)


def find_date_format(column: pd.Series) -> str | None:
    """Return the format that reads the most values, or None if it is no date column.

    01/02/2026 fits two orders. The one that reads more values wins, and day
    first wins a tie.
    """
    values = column.dropna()
    if values.empty:
        return None
    counts = {name: read_dates(values, name).notna().sum() for name in DATE_FORMATS}
    best = max(counts, key=counts.get)
    return best if counts[best] >= MIN_DATE_SHARE * len(values) else None


def is_ambiguous_order(column: pd.Series, date_format: str) -> bool:
    """Return whether the other day and month order fits just as well."""
    if date_format not in OTHER_ORDER:
        return False
    chosen = read_dates(column, date_format)
    other = read_dates(column, OTHER_ORDER[date_format])
    both = chosen.notna() & other.notna()
    return bool(chosen.count() == other.count() and (chosen[both] != other[both]).any())


def describe_bad_dates(bad_values: pd.Series, date_format: str) -> tuple[str, str]:
    """Return what is wrong with cells that do not fit the format, and a hint.

    The hint is empty unless some cells fit only the other day and month order.
    """
    problem = f"{len(bad_values)} cell(s) are not valid dates written as {date_format_label(date_format)}"
    hint = ""
    if date_format in OTHER_ORDER:
        other = OTHER_ORDER[date_format]
        fitting = int(read_dates(bad_values, other).notna().sum())
        if fitting:
            hint = (
                f" {fitting} of them would fit {date_format_label(other)}, "
                "so check the order of day and month."
            )
    return problem, hint


class DateParts(TransformerMixin, BaseEstimator):
    """Turn one date column into year, month, day and weekday (Monday is 0).

    The format is chosen before the data is split, so that every fold and every
    prediction reads 01/02/2026 in the same way. Nothing is learned in ``fit``.
    Missing dates become NaN, which a later pipeline step fills.
    """

    def __init__(self, date_format: str):
        self.date_format = date_format

    def fit(self, X: pd.DataFrame, y=None) -> "DateParts":
        """Only remember the number of columns, as scikit-learn expects."""
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """Return one row of four numbers per date."""
        dates = read_dates(X.iloc[:, 0], self.date_format).dt
        return np.column_stack(
            [getattr(dates, part).to_numpy(dtype="float64", na_value=np.nan) for part in DATE_PARTS]
        )
