"""Recognize columns that identify a row instead of describing it."""

import math
import numbers
import re
from typing import Any

IDENTIFIER_TERMS = {"id", "uuid", "guid", "identifier", "identifiers"}
# These words name an identifier (api_token) or a measurement (token_count).
AMBIGUOUS_TERMS = {"key", "serial", "token"}
MEASUREMENT_TERMS = {
    "average", "avg", "count", "length", "mean", "percent", "percentage",
    "rate", "ratio", "score", "size", "sum", "total",
}
# Listed in full because many ordinary words end in "id": paid, valid, humid.
JOINED_IDENTIFIER = re.compile(
    r"(account|booking|case|client|customer|cust|device|employee|emp|event"
    r"|invoice|item|loan|member|order|passenger|patient|person|policy|product"
    r"|record|row|session|store|student|supplier|ticket|transaction|txn|user"
    r"|vendor)(id|uuid|guid)"
)


def has_identifier_name_hint(column_name: object) -> bool:
    """Return whether a column name contains a recognized identifier term."""
    name = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", str(column_name))
    name_tokens = set(re.findall(r"[a-z0-9]+", name.lower()))
    if name_tokens & IDENTIFIER_TERMS:
        return True
    if any(JOINED_IDENTIFIER.fullmatch(token) for token in name_tokens):
        return True
    return bool(name_tokens & AMBIGUOUS_TERMS) and not name_tokens & MEASUREMENT_TERMS


def is_unnamed_column(column_name: object) -> bool:
    """Return whether Pandas invented this name because the header was blank."""
    return re.fullmatch(r"Unnamed: \d+(\.\d+)*", str(column_name)) is not None


def is_consecutive_integers(values: list[Any]) -> bool:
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
