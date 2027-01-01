"""Recognize columns that identify a row instead of describing it."""

import math
import numbers
import re
from typing import Any

IDENTIFIER_TERMS = {"id", "uuid", "guid", "identifier", "identifiers"}
# These words name an identifier (api_token) or a measurement (token_count).
AMBIGUOUS_TERMS = {"key", "serial", "token"}
MEASUREMENT_TERMS = {
    "amount", "average", "avg", "calls", "cost", "count", "hours", "length",
    "mean", "minutes", "percent", "percentage", "price", "rate", "ratio",
    "score", "size", "sum", "total", "usage",
}
NUMBER_WORDS = {"number", "no", "num", "nr"}
PHONE_TERMS = {"phone", "telephone", "cellphone", "mobile", "fax"}
# A name such as has_id or is_member_id asks a yes/no question.
QUESTION_WORDS = {"has", "had", "is", "was"}
POSTAL_CODE_NAME = re.compile(r"(.* )?(zip|zip ?code|post ?code|postal ?code|pin ?code)")
# Listed in full because many ordinary words end in "id": paid, valid, humid.
ENTITIES = (
    r"(account|booking|case|client|customer|cust|device|employee|emp|event"
    r"|invoice|item|loan|member|order|passenger|patient|person|policy|product"
    r"|record|row|session|store|student|supplier|ticket|transaction|txn|user"
    r"|vendor)"
)
# A row number is a position, so its values decide whether it is an identifier.
JOINED_IDENTIFIER = re.compile(ENTITIES + r"(id|uuid|guid)|(?!row)" + ENTITIES + r"(number|num|no)")
NUMBERED_ENTITY = re.compile(r"(?!row)" + ENTITIES + r"|card|cell|contact|passport")


def _name_words(column_name: object) -> list[str]:
    """Split a name such as customerId or customer_id into lowercase words."""
    name = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", str(column_name))
    return re.findall(r"[a-z0-9]+", name.lower())


def has_identifier_name_hint(column_name: object) -> bool:
    """Return whether a column name contains a recognized identifier term."""
    words = _name_words(column_name)
    if not words or words[0] in QUESTION_WORDS:
        return False
    if IDENTIFIER_TERMS.intersection(words):
        return True
    if any(JOINED_IDENTIFIER.fullmatch(word) for word in words):
        return True

    # account_number names one account, but key_account describes a customer. The
    # term must therefore come last, apart from a word such as "number".
    has_number_word = len(words) > 1 and words[-1] in NUMBER_WORDS
    last_word = words[-2] if has_number_word else words[-1]
    if has_number_word and NUMBERED_ENTITY.fullmatch(last_word):
        return True
    return last_word in AMBIGUOUS_TERMS | PHONE_TERMS and not MEASUREMENT_TERMS.intersection(words)


def is_postal_code_name(column_name: object) -> bool:
    """Return whether a column holds postal codes, which are labels, not amounts."""
    return POSTAL_CODE_NAME.fullmatch(" ".join(_name_words(column_name))) is not None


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
