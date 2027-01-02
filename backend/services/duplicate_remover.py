"""Cut duplicate rows out of a CSV file without rewriting any other byte."""

import csv
from io import BytesIO, TextIOWrapper

from services.csv_service import parse_csv_contents
from services.data_type_utils import DELIMITER_KEY
from services.duplicate_handler import find_duplicate_rows, remove_duplicate_rows
from services.errors import UserInputError

BYTE_ORDER_MARK = b"\xef\xbb\xbf"
REFUSED = (
    "The duplicate rows cannot be removed from this file without changing something else. "
    "Please reject that action."
)


def _cut_rows(contents: bytes, delimiter: str, numbers: set[int]) -> tuple[bytes, int]:
    """Leave out the data rows with these numbers, counted from 1.

    Returns the new bytes and how many data rows the original has. A row can span
    several lines if a cell contains line breaks.
    """
    with TextIOWrapper(BytesIO(contents), encoding="utf-8", newline="") as text:
        lines = list(text)
    reader = csv.reader(lines, delimiter=delimiter)
    kept, begin, number = [], 0, -1  # the header is row 0
    for cells in reader:
        row, begin = "".join(lines[begin:reader.line_num]), reader.line_num
        is_blank_line = len(cells) <= 1 and not row.strip()
        number += not is_blank_line
        if is_blank_line or number not in numbers:
            kept.append(row)
    return "".join(kept).encode(), number


def remove_duplicate_lines(contents: bytes) -> tuple[bytes, int]:
    """Return the file without later copies of a row, and how many were removed.

    The result is read again and compared. If the delimiter, the header or any other
    cell would be read differently, UserInputError is raised instead.
    """
    before = parse_csv_contents(contents, "d.csv", as_text=True).dataframe
    numbers = set(find_duplicate_rows(before)["duplicate_row_numbers"])
    if not numbers:
        return contents, 0

    # Otherwise the mark would be part of the first cell and hide its quotes.
    mark = BYTE_ORDER_MARK if contents.startswith(BYTE_ORDER_MARK) else b""
    try:
        result, row_count = _cut_rows(
            contents.removeprefix(mark), before.attrs[DELIMITER_KEY], numbers
        )
        result = mark + result
        after = parse_csv_contents(result, "d.csv", as_text=True).dataframe
    except (csv.Error, ValueError):
        raise UserInputError(REFUSED) from None
    expected, removed = remove_duplicate_rows(before, approved=True)
    if (
        row_count != len(before)
        or after.attrs[DELIMITER_KEY] != before.attrs[DELIMITER_KEY]
        or not after.equals(expected.reset_index(drop=True))
    ):
        raise UserInputError(REFUSED)
    return result, removed
