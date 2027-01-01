import asyncio
import csv
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from io import BytesIO, TextIOWrapper
from itertools import islice
from typing import Protocol

import pandas as pd
from pandas.api.types import infer_dtype
from pandas.errors import EmptyDataError, ParserError

from services.data_type_utils import (
    DELIMITER_KEY,
    MAX_EXACT_DIGITS,
    is_datetime_column,
    is_long_code_column,
)


MAX_UPLOAD_SIZE = 10 * 1024 * 1024
# The words Pandas reads as blank by default.
STR_NA_VALUES = {
    "", "#N/A", "#N/A N/A", "#NA", "-1.#IND", "-1.#QNAN", "-NaN", "-nan",
    "1.#IND", "1.#QNAN", "<NA>", "N/A", "NA", "NULL", "NaN", "None", "n/a",
    "nan", "null",
}
LONG_DIGITS = re.compile(rb"\d{%d}" % (MAX_EXACT_DIGITS + 1))
SEARCH_BLOCK = 64 * 1024
# The first delimiter that fits is used, so an unclear file is read with commas.
DELIMITERS = (",", ";", "\t")
DELIMITER_SAMPLE_ROWS = 100


class AsyncReadableUpload(Protocol):
    """Minimal async upload interface required by the CSV service."""

    filename: str | None

    async def read(self, size: int = -1) -> bytes:
        """Read up to `size` bytes from the upload."""
        ...


class CSVServiceError(ValueError):
    """Base exception for failures while loading an uploaded CSV."""


class UnsupportedCSVFileError(CSVServiceError):
    """Raised when an upload does not have a CSV filename."""


class CSVFileTooLargeError(CSVServiceError):
    """Raised when an upload exceeds the configured size limit."""


class EmptyCSVFileError(CSVServiceError):
    """Raised when an upload contains no bytes."""


class CSVEncodingError(CSVServiceError):
    """Raised when CSV bytes cannot be decoded as UTF-8."""


class MalformedCSVError(CSVServiceError):
    """Raised when Pandas cannot parse the uploaded CSV."""


class NoUsableCSVDataError(CSVServiceError):
    """Raised when a CSV has no rows or no columns."""


@dataclass(frozen=True)
class ParsedCSVUpload:
    """Parsed CSV upload data needed by API endpoints.

    ``original`` holds the same rows as text. It is only read on request.
    """

    dataframe: pd.DataFrame
    filename: str
    file_size_bytes: int
    original: pd.DataFrame | None = None


def validate_csv_filename(filename: str | None) -> str:
    """Validate and return a CSV filename."""
    if not filename or not filename.lower().endswith(".csv"):
        raise UnsupportedCSVFileError("Only CSV files are supported.")
    return filename


def _rows_with_text(lines: Iterable[str], delimiter: str) -> Iterator[list[str]]:
    """Split lines into cells, respecting quotes and skipping blank lines."""
    rows = csv.reader(lines, delimiter=delimiter)
    return (row for row in rows if len(row) > 1 or "".join(row).strip())


def _detect_delimiter(contents: bytes) -> str:
    """Return the first delimiter that splits the header and every sampled row.

    A comma is returned when nothing fits. That keeps files with one column, whose
    text may contain semicolons, in one column.
    """
    for delimiter in DELIMITERS:
        with TextIOWrapper(BytesIO(contents), encoding="utf-8-sig", newline="") as text:
            try:
                sample = list(islice(_rows_with_text(text, delimiter), DELIMITER_SAMPLE_ROWS + 1))
            except csv.Error:
                continue
        if sample and all(len(row) > 1 for row in sample):
            return delimiter
    return ","


def _count_extra_cells(contents: bytes, delimiter: str) -> int:
    """Count how many more cells the first data row has than the header."""
    with TextIOWrapper(BytesIO(contents), encoding="utf-8-sig", newline="") as text:
        rows = _rows_with_text(text, delimiter)
        try:
            header, first_row = next(rows, []), next(rows, [])
        except csv.Error:
            return 0
    return max(len(first_row) - len(header), 0)


def _read_table(contents: bytes, **options) -> pd.DataFrame:
    """Parse CSV bytes without letting extra delimiters shift the columns.

    When rows have more cells than the header, Pandas uses the first columns as
    row labels, which puts every value under the wrong name.

    The detected delimiter is kept in ``attrs``, because it decides what a comma in
    a number means.
    """
    delimiter = _detect_delimiter(contents)
    # By default Pandas guesses types in chunks, so a large file could hold both
    # "007" and 7 for the same code.
    options = {"low_memory": False, "sep": delimiter, **options}
    df = pd.read_csv(BytesIO(contents), **options)
    df.attrs[DELIMITER_KEY] = delimiter
    if df.empty or not _count_extra_cells(contents, delimiter):
        return df

    column_count = len(df.columns)
    all_cells = df.reset_index(allow_duplicates=True)
    if all_cells.iloc[:, column_count:].notna().any(axis=None):
        raise MalformedCSVError(
            "Some rows have more values than the header has column names."
        )
    # Only the blank extra cells checked above are left out here.
    df = pd.read_csv(
        BytesIO(contents),
        index_col=False,
        usecols=range(column_count),
        **options,
    )
    df.attrs[DELIMITER_KEY] = delimiter
    return df


def _has_long_digits(contents: bytes) -> bool:
    """Search block by block: one search of a large file would block other requests."""
    return any(
        # Blocks overlap, so digits that cross a boundary are still found.
        LONG_DIGITS.search(contents, start, start + SEARCH_BLOCK + MAX_EXACT_DIGITS)
        for start in range(0, len(contents), SEARCH_BLOCK)
    )


def _parse_csv(contents: bytes, as_text: bool = False) -> pd.DataFrame:
    """Parse CSV bytes, keeping text that Pandas would change.

    Pandas reads "None" as blank. That is right in number, true/false and date
    columns, but in a text column it can be a real answer (plan = None).
    Pandas also reads long codes as numbers, which loses zeros and digits.

    With as_text, every cell keeps its original spelling and only blanks are
    converted. The caller then decides the type of each column.
    """
    keep_none = {"keep_default_na": False, "na_values": STR_NA_VALUES - {"None"}}
    if as_text:
        return _read_table(contents, dtype=str, **keep_none)

    df = _read_table(contents)
    if df.empty or not (b"None" in contents or _has_long_digits(contents)):
        return df

    literal = _parse_csv(contents, as_text=True)
    for position in range(len(df.columns)):
        column = df.iloc[:, position]
        kind = infer_dtype(column, skipna=True)
        original = literal.iloc[:, position]
        without_none = original.mask(original == "None")
        if is_long_code_column(column, without_none):
            df.isetitem(position, without_none)
        elif kind == "string" and not is_datetime_column(column, kind):
            df.isetitem(position, original)
    return df


async def receive_csv_upload(upload: AsyncReadableUpload) -> tuple[str, bytes]:
    """Return the filename and bytes of an upload, without parsing them."""
    filename = validate_csv_filename(upload.filename)
    contents = await upload.read(MAX_UPLOAD_SIZE + 1)

    if len(contents) > MAX_UPLOAD_SIZE:
        raise CSVFileTooLargeError("File exceeds the 10 MB upload limit.")

    if not contents:
        raise EmptyCSVFileError("The uploaded file is empty.")
    return filename, contents


def parse_csv_contents(
    contents: bytes,
    filename: str,
    as_text: bool = False,
    keep_original: bool = False,
) -> ParsedCSVUpload:
    """Validate and parse CSV bytes, either just uploaded or saved earlier.

    Use as_text when the column types are not needed, or already known, as in
    prediction. Use keep_original to get both versions, so that a changed file
    can be written without changing how the other cells were spelled.
    """
    try:
        dataframe = _parse_csv(contents, as_text)
        original = _parse_csv(contents, as_text=True) if keep_original else None
    except CSVServiceError:
        raise
    except UnicodeDecodeError as error:
        raise CSVEncodingError(
            "Unable to decode CSV. Please upload a UTF-8 encoded file."
        ) from error
    except (EmptyDataError, ParserError, ValueError) as error:
        raise MalformedCSVError("Invalid or unreadable CSV file.") from error

    if dataframe.empty or len(dataframe.columns) == 0:
        raise NoUsableCSVDataError(
            "The CSV contains no data rows or columns."
        )

    return ParsedCSVUpload(
        dataframe=dataframe,
        filename=filename,
        file_size_bytes=len(contents),
        original=original,
    )


async def read_csv_upload(
    upload: AsyncReadableUpload,
    as_text: bool = False,
    keep_original: bool = False,
) -> ParsedCSVUpload:
    """
    Read, validate, and parse an uploaded CSV.

    HTTP-specific status codes and FastAPI response details are handled by the
    calling endpoint. Domain-specific CSVServiceError subclasses describe
    failures that do not depend on HTTP or FastAPI. See parse_csv_contents for
    the options.
    """
    filename, contents = await receive_csv_upload(upload)
    # Parsing runs in a thread so other requests are not held up.
    return await asyncio.to_thread(
        parse_csv_contents, contents, filename, as_text, keep_original
    )
