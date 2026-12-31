import asyncio
import csv
from dataclasses import dataclass
from io import BytesIO, TextIOWrapper
from typing import Protocol

import pandas as pd
from pandas.api.types import infer_dtype
from pandas.errors import EmptyDataError, ParserError

from services.data_type_utils import is_datetime_column


MAX_UPLOAD_SIZE = 10 * 1024 * 1024
# The words Pandas reads as blank by default.
STR_NA_VALUES = {
    "", "#N/A", "#N/A N/A", "#NA", "-1.#IND", "-1.#QNAN", "-NaN", "-nan",
    "1.#IND", "1.#QNAN", "<NA>", "N/A", "NA", "NULL", "NaN", "None", "n/a",
    "nan", "null",
}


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
    """Parsed CSV upload data needed by API endpoints."""

    dataframe: pd.DataFrame
    filename: str
    file_size_bytes: int


def validate_csv_filename(filename: str | None) -> str:
    """Validate and return a CSV filename."""
    if not filename or not filename.lower().endswith(".csv"):
        raise UnsupportedCSVFileError("Only CSV files are supported.")
    return filename


def _count_extra_cells(contents: bytes) -> int:
    """Count how many more cells the first data row has than the header."""
    with TextIOWrapper(BytesIO(contents), encoding="utf-8-sig", newline="") as text:
        rows = (row for row in csv.reader(text) if len(row) > 1 or "".join(row).strip())
        try:
            header, first_row = next(rows, []), next(rows, [])
        except csv.Error:
            return 0
    return max(len(first_row) - len(header), 0)


def _read_table(contents: bytes, **options) -> pd.DataFrame:
    """Parse CSV bytes without letting extra commas shift the columns.

    When rows have more cells than the header, Pandas uses the first columns as
    row labels, which puts every value under the wrong name.
    """
    df = pd.read_csv(BytesIO(contents), **options)
    if df.empty or not _count_extra_cells(contents):
        return df

    column_count = len(df.columns)
    all_cells = df.reset_index(allow_duplicates=True)
    if all_cells.iloc[:, column_count:].notna().any(axis=None):
        raise MalformedCSVError(
            "Some rows have more values than the header has column names."
        )
    # Only the blank extra cells checked above are left out here.
    return pd.read_csv(
        BytesIO(contents),
        index_col=False,
        usecols=range(column_count),
        **options,
    )


def _parse_csv(contents: bytes) -> pd.DataFrame:
    """Parse CSV bytes, keeping the word "None" when it is a category.

    Pandas reads "None" as blank. That is right in number, true/false and date
    columns, but in a text column it can be a real answer (plan = None).
    """
    df = _read_table(contents)
    if df.empty or b"None" not in contents:
        return df

    blank_words = STR_NA_VALUES - {"None"}
    literal = _read_table(contents, keep_default_na=False, na_values=blank_words)
    for position in range(len(df.columns)):
        column = df.iloc[:, position]
        kind = infer_dtype(column, skipna=True)
        if kind == "string" and not is_datetime_column(column, kind):
            df.isetitem(position, literal.iloc[:, position])
    return df


async def read_csv_upload(upload: AsyncReadableUpload) -> ParsedCSVUpload:
    """
    Read, validate, and parse an uploaded CSV.

    HTTP-specific status codes and FastAPI response details are handled by the
    calling endpoint. Domain-specific CSVServiceError subclasses describe
    failures that do not depend on HTTP or FastAPI.
    """
    filename = validate_csv_filename(upload.filename)
    contents = await upload.read(MAX_UPLOAD_SIZE + 1)

    if len(contents) > MAX_UPLOAD_SIZE:
        raise CSVFileTooLargeError("File exceeds the 10 MB upload limit.")

    if not contents:
        raise EmptyCSVFileError("The uploaded file is empty.")

    try:
        # Parsing runs in a thread so other requests are not held up.
        dataframe = await asyncio.to_thread(_parse_csv, contents)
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
    )
