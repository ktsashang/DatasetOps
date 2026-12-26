from dataclasses import dataclass
from io import BytesIO
from typing import Protocol

import pandas as pd
from pandas.errors import EmptyDataError, ParserError


MAX_UPLOAD_SIZE = 10 * 1024 * 1024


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
        dataframe = pd.read_csv(BytesIO(contents))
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
