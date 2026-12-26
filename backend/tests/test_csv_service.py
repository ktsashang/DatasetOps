import asyncio

import pandas as pd
import pytest

from services.csv_service import (
    MAX_UPLOAD_SIZE,
    CSVEncodingError,
    CSVFileTooLargeError,
    EmptyCSVFileError,
    NoUsableCSVDataError,
    UnsupportedCSVFileError,
    read_csv_upload,
)


class FakeUpload:
    """Simulates a FastAPI uploaded file."""

    def __init__(self, filename, contents):
        self.filename = filename
        self.contents = contents

    async def read(self, size=-1):
        return self.contents[:size]


def test_valid_csv_upload():
    upload = FakeUpload(
        "customers.csv",
        b"customer_id,age\n101,25\n102,32\n"
    )

    result = asyncio.run(read_csv_upload(upload))

    assert isinstance(result.dataframe, pd.DataFrame)
    assert len(result.dataframe) == 2
    assert result.filename == "customers.csv"
    assert result.file_size_bytes == len(upload.contents)


def test_unsupported_file_extension():
    upload = FakeUpload("customers.txt", b"hello")

    with pytest.raises(UnsupportedCSVFileError):
        asyncio.run(read_csv_upload(upload))


def test_empty_file():
    upload = FakeUpload("empty.csv", b"")

    with pytest.raises(EmptyCSVFileError):
        asyncio.run(read_csv_upload(upload))


def test_oversized_file():
    upload = FakeUpload(
        "large.csv",
        b"a" * (MAX_UPLOAD_SIZE + 1)
    )

    with pytest.raises(CSVFileTooLargeError):
        asyncio.run(read_csv_upload(upload))


def test_invalid_encoding():
    upload = FakeUpload("invalid.csv", b"\xff\xfe\xfa")

    with pytest.raises(CSVEncodingError):
        asyncio.run(read_csv_upload(upload))


def test_csv_without_data_rows():
    upload = FakeUpload(
        "header_only.csv",
        b"customer_id,age\n"
    )

    with pytest.raises(NoUsableCSVDataError):
        asyncio.run(read_csv_upload(upload))