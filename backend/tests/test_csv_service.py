import asyncio

import pandas as pd
import pytest

from services.csv_service import (
    MAX_UPLOAD_SIZE,
    CSVEncodingError,
    CSVFileTooLargeError,
    EmptyCSVFileError,
    MalformedCSVError,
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


def read(contents):
    return asyncio.run(read_csv_upload(FakeUpload("d.csv", contents))).dataframe


@pytest.mark.parametrize("extra", [",", ",,"])
def test_trailing_commas_do_not_shift_columns(extra):
    df = read(f"name,age\nAsha,30{extra}\nRavi,40{extra}\n".encode())

    assert df.to_dict("list") == {"name": ["Asha", "Ravi"], "age": [30, 40]}


@pytest.mark.parametrize("start", [b"", b"\xef\xbb\xbf", b"\n"])
def test_trailing_commas_with_a_first_column_that_counts_from_zero(start):
    df = read(start + b"row,age\n0,20,\n1,21,\n2,22,\n")

    assert df.to_dict("list") == {"row": [0, 1, 2], "age": [20, 21, 22]}


@pytest.mark.parametrize("contents", [
    b"name,age\nAsha,30,x\nRavi,40,y\n",
    b"row,age\n0,30,\n1,40,y\n",
    b"row\n0,x,\n1,y,\n",
])
def test_extra_values_without_a_header_are_refused(contents):
    with pytest.raises(MalformedCSVError, match="more values than the header"):
        read(contents)


def test_none_is_kept_in_text_columns_only():
    df = read(
        b"plan,age,active,joined\n"
        b"None,None,None,None\n"
        b"Basic,30,True,2024-01-01\n"
        b",40,False,2024-01-02\n"
    )

    assert df["plan"].tolist()[:2] == ["None", "Basic"]
    assert df["plan"].isna().tolist() == [False, False, True]
    assert df["age"].dtype == "float64"
    assert df[["age", "active", "joined"]].iloc[0].isna().all()


def test_other_blank_words_stay_blank_next_to_none():
    df = read(b"plan,x\nNone,1\nNA,2\nnull,3\nBasic,4\n")

    assert df["plan"].isna().tolist() == [False, True, True, False]
