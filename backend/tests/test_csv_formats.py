"""Comma, semicolon and tab files are read correctly, and commas in numbers are never guessed."""

import asyncio
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import services.csv_service as csv_service
import services.predictor as predictor
from main import app
from services.csv_service import CSVEncodingError, MalformedCSVError, read_csv_upload
from services.data_type_utils import find_comma_numbers
from tests.test_csv_service import FakeUpload

client = TestClient(app)
COMMA_HINT = "decimal points"


@pytest.fixture(autouse=True)
def model_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(predictor, "MODEL_DIR", tmp_path)
    return tmp_path


def read(contents, **options):
    upload = FakeUpload("d.csv", contents.encode() if isinstance(contents, str) else contents)
    return asyncio.run(read_csv_upload(upload, **options)).dataframe


def post(path, text, **data):
    return client.post(
        f"/datasets/{path}", files={"file": ("d.csv", text.encode(), "text/csv")}, data=data,
    )


# Which delimiter

@pytest.mark.parametrize("as_text", [False, True])
@pytest.mark.parametrize("delimiter", [",", ";", "\t"])
def test_all_three_delimiters_give_the_same_table(delimiter, as_text):
    text = "name,age,city\nAsha,30,Pune\nRavi,,Delhi\n"

    df = read(text.replace(",", delimiter), as_text=as_text)

    pd.testing.assert_frame_equal(df, read(text, as_text=as_text))
    assert list(df.columns) == ["name", "age", "city"]


@pytest.mark.parametrize("delimiter", [",", ";", "\t"])
def test_delimiters_inside_quotes_are_kept(delimiter):
    value = "a,b;c\td"
    rows = [['"first, name; x"', "note"], ["Asha", f'"{value}"'], [f'"{value}"', "x"]]

    df = read("\n".join(delimiter.join(row) for row in rows) + "\n")

    assert list(df.columns) == ["first, name; x", "note"]
    assert df["note"].tolist() == [value, "x"]
    assert df["first, name; x"].tolist() == ["Asha", value]


@pytest.mark.parametrize("text, values", [
    ("age\n30\n40\n", [30, 40]),
    ("note\nhello; world\nbye; now\n", ["hello; world", "bye; now"]),
    ("note\nhello\tworld\nbye\n", ["hello\tworld", "bye"]),
    ("note; remark\nhello\nbye; now\n", ["hello", "bye; now"]),
])
def test_one_column_files_stay_one_column(text, values):
    df = read(text)

    assert len(df.columns) == 1
    assert df.iloc[:, 0].tolist() == values


def test_comma_is_used_when_two_delimiters_fit():
    df = read("size;cm,weight;kg\n1;2,3;4\n")

    assert list(df.columns) == ["size;cm", "weight;kg"]


@pytest.mark.parametrize("delimiter", [";", "\t"])
def test_trailing_delimiters_do_not_shift_columns(delimiter):
    df = read("row,age\n0,20,\n1,21,\n".replace(",", delimiter))

    assert df.to_dict("list") == {"row": [0, 1], "age": [20, 21]}


@pytest.mark.parametrize("delimiter", [";", "\t"])
def test_extra_values_are_still_refused(delimiter):
    with pytest.raises(MalformedCSVError, match="more values than the header"):
        read("row,age\n0,30,x\n1,40,y\n".replace(",", delimiter))


@pytest.mark.parametrize("delimiter", [";", "\t"])
def test_none_is_handled_in_the_second_read_too(delimiter):
    df = read("plan,age\nNone,None\nBasic,30\n".replace(",", delimiter))

    assert df["plan"].tolist() == ["None", "Basic"]
    assert df["age"].isna().tolist() == [True, False]


def test_long_codes_keep_their_zeros_in_a_semicolon_file():
    df = read("code;x\n0012345678901234567;1\n0012345678901234568;2\n")

    assert df["code"].tolist() == ["0012345678901234567", "0012345678901234568"]


@pytest.mark.parametrize("contents", [
    "name;age\nJos\u00e9;30\n".encode("latin-1"), "name;age\nAsha;30\n".encode("utf-16"),
])
def test_other_encodings_keep_the_clear_error(contents):
    with pytest.raises(CSVEncodingError, match="UTF-8"):
        read(contents)


COMMA_FILES = [
    b"name,age\nAsha,30\nRavi,40\n",
    b"name,age\nAsha,30,\nRavi,40,\n",
    b"row\n0,,\n1,,\n",
    b"\xef\xbb\xbfplan,x\nNone,1\nNA,2\n",
    b"a,b,c\n1\n2,3\n4,5,6\n",
    b'a,b\n"1,200","x;y"\n"3,400","z;w"\n',
    b"tags,n\na;b,1\nc;d,2\n",
    b"\na,b\n\n1,2\n\n3,4\n",
    b"code,x\n0012345678901234567,1\n0012345678901234568,2\n",
    b"d,t\n2024-01-01,10:30\nNone,11:30\n2024-02-30,12:30\n",
    *(path.read_bytes() for path in sorted(Path(__file__).parent.parent.glob("sample_*.csv"))),
]


@pytest.mark.parametrize("as_text", [False, True])
@pytest.mark.parametrize("contents", COMMA_FILES)
def test_comma_files_give_the_same_dataframe_as_before(monkeypatch, contents, as_text):
    """Before detection existed, every file was read with a comma."""
    detected = csv_service._parse_csv(contents, as_text)
    monkeypatch.setattr(csv_service, "_detect_delimiter", lambda _: ",")

    pd.testing.assert_frame_equal(detected, csv_service._parse_csv(contents, as_text))


def test_endpoints_read_semicolon_files():
    duplicates = post("find-duplicates", "a;b\n1;2\n1;2\n").json()
    cleaned = post("remove-duplicates", "a;b\n007;2\n007;2\n", approved="true").json()

    assert duplicates["duplicate_count"] == 1
    assert cleaned["cleaned_csv"] == "a,b\n007,2\n"


# Commas in numbers

def price_file(delimiter=";", prices=None, rows=200):
    """The price decides the target. Every price is written as 57,690."""
    rng = np.random.default_rng(0)
    numbers = rng.integers(10_000, 99_999, rows)
    df = pd.DataFrame({
        "price": prices or [f"{number // 1000},{number % 1000:03d}" for number in numbers],
        "size": rng.normal(size=rows).round(2) + (numbers > 50_000),
        "y": np.where(numbers > 50_000, "high", "low"),
    })
    return df.to_csv(index=False, sep=delimiter)


def plan_of(text, **data):
    response = post("plan", text, **{"target_column": "y", **data})
    assert response.status_code == 200, response.text
    plan = response.json()["plan"]
    return plan, {item["column_name"]: item for item in plan["columns"]}


def test_comma_numbers_are_still_amounts_in_a_comma_file():
    plan, columns = plan_of(price_file(","))

    assert (columns["price"]["role"], columns["price"]["used"]) == ("number", True)
    assert not any(COMMA_HINT in text for text in plan["warnings"])


def test_comma_numbers_in_a_semicolon_file_are_not_converted_and_warned_about():
    plan, columns = plan_of(price_file())

    assert (columns["price"]["role"], columns["price"]["used"]) == ("free_text", False)
    assert COMMA_HINT in columns["price"]["reason"]
    for key in ("warnings", "general_warnings"):
        assert sum(text.startswith("price:") and COMMA_HINT in text for text in plan[key]) == 1


@pytest.mark.parametrize("path, result", [
    ("train-baseline", "training"), ("compare-models", "comparison"), ("save-model", "saved_model"),
])
def test_every_training_operation_warns_about_comma_numbers(path, result):
    body = post(path, price_file(), target_column="y").json()[result]

    assert sum(COMMA_HINT in text for text in body["warnings"]) == 1
    assert "price" not in body.get("features_used", body.get("required_columns"))


def test_one_comma_number_stops_the_conversion_of_the_whole_column():
    prices = [str(number) for number in range(1000, 1200)]
    prices[7] = "1,500"

    plan, columns = plan_of(price_file(prices=prices))

    assert not columns["price"]["used"]
    assert any(text.startswith("price:") and COMMA_HINT in text for text in plan["warnings"])


@pytest.mark.parametrize("values", [
    ["1,5", "2,5", "3,5", "4,5"], ["1.234,50", "950,00", "1 234,50", "-2,25 €"],
])
def test_few_different_comma_numbers_stay_categories_with_a_warning(values):
    plan, columns = plan_of(price_file(prices=values * 50))

    assert columns["price"]["role"] == "category"
    assert any(text.startswith("price:") and COMMA_HINT in text for text in plan["warnings"])


@pytest.mark.parametrize("text, expected", [
    ("57,690", True), ("57,69", True), ("-$ 1,200.50", True), ("$   1,200", True), ("1.234,56 €", True),
    ("1 234,56", True), ("57690", False), ("57.69", False), ("a,1", False), ("1, 2", False),
    ("- " + " " * 20_000 + "x", False), (None, False), (5, False),
])
def test_numbers_with_commas_are_recognized(text, expected):
    assert find_comma_numbers(pd.Series([text], dtype=object)).tolist() == [expected]


def test_ordinary_text_with_commas_gives_no_warning():
    plan, _ = plan_of(price_file(prices=["Pune, 1,5 km", "Delhi, north", "1,5", "x"] * 50))

    assert not any(COMMA_HINT in text for text in plan["warnings"])


def test_a_removed_comma_number_column_gives_no_warning():
    text = price_file(prices=["1,5", "2,5"] * 100)
    plan, _ = plan_of(text, exclude_columns="price")

    assert not any(COMMA_HINT in text for text in plan["warnings"])


def test_a_target_with_comma_numbers_explains_the_problem():
    unclear = post("plan", price_file(), target_column="price")

    assert unclear.status_code == 400
    assert COMMA_HINT in unclear.json()["detail"]


@pytest.mark.parametrize("task_type", [None, "classification", "regression"])
@pytest.mark.parametrize("path", ["plan", "train-baseline", "compare-models", "save-model"])
@pytest.mark.parametrize("prices", [["1,50", "2,25", "3,75", "2"] * 50, None])
def test_a_target_with_comma_numbers_is_always_refused(model_folder, prices, path, task_type):
    """A few different prices must not silently become categories."""
    fields = {"target_column": "price"} | ({"task_type": task_type} if task_type else {})

    response = post(path, price_file(prices=prices), **fields)

    assert response.status_code == 400
    assert "price has numbers with commas" in response.json()["detail"]
    assert COMMA_HINT in response.json()["detail"]
    assert list(model_folder.iterdir()) == []


@pytest.mark.parametrize("delimiter, values", [
    (";", ["Chennai, India", "Pune, India"]), (",", ["Chennai, India", "Pune, India"]),
    (",", ["1,50", "2,25"]),
])
def test_text_targets_and_comma_files_still_train(delimiter, values):
    text = price_file(delimiter, prices=values * 100)

    plan, _ = plan_of(text, target_column="price")

    assert plan["task_type"] == "classification"
    assert not any(COMMA_HINT in warning for warning in plan["warnings"])
    assert post("train-baseline", text, target_column="price").status_code == 200


def test_error_without_usable_columns_mentions_the_comma_numbers():
    text = "\n".join(";".join(line.split(";")[::2]) for line in price_file().splitlines())

    detail = post("save-model", text, target_column="y").json()["detail"]

    assert detail.startswith("Cannot train: no usable feature columns.")
    assert COMMA_HINT in detail


def save(text):
    response = post("save-model", text, target_column="y")
    assert response.status_code == 200, response.text
    return response.json()["saved_model"]["model_id"]


@pytest.mark.parametrize("written", ["amounts", "plain"])
def test_prediction_refuses_comma_numbers_in_a_semicolon_file(written):
    text = price_file(",")
    if written == "plain":
        text = pd.DataFrame({"price": np.arange(200), "y": ["a", "b"] * 100}).assign(
            y=lambda df: np.where(df["price"] > 100, "high", "low")).to_csv(index=False)
    model_id = save(text)

    refused = post("predict", "price;size\n57,690;0\n58,100;0\n", model_id=model_id)

    assert refused.status_code == 400
    assert "price" in refused.json()["detail"] and COMMA_HINT in refused.json()["detail"]


def test_prediction_still_reads_amounts_in_a_comma_file():
    model_id = save(price_file(","))

    answers = [
        post("predict", text, model_id=model_id).json()["result"]["predictions"][0]
        for text in ('price,size\n"57,690",0\n', "price,size\n57690,0\n", "price;size\n57690;0\n")
    ]

    assert answers[0] == answers[1] == answers[2]


def test_prediction_warns_when_comma_numbers_are_categories():
    model_id = save(price_file(prices=["1,5", "2,5"] * 100))

    warnings = post("predict", "price;size\n1,5;0\n", model_id=model_id).json()["result"]["warnings"]

    assert [text for text in warnings if COMMA_HINT in text and text.startswith("price:")]


def test_training_and_prediction_files_may_use_different_delimiters():
    text = price_file(",", prices=[str(number) for number in range(200)])
    model_id = save(text)

    answers = [
        post("predict", text.replace(",", mark), model_id=model_id).json()["result"]["predictions"]
        for mark in (",", ";", "\t")
    ]

    assert answers[0] == answers[1] == answers[2]
