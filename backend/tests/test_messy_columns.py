"""Bad cells, codes and extreme numbers must not spoil a whole column or file."""

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import services.predictor as predictor
from main import app
from services.model_trainer import prepare_training_data
from services.training_planner import plan_training


@pytest.fixture(autouse=True)
def model_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(predictor, "MODEL_DIR", tmp_path)
    return tmp_path


def post(path, text, **data):
    return TestClient(app).post(
        f"/datasets/{path}", files={"file": ("d.csv", text.encode(), "text/csv")}, data=data,
    )


def income_data(**cells):
    """Income decides the target. Cells are given as row_5="unknown"."""
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"income": rng.integers(1000, 9000, 200), "size": rng.normal(size=200).round(2)})
    df["y"] = np.where(df["income"] > 5000, "high", "low")
    df["income"] = df["income"].astype(object)
    for row, value in cells.items():
        df.loc[int(row.removeprefix("row_")), "income"] = value
    return df


def plan(df):
    response = post("plan", df.to_csv(index=False), target_column="y")
    assert response.status_code == 200, response.text
    result = response.json()["plan"]
    return {item["column_name"]: item["role"] for item in result["columns"]}, result["warnings"]


def test_one_bad_cell_does_not_drop_a_number_column():
    roles, warnings = plan(income_data(row_5="unknown"))

    assert roles["income"] == "number"
    assert warnings == [
        "income: 1 cell(s) are not numbers and are treated as blank. The first is in data row 6."
    ]


@pytest.mark.parametrize("text, number", [
    ("$1,200", 1200), ("1,200", 1200), ("-$1,200.50", -1200.5), ("₹12,34,567", 1234567),
    ("€ 30", 30), (" 1500 ", 1500),
])
def test_amounts_are_read_as_their_number(text, number):
    prepared = prepare_training_data(income_data(row_5=text), "y")

    assert prepared["numeric"] == ["income", "size"]
    assert prepared["features"]["income"][5] == number
    assert prepared["features"]["income"].notna().all()


@pytest.mark.parametrize("text", ["1,20", "12,00,0", "1.200,50", "$", "12 apples", "0x10"])
def test_unclear_amounts_are_blank_and_never_guessed(text):
    prepared = prepare_training_data(income_data(row_5=text), "y")

    assert np.isnan(prepared["features"]["income"][5])
    assert prepared["features"]["income"].isna().sum() == 1


def test_codes_and_real_text_columns_stay_text():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({
        "zone": [f"{number:03d}" for number in rng.integers(0, 60, 200)],
        "room": [f"{number}{'A' if number % 4 == 0 else ''}" for number in rng.integers(0, 60, 200)],
        "grade": rng.choice(["1", "2", "3", "X"], 200, p=[0.33, 0.33, 0.33, 0.01]),
    })
    df.loc[0, "zone"] = "B1"
    df["y"] = rng.choice(["a", "b"], 200)

    assert prepare_training_data(df, "y")["categorical"] == ["zone", "room", "grade"]


def test_prediction_reads_messy_numbers_like_training():
    saved = post("save-model", income_data(row_5="$1,200", row_6="unknown").to_csv(index=False), target_column="y")
    model_id = saved.json()["saved_model"]["model_id"]

    text = 'income,size\n"$8,900",0\n8900,0\nunknown,0\n,0\n'
    result = post("predict", text, model_id=model_id).json()["result"]

    answers = [(item["prediction"], item["confidence"]) for item in result["predictions"]]
    assert answers[0] == answers[1] and answers[0][0] == "high"
    assert answers[2] == answers[3]
    assert "income: 1 cell(s) are not numbers and were treated as blank." in result["warnings"]


def test_prediction_still_refuses_text_in_a_clean_number_column():
    saved = post("save-model", income_data().to_csv(index=False), target_column="y")
    response = post("predict", "income,size\nunknown,0\n", model_id=saved.json()["saved_model"]["model_id"])

    assert response.status_code == 400
    assert "income must contain only numbers" in response.json()["detail"]


def id_data(rows=200):
    rng = np.random.default_rng(0)
    df = pd.DataFrame({
        "has_id": rng.choice(["yes", "no"], rows),
        "key_account": rng.choice(["yes", "no"], rows),
        "id_verified": rng.choice([0, 1], rows),
        "account_number": rng.integers(10**7, 10**8, rows),
        "phone": rng.integers(6 * 10**9, 9 * 10**9, rows),
        "store_id": rng.integers(1, 9, rows),
        "zip_code": rng.choice(["02134", "90210", "10001"], rows),
    })
    df["y"] = np.where((df["zip_code"] == "02134") ^ (rng.random(rows) < 0.05), "a", "b")
    return df


def test_only_real_identifiers_are_left_out():
    roles, _ = plan(id_data())

    assert roles == {
        "has_id": "category", "key_account": "category", "id_verified": "number",
        "account_number": "identifier", "phone": "identifier", "store_id": "identifier",
        "zip_code": "category", "y": "target",
    }


def test_postal_codes_match_with_or_without_their_zeros():
    saved = post("save-model", id_data().to_csv(index=False), target_column="y")
    model_id = saved.json()["saved_model"]["model_id"]

    text = "has_id,key_account,id_verified,zip_code\nyes,no,1,02134\nyes,no,1,2134\nyes,no,1,90210\n,,,\n"
    result = post("predict", text, model_id=model_id).json()["result"]

    assert [item["prediction"] for item in result["predictions"]][:3] == ["a", "a", "b"]
    assert not any("never saw" in text for text in result["warnings"])


def test_plan_explains_converted_columns():
    df = id_data().assign(income=income_data(row_5="unknown")["income"])
    reasons = {item["column_name"]: item["reason"] for item in plan_training(df, "y")["columns"]}

    assert reasons["zip_code"] != "Contains only numbers."
    assert reasons["income"] == "Almost every value is a number."


@pytest.mark.parametrize("path", ["train-baseline", "compare-models", "save-model"])
def test_target_numbers_that_are_too_large_are_refused(path):
    df = income_data().assign(y=np.random.default_rng(0).normal(size=200) * 1e200)

    response = post(path, df.to_csv(index=False), target_column="y")

    assert response.status_code == 400
    assert response.json()["detail"] == "Cannot train: the target contains numbers that are too large."


def test_infinite_numbers_are_reported():
    text = income_data(row_5="1e400").to_csv(index=False)
    assert "income: 1 infinite value(s) are treated as blank." in plan(income_data(row_5=float("inf")))[1]
    model_id = post("save-model", text, target_column="y").json()["saved_model"]["model_id"]

    result = post("predict", "income,size\n1e400,0\n3000,0\n", model_id=model_id).json()["result"]

    assert result["warnings"] == ["income: 1 infinite value(s) were treated as blank."]
