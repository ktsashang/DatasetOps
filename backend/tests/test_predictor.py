import pandas as pd
import pytest
from fastapi.testclient import TestClient

import services.predictor as predictor
from main import app
from tests.test_model_trainer import make_data

client = TestClient(app)


@pytest.fixture(autouse=True)
def temporary_model_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(predictor, "MODEL_DIR", tmp_path / "models")


@pytest.fixture
def model_id():
    return predictor.save_best_model(make_data(), "churn")["model_id"]


def new_rows():
    return make_data(5).drop(columns="churn")


def test_predicts_one_answer_per_row(model_id):
    df = new_rows()
    original = df.copy()

    result = predictor.predict_rows(model_id, df)

    assert len(result["predictions"]) == 5
    assert all(0 <= row["confidence"] <= 1 for row in result["predictions"])
    assert "predicted_churn" in result["predictions_csv"]
    pd.testing.assert_frame_equal(df, original)


def test_missing_column_is_refused(model_id):
    with pytest.raises(ValueError, match="monthly_spend"):
        predictor.predict_rows(model_id, new_rows().drop(columns="monthly_spend"))


def test_text_in_number_column_is_refused(model_id):
    df = new_rows()
    df["age"] = "old"

    with pytest.raises(ValueError, match="only numbers"):
        predictor.predict_rows(model_id, df)


def test_unseen_category_and_blank_are_warned(model_id):
    df = new_rows()
    df.loc[0, "city"] = "Vellore"
    df.loc[1, "age"] = None

    warnings = " ".join(predictor.predict_rows(model_id, df)["warnings"])

    assert "never saw" in warnings and "blank" in warnings
    assert "Vellore" not in warnings


@pytest.mark.parametrize("bad_id", ["0" * 32, "../secret", "abc"])
def test_unknown_or_unsafe_id_is_refused(bad_id):
    with pytest.raises(predictor.ModelNotFoundError):
        predictor.predict_rows(bad_id, new_rows())


def test_regression_predicts_numbers():
    df = make_data()
    df["bill"] = df["monthly_spend"] * 1.18
    saved = predictor.save_best_model(df.drop(columns="churn"), "bill")

    result = predictor.predict_rows(saved["model_id"], new_rows())

    assert isinstance(result["predictions"][0]["prediction"], float)
    assert result["predictions"][0]["confidence"] is None


def post(path, df, **data):
    return client.post(
        f"/datasets/{path}",
        files={"file": ("d.csv", df.to_csv(index=False).encode(), "text/csv")},
        data=data,
    )


def test_save_then_predict_through_the_api():
    saved = post("save-model", make_data(), target_column="churn")
    assert saved.status_code == 200

    response = post("predict", new_rows(), model_id=saved.json()["saved_model"]["model_id"])

    assert response.status_code == 200
    assert len(response.json()["result"]["predictions"]) == 5


def test_api_error_codes(model_id):
    assert post("save-model", make_data(), target_column="nope").status_code == 400
    assert post("predict", new_rows(), model_id="0" * 32).status_code == 404
    assert post("predict", new_rows()[["age"]], model_id=model_id).status_code == 400
