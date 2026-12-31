import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from main import app
from services.model_trainer import prepare_training_data, train_baseline_model

client = TestClient(app)


def make_data(rows=100):
    rng = np.random.default_rng(0)
    age = rng.integers(20, 60, rows).astype(float)
    spend = rng.integers(500, 3000, rows).astype(float)
    age[::10] = np.nan
    return pd.DataFrame({
        "customer_id": range(rows),
        "age": age,
        "city": rng.choice(["Chennai", "Madurai", None], rows),
        "monthly_spend": spend,
        "churn": (spend < 1500).astype(int),
    })


def test_classification_beats_simple_guess():
    result = train_baseline_model(make_data(), "churn")

    assert result["task_type"] == "classification"
    assert (result["train_rows"], result["test_rows"]) == (80, 20)
    assert (
        result["metrics"]["balanced_accuracy"]
        > result["simple_guess_metrics"]["balanced_accuracy"]
    )


def test_regression_reports_errors():
    df = make_data()
    df["bill"] = df["monthly_spend"] * 1.18

    result = train_baseline_model(df.drop(columns="churn"), "bill")

    assert result["task_type"] == "regression"
    assert set(result["metrics"]) == {"mae", "rmse", "r2"}


def test_identifier_and_constant_columns_are_excluded():
    df = make_data()
    df["country"] = "India"

    result = train_baseline_model(df, "churn")

    excluded = [item["column_name"] for item in result["excluded_columns"]]
    assert excluded == ["customer_id", "country"]
    assert "churn" not in result["features_used"]


def test_rows_without_target_are_left_out():
    df = make_data()
    df["churn"] = df["churn"].astype(float)
    df.loc[0:4, "churn"] = np.nan

    result = train_baseline_model(df, "churn")

    assert result["rows_without_target"] == 5
    assert result["train_rows"] + result["test_rows"] == 95


def test_fill_values_come_from_training_rows_only(monkeypatch):
    from sklearn.impute import SimpleImputer

    fitted_row_counts = []
    original_fit = SimpleImputer.fit

    def spy(self, x, y=None):
        fitted_row_counts.append(len(x))
        return original_fit(self, x, y)

    monkeypatch.setattr(SimpleImputer, "fit", spy)
    train_baseline_model(make_data(), "churn")

    assert fitted_row_counts and set(fitted_row_counts) == {80}


def test_too_few_rows_is_rejected():
    with pytest.raises(ValueError, match="at least 50"):
        train_baseline_model(make_data(20), "churn")


def test_rare_class_is_rejected():
    df = make_data()
    df["churn"] = [1] * 2 + [0] * 98

    with pytest.raises(ValueError, match="every class"):
        train_baseline_model(df, "churn")


def test_complex_target_training_is_rejected_with_column_name():
    df = pd.DataFrame(
        {
            "label": [1 + 2j, 2 + 3j],
            "feature": [1, 2],
        }
    )

    with pytest.raises(ValueError, match="complex-valued columns: label"):
        prepare_training_data(df, "label")


def test_complex_feature_training_is_rejected_with_column_name():
    df = pd.DataFrame(
        {
            "label": [0, 1],
            "feature": pd.Series([1 + 2j, 2 + 3j], dtype=object),
        }
    )

    with pytest.raises(ValueError, match="complex-valued columns: feature"):
        prepare_training_data(df, "label")


def test_result_is_json_safe_repeatable_and_input_unchanged():
    df = make_data()
    original = df.copy()

    first = train_baseline_model(df, "churn")

    json.dumps(first)
    assert train_baseline_model(df, "churn") == first
    pd.testing.assert_frame_equal(df, original)


def post(df, target):
    return client.post(
        "/datasets/train-baseline",
        files={"file": ("data.csv", df.to_csv(index=False).encode(), "text/csv")},
        data={"target_column": target},
    )


def test_endpoint_returns_scores():
    response = post(make_data(), "churn")

    assert response.status_code == 200
    assert "metrics" in response.json()["training"]


def test_endpoint_unknown_target_returns_400():
    assert post(make_data(), "nope").status_code == 400


def test_row_numbers_with_a_blank_header_are_excluded():
    df = make_data()
    df.insert(0, "Unnamed: 0", range(len(df)))
    sampled = df.sample(80, random_state=0)

    for data in (df, sampled):
        excluded = train_baseline_model(data, "churn")["excluded_columns"]
        assert "Unnamed: 0" in [item["column_name"] for item in excluded]


def test_named_row_numbers_are_used_with_a_warning():
    df = make_data()
    df["position"] = range(len(df))
    df["churn"] = df["churn"].astype(float)
    df.loc[5, "churn"] = np.nan

    result = train_baseline_model(df, "churn")

    assert "position" in result["features_used"]
    assert any(text.startswith("position:") for text in result["warnings"])


def test_measurement_with_an_id_like_word_is_used():
    df = make_data().rename(columns={"monthly_spend": "token_count"})

    assert "token_count" in train_baseline_model(df, "churn")["features_used"]


def test_blank_target_does_not_change_label_names():
    df = make_data()
    df["churn"] = df["churn"].astype(float)
    df.loc[0, "churn"] = np.nan

    assert set(prepare_training_data(df, "churn")["target"]) == {"0", "1"}


def test_task_type_can_be_corrected():
    df = make_data(240)
    df["zone"] = [number % 12 for number in range(240)]
    df["rating"] = [number % 5 + 1 for number in range(240)]

    assert prepare_training_data(df, "zone")["task_type"] == "regression"
    assert prepare_training_data(df, "zone", "classification")["task_type"] == "classification"
    assert prepare_training_data(df, "rating")["task_type"] == "classification"
    assert prepare_training_data(df, "rating", "regression")["task_type"] == "regression"


@pytest.mark.parametrize("target, task_type, message", [
    ("city", "regression", "only numbers"),
    ("monthly_spend", "classification", "every class"),
    ("churn", "guess", "must be one of"),
])
def test_unsuitable_task_type_is_refused(target, task_type, message):
    with pytest.raises(ValueError, match=message):
        prepare_training_data(make_data(), target, task_type)


def test_constant_target_is_refused_even_with_a_task_type():
    with pytest.raises(ValueError, match="unusable"):
        prepare_training_data(make_data().assign(churn=1), "churn", "regression")


def test_blank_cells_do_not_hide_row_numbers():
    df = make_data()
    df["Unnamed: 0"] = np.arange(100.0)
    df["position"] = np.arange(100.0)
    df.loc[[0, 40], ["Unnamed: 0", "position"]] = np.nan

    result = train_baseline_model(df, "churn")

    assert "Unnamed: 0" not in result["features_used"]
    assert any(text.startswith("position:") for text in result["warnings"])


def test_measurements_are_not_mistaken_for_row_numbers():
    df = make_data()
    df["Unnamed: 5"] = np.arange(100) / 8
    df["distance"] = np.arange(100) * 7

    result = train_baseline_model(df, "churn")

    assert {"Unnamed: 5", "distance"} <= set(result["features_used"])
    assert not any("row numbers" in text for text in result["warnings"])
