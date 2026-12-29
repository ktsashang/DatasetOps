import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

import services.model_comparer as comparer
from main import app
from tests.test_model_trainer import make_data

client = TestClient(app)


def test_leaderboard_is_sorted_and_winner_is_first():
    result = comparer.compare_models(make_data(), "churn")

    scores = [row["mean_score"] for row in result["leaderboard"]]
    assert len(scores) == 4
    assert scores == sorted(scores, reverse=True)
    assert result["best_model"] == result["leaderboard"][0]["model"]
    assert result["best_model"] != "simple_guess"


def test_selection_never_sees_the_test_rows(monkeypatch):
    seen_rows = []
    original = comparer.cross_val_score

    def spy(model, x, y, **options):
        seen_rows.append(len(x))
        return original(model, x, y, **options)

    monkeypatch.setattr(comparer, "cross_val_score", spy)
    comparer.compare_models(make_data(), "churn")

    assert seen_rows == [80, 80, 80, 80]


def test_regression_comparison():
    df = make_data()
    df["bill"] = df["monthly_spend"] * 1.18

    result = comparer.compare_models(df.drop(columns="churn"), "bill")

    assert result["selection_score"] == "r2"
    assert set(result["test_metrics"]) == {"mae", "rmse", "r2"}


def test_result_is_json_safe_repeatable_and_input_unchanged():
    df = make_data()
    original = df.copy()

    first = comparer.compare_models(df, "churn")

    json.dumps(first)
    assert comparer.compare_models(df, "churn") == first
    pd.testing.assert_frame_equal(df, original)


def test_smallest_allowed_class_still_works():
    df = make_data()
    df["churn"] = [1] * 5 + [0] * 95

    assert comparer.compare_models(df, "churn")["cv_folds"] == 4


def test_too_few_rows_is_rejected():
    with pytest.raises(ValueError, match="at least 50"):
        comparer.compare_models(make_data(20), "churn")


@pytest.mark.parametrize("target, status", [("churn", 200), ("nope", 400)])
def test_endpoint(target, status):
    response = client.post(
        "/datasets/compare-models",
        files={"file": ("d.csv", make_data().to_csv(index=False).encode(), "text/csv")},
        data={"target_column": target},
    )

    assert response.status_code == status
