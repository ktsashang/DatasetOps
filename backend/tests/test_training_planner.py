import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from main import app
from services.model_comparer import _candidates, compare_models
from services.training_planner import plan_training
from tests.test_model_trainer import make_data

client = TestClient(app)


def by_name(plan):
    return {column["column_name"]: column for column in plan["columns"]}


def test_every_column_gets_a_role_in_file_order():
    df = make_data()
    df["joined"] = pd.date_range("2024-01-01", periods=100).astype(str)
    df["country"] = "India"
    df["note"] = [f"note {number}" for number in range(100)]
    df["Unnamed: 8"] = range(100)

    columns = plan_training(df, "churn")["columns"]

    assert [(item["column_name"], item["role"], item["used"]) for item in columns] == [
        ("customer_id", "identifier", False),
        ("age", "number", True),
        ("city", "category", True),
        ("monthly_spend", "number", True),
        ("churn", "target", False),
        ("joined", "date", False),
        ("country", "constant", False),
        ("note", "free_text", False),
        ("Unnamed: 8", "row_numbers", False),
    ]
    assert all(item["reason"] for item in columns)


def test_steps_and_blanks_are_reported_per_column():
    df = make_data()
    columns = by_name(plan_training(df, "churn"))

    assert columns["age"]["missing_count"] == 10
    assert "median" in columns["age"]["steps"][0]
    assert "Scale" in columns["age"]["steps"][1]
    assert "most common" in columns["city"]["steps"][0]
    assert "category" in columns["city"]["steps"][1]
    assert columns["customer_id"]["steps"] == []


@pytest.mark.parametrize("task_type", ["classification", "regression"])
def test_plan_lists_exactly_the_models_that_training_compares(task_type):
    df = make_data()
    df["rating"] = [number % 5 for number in range(100)]

    models = [item["model"] for item in plan_training(df, "rating", task_type)["models"]]

    assert set(models) == set(_candidates(task_type, len(df))) - {"simple_guess"}


def test_plan_matches_what_training_does():
    df = make_data()
    plan, result = plan_training(df, "churn"), compare_models(df, "churn")

    used = [item["column_name"] for item in plan["columns"] if item["used"]]
    assert used == result["features_used"]
    assert plan["task_type"] == result["task_type"]
    assert plan["selection_score"] == result["selection_score"]
    assert set(plan["warnings"]) <= set(result["warnings"])


def test_simple_model_first_for_small_data_and_forest_for_large():
    small = plan_training(make_data(499), "churn")["models"]
    large = plan_training(make_data(500), "churn")["models"]

    assert small[0]["model"] == "logistic_regression"
    assert large[0]["model"] == "random_forest"
    assert [item["rank"] for item in large] == [1, 2, 3]


def test_many_categories_count_as_model_inputs():
    df = make_data(600)
    df["shop"] = [f"shop {number % 100}" for number in range(600)]

    plan = plan_training(df, "churn")

    # age, monthly_spend, two cities and 100 shops
    assert plan["model_inputs"] == 104
    assert plan["models"][0]["model"] == "logistic_regression"
    assert any("104 model inputs" in text for text in plan["warnings"])


def test_uneven_classes_and_unlabelled_rows_are_warned():
    df = make_data(200)
    df["churn"] = [1.0] * 10 + [0.0] * 180 + [np.nan] * 10

    text = " ".join(plan_training(df, "churn")["warnings"])

    assert "10 row(s) have no target" in text
    assert "5.3%" in text


def test_task_reason_explains_the_choice():
    df = make_data()

    assert "2 different whole numbers" in plan_training(df, "churn")["task_reason"]
    assert "2 different categories" in plan_training(df, "city")["task_reason"]
    assert "is a number" in plan_training(df, "monthly_spend")["task_reason"]
    chosen = plan_training(df, "churn", "regression")
    assert chosen["task_reason"] == "You chose regression."
    assert not any("smallest class" in text for text in chosen["warnings"])


def test_plan_is_json_safe_and_input_unchanged():
    df = make_data()
    original = df.copy()

    json.dumps(plan_training(df, "churn"), allow_nan=False)

    pd.testing.assert_frame_equal(df, original)


@pytest.mark.parametrize("rows, target, task_type, status", [
    (100, "churn", None, 200),
    (100, "churn", "regression", 200),
    (100, "nope", None, 400),
    (20, "churn", None, 400),
    (100, "churn", "guess", 422),
])
def test_endpoint(rows, target, task_type, status):
    response = client.post(
        "/datasets/plan",
        files={"file": ("d.csv", make_data(rows).to_csv(index=False).encode(), "text/csv")},
        data={"target_column": target} | ({"task_type": task_type} if task_type else {}),
    )

    assert response.status_code == status
