"""Users decide which of the usable columns a model learns from."""

import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import services.model_trainer as trainer
import services.predictor as predictor
from main import app
from tests.test_feature_selection import ROWS, USED, make_data, mixed_data, uuids

client = TestClient(app)
# Every operation, with the place where it reports the columns it uses.
OPERATIONS = {
    "plan": lambda body: [item["column_name"] for item in body["plan"]["columns"] if item["used"]],
    "train-baseline": lambda body: body["training"]["features_used"],
    "compare-models": lambda body: body["comparison"]["features_used"],
    "save-model": lambda body: body["saved_model"]["required_columns"],
}


@pytest.fixture(autouse=True)
def model_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(predictor, "MODEL_DIR", tmp_path)
    return tmp_path


def post(path, df, **fields):
    """Send the data. A list becomes one repeated form field, as in a browser."""
    return client.post(
        f"/datasets/{path}",
        files={"file": ("d.csv", df.to_csv(index=False).encode(), "text/csv")},
        data={"target_column": "y", **fields},
    )


def get_plan(df, **fields):
    response = post("plan", df, **fields)
    assert response.status_code == 200, response.text
    plan = response.json()["plan"]
    return plan, {item["column_name"]: item for item in plan["columns"]}


def about(name, warnings):
    return [text for text in warnings if text.startswith(f"{name}:")]


# Without choices

@pytest.mark.parametrize("path", OPERATIONS)
def test_no_choices_give_the_recommended_columns(path):
    df = mixed_data()
    nothing = post(path, df)
    blank = post(path, df, include_columns="", exclude_columns=["", ""])

    assert nothing.status_code == blank.status_code == 200
    assert OPERATIONS[path](nothing.json()) == USED
    if path != "save-model":  # every saved model has its own ID
        assert blank.json() == nothing.json()


def test_plan_without_choices_marks_nothing_as_changed():
    _, columns = get_plan(mixed_data())

    assert {item["user_choice"] for item in columns.values()} == {None}
    assert {name for name, item in columns.items() if item["can_change"]} == {*USED, "customer_id"}


# Including

@pytest.mark.parametrize("name, values", [
    ("customer_id", [number % 9 for number in range(ROWS)]),
    ("customer_id", range(ROWS)),
    ("customer_id", [f"c{number % 9}" for number in range(ROWS)]),
    ("Unnamed: 5", range(ROWS)),
    ("reference", uuids(15) + [None] * (ROWS - 15)),
])
def test_identifiers_and_row_numbers_can_be_included_with_one_warning(name, values):
    plan, columns = get_plan(make_data(**{name: values}), include_columns=name)
    column = columns[name]

    assert column["used"] and column["steps"]
    assert column["role"] in {"number", "category"}
    assert (column["user_choice"], column["can_change"]) == ("included", True)
    assert column["needs_review"] and column["review_reason"]
    assert len(about(name, plan["warnings"])) == 1
    assert about(name, plan["general_warnings"]) == []


@pytest.mark.parametrize("path", OPERATIONS)
@pytest.mark.parametrize("name, values, message", [
    ("reference", uuids(ROWS), "Too many different text values"),
    ("ticket_code", [f"AB{number}" for number in range(ROWS)], "Too many different text values"),
    ("event_id", [f"{number % 24:02d}:{number % 60:02d}" for number in range(ROWS)], "times"),
    ("slot", [f"{number % 24:02d}:{number % 60:02d}" for number in range(ROWS)], "times"),
    ("country", ["India"] * ROWS, "only one value"),
    ("client_id", [None] * ROWS, "only one value"),
])
def test_columns_that_fail_another_check_cannot_be_included(path, name, values, message):
    response = post(path, make_data(size=np.arange(ROWS) % 7, **{name: values}), include_columns=name)

    assert response.status_code == 400
    assert name in response.json()["detail"] and message in response.json()["detail"]


def test_every_refused_column_is_named():
    detail = post("plan", mixed_data(), include_columns=["reference", "country"]).json()["detail"]

    assert "reference" in detail and "country" in detail


def test_plan_says_why_an_identifier_cannot_be_included():
    _, columns = get_plan(mixed_data())

    assert columns["reference"]["role"] == "identifier"
    assert "Too many different text values" in columns["reference"]["blocked_reason"]
    assert columns["country"]["blocked_reason"] == columns["country"]["reason"]
    for name in (*USED, "customer_id", "y"):
        assert columns[name]["blocked_reason"] is None


# Excluding

def test_a_removed_column_is_reported_as_the_users_choice():
    df = mixed_data()
    plan, columns = get_plan(df, exclude_columns="zip_code")
    column = columns["zip_code"]

    assert (column["role"], column["used"], column["steps"]) == ("user_excluded", False, [])
    assert (column["user_choice"], column["can_change"]) == ("excluded", True)
    excluded = post("train-baseline", df, exclude_columns="zip_code").json()["training"]["excluded_columns"]
    assert {"column_name": "zip_code", "role": "user_excluded", "reason": column["reason"]} in excluded


def test_a_removed_column_causes_no_warnings():
    counted = [str(number) for number in range(ROWS)]
    counted[3] = "unknown"
    infinite = np.random.default_rng(1).normal(size=ROWS)
    infinite[4] = np.inf
    df = make_data(counted=counted, infinite=infinite, shop=uuids(10) * (ROWS // 10))
    names = ["counted", "infinite", "shop"]

    before, _ = get_plan(df)
    after, columns = get_plan(df, exclude_columns=names)

    assert [len(about(name, before["warnings"])) for name in names] == [2, 1, 1]
    for name in names:
        assert about(name, after["warnings"]) == about(name, after["general_warnings"]) == []
        assert (columns[name]["needs_review"], columns[name]["review_reason"]) == (False, None)


# Choices that change nothing, and choices that are wrong

@pytest.mark.parametrize("fields", [
    {"include_columns": ["spend", "shop"]},
    {"exclude_columns": ["country", "customer_id", "reference"]},
    {"include_columns": ["spend", "", "spend"], "exclude_columns": ["country", "country"]},
])
def test_choices_that_match_the_recommendation_change_nothing(fields):
    df = mixed_data()

    assert get_plan(df, **fields) == get_plan(df)


def test_repeated_names_in_one_list_are_accepted():
    _, columns = get_plan(
        mixed_data(), include_columns=["customer_id"] * 2, exclude_columns=["shop"] * 3
    )

    assert columns["customer_id"]["user_choice"] == "included"
    assert columns["shop"]["user_choice"] == "excluded"


@pytest.mark.parametrize("path", OPERATIONS)
@pytest.mark.parametrize("fields, message", [
    ({"include_columns": "nope"}, "nope"),
    ({"exclude_columns": ["spend", "nope"]}, "nope"),
    ({"exclude_columns": " spend"}, " spend"),
    ({"exclude_columns": " "}, "Unknown"),
    ({"exclude_columns": "spend,shop"}, "spend,shop"),
    ({"include_columns": "y"}, "target"),
    ({"exclude_columns": "y"}, "target"),
    ({"include_columns": "shop", "exclude_columns": "shop"}, "both"),
    ({"include_columns": "country", "exclude_columns": "country"}, "both"),
    ({"exclude_columns": USED}, "no usable feature"),
])
def test_wrong_choices_are_refused(path, fields, message):
    response = post(path, mixed_data(), **fields)

    assert response.status_code == 400
    assert message in response.json()["detail"]


def test_can_change_says_whether_the_change_is_accepted():
    df = mixed_data().assign(
        event_id=pd.date_range("2024-01-01", periods=ROWS).astype(str),
        client_id=[None] * ROWS,
        phone=[f"+91 {number}" for number in range(ROWS)],
        few=uuids(15) + [None] * (ROWS - 15),
    )
    df["Unnamed: 20"] = range(ROWS)
    _, columns = get_plan(df)

    for name, column in columns.items():
        field = "exclude_columns" if column["used"] else "include_columns"
        response = post("plan", df, **{field: name})
        assert response.status_code == (200 if column["can_change"] else 400), name
        if column["can_change"]:
            _, changed = get_plan(df, **{field: name})
            assert changed[name]["used"] is not column["used"]
            assert changed[name]["can_change"]


def test_names_with_commas_and_spaces_work():
    df = mixed_data().rename(columns={"shop": "shop, main", "customer_id": "id, customer"})
    df[" zone "] = np.arange(ROWS) % 4

    _, columns = get_plan(
        df, include_columns="id, customer", exclude_columns=["shop, main", " zone "]
    )

    assert columns["id, customer"]["user_choice"] == "included"
    assert columns["shop, main"]["user_choice"] == columns[" zone "]["user_choice"] == "excluded"


# Warnings for the page

def test_general_warnings_leave_out_only_the_reviews():
    values = [str(number) for number in range(ROWS)]
    values[3] = "unknown"
    plan, _ = get_plan(make_data(position=values, shop=uuids(10) * (ROWS // 10)))

    reviews = [text for text in plan["warnings"] if text not in plan["general_warnings"]]
    assert len(reviews) == 2
    assert reviews == [about("position", plan["warnings"])[1], about("shop", plan["warnings"])[0]]
    assert len(about("position", plan["general_warnings"])) == 1


# One selection for everything

def test_all_operations_use_the_same_choices_and_prediction_needs_only_them():
    df = mixed_data()
    choices = {"include_columns": ["customer_id"], "exclude_columns": ["shop", "zip_code"]}
    expected = ["spend", "customer_id", "id_verified", "position", "joined"]

    bodies = {path: post(path, df, **choices).json() for path in OPERATIONS}

    for path, used in OPERATIONS.items():
        assert used(bodies[path]) == expected, path
    saved = bodies["save-model"]["saved_model"]
    assert saved["excluded_columns"] == bodies["compare-models"]["comparison"]["excluded_columns"]

    def predict(data):
        response = client.post(
            "/datasets/predict",
            files={"file": ("n.csv", data.to_csv(index=False).encode(), "text/csv")},
            data={"model_id": saved["model_id"]},
        )
        return response.status_code, response.json()

    status, only_needed = predict(df[expected])
    _, whole_file = predict(df)
    assert status == 200
    assert only_needed["result"]["predictions"] == whole_file["result"]["predictions"]
    assert only_needed["result"]["warnings"] == whole_file["result"]["warnings"] == []
    status, refused = predict(df[expected].drop(columns="customer_id"))
    assert status == 400 and "customer_id" in refused["detail"]


def test_every_preparation_while_saving_gets_the_choices(monkeypatch):
    calls = []
    original = trainer.select_features

    def spy(df, target_column, include_columns=None, exclude_columns=None):
        calls.append((include_columns, exclude_columns))
        return original(df, target_column, include_columns, exclude_columns)

    monkeypatch.setattr(trainer, "select_features", spy)
    predictor.save_best_model(
        mixed_data(), "y", include_columns=["customer_id"], exclude_columns=["shop"]
    )

    assert calls == [(["customer_id"], ["shop"])] * 2


def test_result_is_json_safe_and_input_unchanged():
    df = mixed_data()
    original = df.copy()

    json.dumps(trainer.train_baseline_model(
        df, "y", include_columns=["customer_id"], exclude_columns=["shop"]
    ), allow_nan=False)

    pd.testing.assert_frame_equal(df, original)
