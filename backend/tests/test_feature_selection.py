"""Identifiers must not mislead the model, whatever their column is called."""

import uuid

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import services.model_trainer as trainer
import services.predictor as predictor
from main import app
from services.training_planner import plan_training

client = TestClient(app)
ROWS = 200


@pytest.fixture(autouse=True)
def model_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(predictor, "MODEL_DIR", tmp_path)
    return tmp_path


def uuids(count):
    return [str(uuid.UUID(int=number * 7919 + 1)) for number in range(count)]


def make_data(**columns):
    """Return data where spend decides the target, plus the given columns."""
    spend = np.random.default_rng(0).normal(50, 10, ROWS).round(2)
    return pd.DataFrame({"spend": spend, **columns, "y": np.where(spend > 50, "high", "low")})


def plan_column(name, values, **changes):
    """Return the plan for one extra column, and the warnings that name it."""
    plan = plan_training(make_data(**{name: values}).assign(**changes), "y")
    column = next(item for item in plan["columns"] if item["column_name"] == name)
    return column, [text for text in plan["warnings"] if text.startswith(f"{name}:")]


def assert_plain_feature(name, values):
    column, warnings = plan_column(name, values)
    assert column["used"]
    assert (column["needs_review"], column["review_reason"]) == (False, None)
    assert warnings == []


def assert_reviewed_feature(name, values):
    """The column is used, and exactly one warning repeats the plan's reason."""
    column, warnings = plan_column(name, values)
    assert column["used"] and column["needs_review"]
    assert len(warnings) == 1
    assert warnings[0].lower() == f"{name}: {column['review_reason']}".lower()
    return column["review_reason"]


# Rule a: likely identifiers

def test_unique_uuids_are_excluded_under_any_name():
    column, warnings = plan_column("reference", uuids(ROWS))

    assert (column["role"], column["used"]) == ("identifier", False)
    assert "UUID" in column["reason"]
    assert column["needs_review"] is False
    assert warnings == []


def test_a_few_unique_uuids_are_excluded_too():
    column, _ = plan_column("reference", uuids(15) + [None] * (ROWS - 15))

    assert column["role"] == "identifier"


def test_uuids_with_one_repeat_stay_excluded_and_cannot_be_included():
    """31 UUIDs with 30 different values: too many to be categories."""
    column, warnings = plan_column("reference", uuids(30) + uuids(1) + [None] * (ROWS - 31))

    assert (column["role"], column["used"], column["can_change"]) == ("identifier", False, False)
    assert warnings == []


# Rule b: identifier names, and the two-value exception

@pytest.mark.parametrize("values", [
    [number % 9 for number in range(ROWS)],
    list(range(ROWS)),
])
def test_identifier_names_are_excluded_even_when_values_repeat(values):
    column, warnings = plan_column("customer_id", values)

    assert (column["role"], column["used"]) == ("identifier", False)
    assert warnings == []


@pytest.mark.parametrize("name, values", [
    ("id_verified", [True, False] * (ROWS // 2)),
    ("id_verified", [0, 1] * (ROWS // 2)),
    ("client_id", ["a7", "b9"] + [None] * (ROWS - 2)),
    ("client_id", [5, 90] + [None] * (ROWS - 2)),
    ("client_id", ["a7", "b9", None, None] * (ROWS // 4)),
    ("id_checked", [True, False, None, None] * (ROWS // 4)),
])
def test_identifier_names_with_two_values_are_used_without_a_warning(name, values):
    assert_plain_feature(name, values)


@pytest.mark.parametrize("values", [
    [7] * ROWS, ["a7"] * 5 + [None] * (ROWS - 5), ["a7"] + [None] * (ROWS - 1), [None] * ROWS,
])
def test_constant_columns_with_identifier_names_stay_excluded(values):
    column, warnings = plan_column("client_id", values)

    assert (column["role"], column["used"]) == ("constant", False)
    assert warnings == []


def test_two_repeated_uuids_are_reviewed_because_of_their_values():
    assert "identifiers" in assert_reviewed_feature("store_uuid", uuids(2) * (ROWS // 2))


def test_exception_counts_the_values_that_the_model_sees():
    """Only two of these IDs have a target, so the model sees a two-value column."""
    values = ["a7", "b9"] * 50 + [f"c{number}" for number in range(100)]
    target = np.where(np.arange(ROWS) < 100, np.where(np.arange(ROWS) % 3, "x", "z"), None)

    column, _ = plan_column("client_id", values, y=target)

    assert column["used"]


# Rule c: the older rules

@pytest.mark.parametrize("repeat", [False, True])
def test_codes_are_free_text_and_the_reason_mentions_codes(repeat):
    codes = [f"AB{number}" for number in range(101, 101 + ROWS)]
    if repeat:
        codes[1] = codes[0]

    column, warnings = plan_column("reference", codes)

    assert (column["role"], column["used"]) == ("free_text", False)
    assert "code" in column["reason"]
    assert warnings == []


def test_ordinary_free_text_does_not_mention_codes():
    column, _ = plan_column("note", [f"note number {number}" for number in range(ROWS)])

    assert (column["role"], column["reason"]) == ("free_text", "Too many different text values.")


@pytest.mark.parametrize("name, values, role", [
    ("country", ["India"] * ROWS, "constant"),
    ("slot", [f"{number % 24:02d}:{number % 60:02d}" for number in range(ROWS)], "time"),
    ("Unnamed: 0", range(ROWS), "row_numbers"),
])
def test_older_exclusions_are_unchanged(name, values, role):
    column, warnings = plan_column(name, values)

    assert (column["role"], column["used"], column["needs_review"]) == (role, False, False)
    assert warnings == []


# Rule d: possible identifiers

@pytest.mark.parametrize("name", ["position", "token_count"])
def test_consecutive_numbers_are_used_with_one_warning(name):
    assert "row numbers" in assert_reviewed_feature(name, range(1, ROWS + 1))


def test_shuffled_row_numbers_are_reviewed():
    values = np.random.default_rng(1).permutation(ROWS)

    assert "row numbers" in assert_reviewed_feature("position", values)


def test_row_numbers_with_blank_cells_are_reviewed_once():
    values = np.arange(float(ROWS))
    values[[0, 40, 41]] = np.nan

    assert "row numbers" in assert_reviewed_feature("position", values)


def test_consecutive_numbers_in_a_mostly_blank_column_are_reviewed():
    values = np.full(ROWS, np.nan)
    values[:30] = np.arange(30)

    assert "row numbers" in assert_reviewed_feature("position", values)


def test_rows_without_a_target_do_not_hide_row_numbers():
    """Without the unlabelled rows, the numbers would be 0, 2, 4 and so on."""
    target = np.where(np.arange(ROWS) % 2, None, np.where(np.arange(ROWS) % 3, "a", "b"))

    column, warnings = plan_column("position", range(ROWS), y=target)

    assert column["used"] and column["needs_review"]
    assert len(warnings) == 1


def test_repeated_uuids_are_used_with_advice_to_remove_them():
    reason = assert_reviewed_feature("reference", uuids(10) * (ROWS // 10))

    assert "look like identifiers" in reason
    assert "Remove" in reason


def test_a_few_unique_codes_are_reviewed():
    values = [f"AB{number}" for number in range(101, 116)] + [None] * (ROWS - 15)

    assert "look like identifiers" in assert_reviewed_feature("reference", values)


# Measurements are not identifiers

@pytest.mark.parametrize("name, values", [
    ("income", np.random.default_rng(2).permutation(ROWS) * 37 + 1000),
    ("distance", np.random.default_rng(3).normal(size=ROWS)),
    ("token_count", np.random.default_rng(4).integers(1, 5000, ROWS)),
    ("grade", [f"T{number % 5}" for number in range(ROWS)]),
])
def test_measurements_and_categories_are_used_without_a_warning(name, values):
    assert_plain_feature(name, values)


# Warnings about other problems stay separate

def test_other_warnings_are_kept_beside_the_review_warning():
    values = [str(number) for number in range(1, ROWS + 1)]
    values[9] = "unknown"

    _, warnings = plan_column("position", values)

    assert warnings == [
        "position: 1 cell(s) are not numbers and are treated as blank. The first is in data row 10.",
        "position: looks like row numbers. Remove it if it is not a real measurement.",
    ]


def test_infinite_value_warning_is_unchanged():
    values = np.random.default_rng(5).normal(size=ROWS)
    values[3] = np.inf

    _, warnings = plan_column("ratio", values)

    assert warnings == ["ratio: 1 infinite value(s) are treated as blank."]


# One selection for everything

def mixed_data():
    numbers = np.arange(ROWS)
    return make_data(
        reference=uuids(ROWS),
        shop=uuids(10) * (ROWS // 10),
        customer_id=numbers % 9,
        id_verified=numbers % 2 == 0,
        ticket_code=[f"AB{number}" for number in range(101, 101 + ROWS)],
        position=np.random.default_rng(6).permutation(ROWS),
        joined=pd.date_range("2024-01-01", periods=ROWS).astype(str),
        country=["India"] * ROWS,
        zip_code=np.array([90210, 10001])[numbers % 2],
    )


USED = ["spend", "shop", "id_verified", "position", "joined", "zip_code"]
EXCLUDED = {
    "reference": "identifier", "customer_id": "identifier", "ticket_code": "free_text",
    "country": "constant",
}


def test_select_features_decides_every_column_without_changing_the_data():
    df = mixed_data()
    original = df.copy()

    decisions = trainer.select_features(df, "y")["columns"]

    assert [item["column_name"] for item in decisions] == list(df.columns)
    assert [item["column_name"] for item in decisions if item["used"]] == USED
    for item in decisions:
        assert item["role"] and item["reason"]
        assert item["needs_review"] == (item["review_reason"] is not None)
    assert [item["column_name"] for item in decisions if item["needs_review"]] == ["shop", "position"]
    pd.testing.assert_frame_equal(df, original)


def test_plan_shows_the_decisions_of_select_features():
    df = mixed_data()
    decisions = trainer.select_features(df, "y")["columns"]

    for shown, decided in zip(plan_training(df, "y")["columns"], decisions, strict=True):
        assert {key: shown[key] for key in decided if key in shown} == {
            key: decided[key] for key in decided if key in shown
        }
        assert {"role", "used", "reason", "needs_review", "review_reason"} <= set(shown)


def test_all_four_operations_select_the_same_columns(model_folder):
    def post(path, text, **data):
        response = client.post(
            f"/datasets/{path}", files={"file": ("d.csv", text.encode(), "text/csv")}, data=data,
        )
        assert response.status_code == 200, response.text
        return response.json()

    df = mixed_data()
    text = df.to_csv(index=False)
    plan = post("plan", text, target_column="y")["plan"]
    trained = post("train-baseline", text, target_column="y")["training"]
    compared = post("compare-models", text, target_column="y")["comparison"]
    saved = post("save-model", text, target_column="y")["saved_model"]

    assert [item["column_name"] for item in plan["columns"] if item["used"]] == USED
    assert trained["features_used"] == compared["features_used"] == saved["required_columns"] == USED
    planned = [
        {key: item[key] for key in ("column_name", "role", "reason")}
        for item in plan["columns"] if not item["used"] and item["role"] != "target"
    ]
    assert {item["column_name"]: item["role"] for item in planned} == EXCLUDED
    assert trained["excluded_columns"] == planned
    assert compared["excluded_columns"] == planned
    assert saved["excluded_columns"] == planned

    reviews = [text for text in plan["warnings"] if text.startswith(("shop:", "position:"))]
    assert len(reviews) == 2
    for result in (trained, compared, saved):
        assert set(reviews) <= set(result["warnings"])

    # The saved model expects exactly the selected columns, and knows the others.
    schema = joblib.load(model_folder / f"{saved['model_id']}.joblib")["schema"]
    assert schema["features"] == USED
    assert set(schema["unused_columns"]) == {"y", *EXCLUDED}
    only_used = post("predict", df[USED].to_csv(index=False), model_id=saved["model_id"])["result"]
    everything = post("predict", text, model_id=saved["model_id"])["result"]
    assert only_used["predictions"] == everything["predictions"]
