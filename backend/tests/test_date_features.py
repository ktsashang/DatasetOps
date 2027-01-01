"""Dates are used in training, and prediction reads them in exactly the same way."""

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import services.model_trainer as trainer
import services.predictor as predictor
from main import app
from services.date_features import DATE_FORMATS, DateParts, find_date_format
from services.model_comparer import compare_models
from services.training_planner import plan_training

client = TestClient(app)
ROWS = 300
# How each format writes a date, and the name that users see.
WRITTEN = {
    "year_first": ("%Y-%m-%d", "year-month-day"),
    "day_first": ("%d/%m/%Y", "day/month/year"),
    "month_first": ("%m/%d/%Y", "month/day/year"),
    "day_month_name": ("%d %b %Y", "5 Jan 2026"),
    "month_name_day": ("%B %d, %Y", "Jan 5, 2026"),
}
SPLIT_NOTE = "split at random"


@pytest.fixture(autouse=True)
def model_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(predictor, "MODEL_DIR", tmp_path)
    return tmp_path


def make_dates(rows=ROWS):
    days = np.random.default_rng(0).integers(0, 1400, rows)
    return pd.Series(pd.Timestamp("2022-01-01") + pd.to_timedelta(days, unit="D"))


def date_data(pattern="%Y-%m-%d", **cells):
    """The month decides the target. Cells are given as row_5="unknown"."""
    dates = make_dates()
    df = pd.DataFrame({
        "joined": dates.dt.strftime(pattern).astype(object),
        "size": np.random.default_rng(1).normal(size=ROWS).round(2),
        "y": np.where(dates.dt.month > 6, "late", "early"),
    })
    for row, value in cells.items():
        df.loc[int(row.removeprefix("row_")), "joined"] = value
    return df


def useful_size():
    """Data where a model can also learn without the dates."""
    return date_data().assign(size=lambda df: (df["y"] == "late") * 1.5)


def post(path, df, **data):
    text = df if isinstance(df, str) else df.to_csv(index=False)
    return client.post(
        f"/datasets/{path}", files={"file": ("d.csv", text.encode(), "text/csv")}, data=data,
    )


def save(df, **data):
    response = post("save-model", df, target_column="y", **data)
    assert response.status_code == 200, response.text
    return response.json()["saved_model"]


def predict(model_id, *dates):
    text = pd.DataFrame({"joined": dates, "size": 0}).to_csv(index=False)
    response = post("predict", text, model_id=model_id)
    assert response.status_code == 200, response.text
    return response.json()["result"]


def plan_column(df, name="joined", **options):
    plan = plan_training(df, "y", **options)
    return plan, next(item for item in plan["columns"] if item["column_name"] == name)


def about(name, warnings):
    return [text for text in warnings if text.startswith(f"{name}:")]


# Every format, in training and prediction

@pytest.mark.parametrize("name", WRITTEN)
def test_every_format_works_in_training_and_prediction(name):
    pattern, label = WRITTEN[name]
    plan, column = plan_column(date_data(pattern))
    assert (column["role"], column["used"], column["can_change"]) == ("date", True, True)
    assert label in column["steps"][0]
    assert about("joined", plan["warnings"]) == []

    saved = save(date_data(pattern))
    assert "joined" in saved["required_columns"]
    # The days are all below 13, so only the saved format can tell their order.
    early, late = (pd.Timestamp(day).strftime(pattern) for day in ("2023-02-11", "2023-11-02"))
    result = predict(saved["model_id"], early, late)

    assert [item["prediction"] for item in result["predictions"]] == ["early", "late"]
    assert result["warnings"] == []
    assert label in result["date_formats"]["joined"]


def test_every_format_is_tested():
    assert set(WRITTEN) == set(DATE_FORMATS)


@pytest.mark.parametrize("name", WRITTEN)
def test_one_row_prediction_matches_the_same_row_in_a_batch(name):
    pattern, _ = WRITTEN[name]
    model_id = save(date_data(pattern))["model_id"]
    days = [pd.Timestamp(day).strftime(pattern) for day in ("2023-03-04", "2023-12-31", "2024-02-29")]

    batch = predict(model_id, *days)["predictions"]
    alone = [predict(model_id, day)["predictions"][0] for day in days]

    assert [item["prediction"] for item in alone] == [item["prediction"] for item in batch]
    assert [item["confidence"] for item in alone] == [item["confidence"] for item in batch]


@pytest.mark.parametrize("name, text, parts", [
    ("year_first", "2026-02-01", [2026, 2, 1, 6]),
    ("year_first", "2026/2/1T10:30:00.5Z", [2026, 2, 1, 6]),
    ("year_first", "2026-02-01 23:59:59+05:30", [2026, 2, 1, 6]),
    ("day_first", "01/02/2026", [2026, 2, 1, 6]),
    ("day_first", "1-2-2026 9:05 PM", [2026, 2, 1, 6]),
    ("month_first", "01/02/2026", [2026, 1, 2, 4]),
    ("day_month_name", "1 February 2026", [2026, 2, 1, 6]),
    ("day_month_name", "01-feb-2026", [2026, 2, 1, 6]),
    ("month_name_day", "Sept 3 2026", [2026, 9, 3, 3]),
    ("year_first", "2024-02-29", [2024, 2, 29, 3]),
    ("day_first", "29/02/2024", [2024, 2, 29, 3]),
])
def test_parts_of_a_date(name, text, parts):
    answer = DateParts(name).fit_transform(pd.DataFrame({"d": [text]}))

    assert answer.tolist() == [parts]


@pytest.mark.parametrize("name, text", [
    ("year_first", "2023-02-29"), ("year_first", "2024-02-30"), ("day_first", "29/02/2023"),
    ("day_first", "03/25/2026"), ("month_first", "25/03/2026"), ("year_first", "01/02/2026"),
    ("day_month_name", "1 Foo 2026"), ("day_month_name", "1 Marble 2026"), ("year_first", "unknown"),
    ("year_first", "2024-01-01 maybe"), ("year_first", None), ("year_first", ""),
])
def test_blank_and_invalid_dates_are_missing(name, text):
    answer = DateParts(name).fit_transform(pd.DataFrame({"d": [text]}))

    assert np.isnan(answer).all() and answer.shape == (1, 4)


def test_native_datetimes_are_used_too():
    df = date_data().assign(joined=make_dates())
    _, column = plan_column(df)
    model_id = predictor.save_best_model(df, "y")["model_id"]

    rows = pd.DataFrame({"joined": [pd.Timestamp("2023-11-02"), pd.NaT], "size": [0.0, 0.0]})
    result = predictor.predict_rows(model_id, rows)

    assert column["used"]
    assert result["predictions"][0]["prediction"] == "late"
    assert result["warnings"] == ["joined: 1 blank value(s) filled using the training data."]


# Learning from dates

def test_month_target_beats_simple_guess():
    result = compare_models(date_data(), "y")

    assert result["best_model"] != "simple_guess"
    assert result["test_metrics"]["balanced_accuracy"] > 0.95
    assert result["simple_guess_metrics"]["balanced_accuracy"] == 0.5


@pytest.mark.parametrize("path", ["plan", "train-baseline", "compare-models", "save-model"])
def test_a_file_with_only_dates_works(path):
    assert post(path, date_data()[["joined", "y"]], target_column="y").status_code == 200


def test_fills_are_learned_from_training_rows_only():
    """Test rows with extreme years must not change what blank dates become."""
    df = date_data(row_0=None)
    prepared = trainer.prepare_training_data(df, "y")
    x_train, x_test, y_train, _ = trainer.split_data(prepared)
    pipeline = trainer._build_pipeline(
        "passthrough", prepared["numeric"], prepared["categorical"], prepared["dates"]
    ).fit(x_train, y_train)

    fill = pipeline.named_steps["prepare"].named_transformers_["date_0"].named_steps["fill"]
    expected = pd.to_datetime(x_train["joined"]).dt.year.median()
    assert fill.statistics_[0] == expected


def test_users_can_leave_dates_out():
    plan, column = plan_column(date_data(), exclude_columns=["joined"])

    assert (column["role"], column["user_choice"]) == ("user_excluded", "excluded")
    assert about("joined", plan["warnings"]) == []
    assert not any(SPLIT_NOTE in text for text in plan["warnings"])


def test_date_with_an_identifier_name_can_be_included():
    df = date_data().rename(columns={"joined": "event_id"})
    _, left_out = plan_column(df, "event_id")
    _, included = plan_column(df, "event_id", include_columns=["event_id"])

    assert (left_out["role"], left_out["used"], left_out["can_change"]) == ("identifier", False, True)
    assert left_out["blocked_reason"] is None
    assert (included["role"], included["used"], included["needs_review"]) == ("date", True, True)


# Blank and invalid dates

def test_invalid_training_dates_are_blank_with_a_warning():
    plan, column = plan_column(date_data(row_5="2024-02-30", row_9="unknown", row_11=None))

    assert column["used"]
    assert about("joined", plan["warnings"]) == [
        "joined: 2 cell(s) are not valid dates written as year-month-day and are treated as "
        "blank. The first is in data row 6."
    ]
    assert post("save-model", date_data(row_5="2024-02-30", row_11=None), target_column="y").status_code == 200


def test_none_is_blank_in_a_date_column_with_an_invalid_date():
    df = date_data(row_5="2024-02-30", **{f"row_{row}": "None" for row in range(20, 70)})
    plan = post("plan", df, target_column="y").json()["plan"]

    assert next(c for c in plan["columns"] if c["column_name"] == "joined")["used"]
    assert about("joined", plan["warnings"])[0].startswith("joined: 1 cell(s)")


def test_text_with_few_dates_is_not_a_date_column():
    values = ["2024-01-01", "soon", "later"] * (ROWS // 3)
    _, column = plan_column(date_data().assign(joined=values))

    assert column["role"] == "category"


def test_prediction_fills_blank_and_invalid_dates_with_a_warning():
    model_id = save(date_data())["model_id"]

    result = predict(model_id, "2023-11-02", "2023-01-02", "2023-02-30", None, "None")

    assert result["warnings"] == [
        "joined: 2 blank value(s) filled using the training data.",
        "joined: 1 cell(s) are not valid dates written as year-month-day and were treated as blank.",
    ]
    answers = [(item["prediction"], item["confidence"]) for item in result["predictions"]]
    assert answers[2] == answers[3] == answers[4]


def test_prediction_is_refused_when_more_than_half_do_not_fit():
    model_id = save(date_data("%d/%m/%Y"))["model_id"]

    half = predict(model_id, "11/02/2023", "2023-02-11", None, None)
    assert len(about("joined", half["warnings"])) == 2
    for dates in (["2023-02-11"], ["11/02/2023", "2023-02-11", "unknown"], ["02/25/2023", None, None]):
        rows = pd.DataFrame({"joined": dates, "size": 0})
        response = post("predict", rows, model_id=model_id)
        assert response.status_code == 400
        assert "joined" in response.json()["detail"]
        assert "day/month/year" in response.json()["detail"]


def test_only_blank_dates_are_filled_and_not_refused():
    model_id = save(date_data())["model_id"]

    assert len(predict(model_id, None, None)["predictions"]) == 2


def test_models_without_dates_report_no_date_formats():
    model_id = save(useful_size(), exclude_columns="joined")["model_id"]

    assert predict(model_id, "2023-01-02")["date_formats"] == {}


# Day and month order

def small_days(pattern):
    """Dates whose day is never above 12, so the order cannot be seen."""
    dates = make_dates()
    dates = dates.map(lambda day: day.replace(day=day.day % 12 + 1))
    return date_data().assign(joined=dates.dt.strftime(pattern))


def test_ambiguous_order_is_read_day_first_and_warned_about():
    plan, column = plan_column(small_days("%d/%m/%Y"))

    assert "day/month/year" in column["steps"][0]
    for key in ("warnings", "general_warnings"):
        texts = about("joined", plan[key])
        assert len(texts) == 1
        assert "day/month/year" in texts[0] and "month/day/year" in texts[0]


@pytest.mark.parametrize("pattern, wrong, other", [
    ("%d/%m/%Y", "03/25/2026", "month/day/year"),
    ("%m/%d/%Y", "25/03/2026", "day/month/year"),
])
def test_values_that_fit_only_the_other_order_are_named(pattern, wrong, other):
    plan, _ = plan_column(date_data(pattern, row_5=wrong, row_6="unknown"))

    texts = about("joined", plan["warnings"])
    assert len(texts) == 1
    assert "2 cell(s)" in texts[0]
    assert f"1 of them would fit {other}" in texts[0]


def test_prediction_names_values_that_fit_only_the_other_order():
    model_id = save(date_data("%d/%m/%Y"))["model_id"]

    warnings = predict(model_id, "11/02/2023", "12/02/2023", "03/25/2023")["warnings"]

    assert "1 of them would fit month/day/year" in warnings[0]


def test_the_same_day_and_month_is_not_ambiguous():
    df = date_data().assign(joined=["01/01/2024", "02/02/2024", "03/03/2024"] * (ROWS // 3))

    assert about("joined", plan_column(df)[0]["warnings"]) == []


def test_format_is_decided_once_for_every_fold():
    """Only one row shows the order, so most folds could not see it by themselves."""
    df = small_days("%m/%d/%Y")
    df.loc[0, "joined"] = "12/25/2024"

    assert trainer.prepare_training_data(df, "y")["dates"] == {"joined": "month_first"}
    assert "month/day/year" in compare_and_plan(df)


def compare_and_plan(df):
    compare_models(df, "y")
    return plan_column(df)[1]["steps"][0]


# Columns that stay blocked

@pytest.mark.parametrize("values, role, message", [
    ([f"{number % 24:02d}:{number % 60:02d}" for number in range(ROWS)], "time", "times"),
    (["10:30", "11:45 AM"] * (ROWS // 2), "time", "times"),
    (["2024-01-01", "15/02/2024"] * (ROWS // 2), "date", "more than one format"),
    ([f"2024-01-01 {number % 24:02d}:30" for number in range(ROWS)], "constant", "same day"),
    (["2024-01-01"] * ROWS, "constant", "only one value"),
])
def test_blocked_columns_give_their_reason(values, role, message):
    df = date_data().assign(joined=values)
    _, column = plan_column(df)
    response = post("plan", df, target_column="y", include_columns="joined")

    assert (column["role"], column["used"], column["can_change"]) == (role, False, False)
    assert message in column["reason"]
    assert response.status_code == 400 and message in response.json()["detail"]


# The plan

def test_plan_shows_the_date_steps_and_counts_four_inputs():
    with_dates, column = plan_column(date_data())
    without, _ = plan_column(date_data(), exclude_columns=["joined"])

    assert column["steps"] == [
        "Read as year-month-day and split into year, month, day and weekday.",
        "Fill blanks with the median.",
        "Scale so that large numbers do not dominate.",
    ]
    assert with_dates["model_inputs"] == without["model_inputs"] + 4


@pytest.mark.parametrize("path, result", [
    ("plan", "plan"), ("train-baseline", "training"),
    ("compare-models", "comparison"), ("save-model", "saved_model"),
])
def test_random_split_is_explained_only_when_a_date_is_used(path, result):
    dated = post(path, date_data(), target_column="y").json()[result]["warnings"]
    undated = post(path, date_data(), target_column="y", exclude_columns="joined").json()

    assert sum(SPLIT_NOTE in text and "future" in text for text in dated) == 1
    assert SPLIT_NOTE not in str(undated)


# Saved models

def test_only_models_with_dates_save_a_format(model_folder):
    def schema(**data):
        return joblib.load(model_folder / f"{save(useful_size(), **data)['model_id']}.joblib")["schema"]

    assert schema()["dates"] == {"joined": "year_first"}
    assert "dates" not in schema(exclude_columns="joined")


@pytest.fixture
def without_date_support(monkeypatch):
    """Train as the app did before it could use dates."""
    def train(df):
        with monkeypatch.context() as patch:
            patch.setattr(trainer, "find_date_format", lambda column: None)
            return save(df)
    return train


@pytest.mark.parametrize("has_schema", [True, False])
def test_older_model_still_ignores_its_date_column(without_date_support, model_folder, has_schema):
    saved = without_date_support(useful_size())
    assert saved["required_columns"] == ["size"]
    if not has_schema:
        path = model_folder / f"{saved['model_id']}.joblib"
        contents = joblib.load(path)
        del contents["schema"]
        joblib.dump(contents, path)

    result = predict(saved["model_id"], "2023-11-02", "not a date")

    assert [item["prediction"] for item in result["predictions"]] == ["early", "early"]
    assert (result["warnings"], result["date_formats"]) == ([], {})


def test_older_model_that_used_dates_as_categories_still_works(without_date_support):
    values = ["2024-01-05", "2024-08-05"] * (ROWS // 2)
    values[0] = "unknown"
    df = date_data().assign(joined=values, y=["early", "late"] * (ROWS // 2))
    saved = without_date_support(df)
    assert "joined" in saved["required_columns"]

    result = predict(saved["model_id"], "2024-01-05", "2024-08-05")

    assert [item["prediction"] for item in result["predictions"]] == ["early", "late"]
    assert result["warnings"] == []


def test_find_date_format_needs_enough_dates():
    good = ["2024-01-01", "2024-03-02"] * 9

    assert find_date_format(pd.Series([*good, "x", "y"])) == "year_first"
    assert find_date_format(pd.Series([*good, "x", "y", "z"])) is None
    assert find_date_format(pd.Series([None, None], dtype=object)) is None


# A plan without usable columns

def test_plan_error_lists_the_columns_when_only_identifiers_are_left():
    df = pd.DataFrame({
        "customer_id": np.arange(ROWS) % 9, "country": "India", "y": ["a", "b"] * (ROWS // 2),
    })
    response = post("plan", df, target_column="y")
    body = response.json()

    assert response.status_code == 400
    assert body["detail"] == "Cannot train: no usable feature columns."
    columns = {item["column_name"]: item for item in body["columns"]}
    assert list(columns) == ["customer_id", "country", "y"]
    assert columns["customer_id"]["can_change"] and not columns["country"]["can_change"]
    complete = plan_training(df, "y", include_columns=["customer_id"])["columns"]
    assert set(columns["y"]) == set(complete[0])
    assert post("plan", df, target_column="y", include_columns="customer_id").status_code == 200
    for path in ("train-baseline", "compare-models", "save-model"):
        assert post(path, df, target_column="y").json() == {"detail": body["detail"]}
