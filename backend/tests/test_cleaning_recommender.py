import json
from copy import deepcopy
from datetime import datetime
from io import StringIO

import pandas as pd
import pytest

from services.cleaning_recommender import recommend_missing_value_treatment


def _recommendation(df, **kwargs):
    return recommend_missing_value_treatment(df, **kwargs)["recommendations"][0]


def test_numerical_column_receives_median_recommendation():
    result = _recommendation(pd.DataFrame({"score": [1, 10, None, 100]}))

    assert result["recommended_action"] == "impute"
    assert result["recommended_strategy"] == "median"
    assert "less sensitive to extreme values" in result["reason"]
    assert result["requires_human_approval"] is True


def test_complex_column_receives_specialized_review():
    result = _recommendation(
        pd.DataFrame({"measurement": [1 + 2j, None, 3 + 4j]})
    )

    assert result["recommended_action"] == "review"
    assert result["recommended_strategy"] == "specialized_review"


def test_categorical_column_receives_mode_recommendation():
    result = _recommendation(
        pd.DataFrame({"city": ["Oslo", "Oslo", "Lima", None]})
    )

    assert result["recommended_action"] == "impute"
    assert result["recommended_strategy"] == "mode"
    assert "most frequently occurring observed category" in result["reason"]


def test_boolean_column_receives_mode_recommendation():
    result = _recommendation(pd.DataFrame({"enabled": [True, True, False, None]}))

    assert result["recommended_action"] == "impute"
    assert result["recommended_strategy"] == "mode"


def test_column_without_missing_values_is_excluded():
    result = recommend_missing_value_treatment(
        pd.DataFrame({"present": [1, 2], "missing": [1, None]})
    )

    assert [item["column_name"] for item in result["recommendations"]] == ["missing"]
    assert result["missing_columns_count"] == 1


def test_all_null_column_receives_manual_review():
    result = _recommendation(pd.DataFrame({"empty": [None, None]}))

    assert result["recommended_action"] == "review"
    assert result["recommended_strategy"] == "manual_review"
    assert "no observed values" in result["reason"].lower()


def test_column_at_high_missingness_threshold_receives_manual_review():
    result = _recommendation(
        pd.DataFrame({"value": [1, None]}),
    )

    assert result["missing_percentage"] == 50.0
    assert result["recommended_strategy"] == "manual_review"


def test_column_below_high_missingness_threshold_uses_normal_strategy():
    result = _recommendation(
        pd.DataFrame({"value": [1, 2, 3, None]}),
    )

    assert result["missing_percentage"] == 25.0
    assert result["recommended_strategy"] == "median"


def test_target_with_missing_values_is_never_automatically_imputed():
    result = _recommendation(
        pd.DataFrame({"label": ["yes", None, "no"]}),
        target_column="label",
    )

    assert result["column_role"] == "target"
    assert result["recommended_action"] == "review"
    assert result["recommended_strategy"] == "review_missing_target"
    assert result["requires_human_approval"] is True


def test_missing_target_name_raises_value_error():
    with pytest.raises(ValueError, match="does not exist"):
        recommend_missing_value_treatment(
            pd.DataFrame({"feature": [1, None]}),
            target_column="label",
        )


def test_duplicate_target_names_raise_value_error():
    df = pd.DataFrame([[1, 2]], columns=["label", "label"])

    with pytest.raises(ValueError, match="ambiguous"):
        recommend_missing_value_treatment(df, target_column="label")


def test_native_datetime_column_receives_specialized_review():
    result = _recommendation(
        pd.DataFrame(
            {"date": [datetime(2026, 1, 15), None, datetime(2026, 3, 25)]}
        )
    )

    assert result["recommended_strategy"] == "specialized_review"
    assert result["recommended_action"] == "review"


def test_mixed_type_column_receives_specialized_review():
    df = pd.DataFrame({"mixed": pd.Series([1, "two", None], dtype=object)})
    result = _recommendation(df)

    assert result["recommended_strategy"] == "specialized_review"
    assert result["recommended_action"] == "review"


def test_empty_dataframe_returns_valid_empty_results():
    result = recommend_missing_value_treatment(pd.DataFrame())

    assert result == {
        "total_rows": 0,
        "total_columns": 0,
        "missing_columns_count": 0,
        "recommendations": [],
    }


def test_duplicate_non_target_names_are_processed_positionally():
    df = pd.DataFrame(
        [[1, "north"], [None, None], [3, "north"], [4, "south"]],
        columns=["value", "value"],
    )
    result = recommend_missing_value_treatment(df)

    assert [item["column_index"] for item in result["recommendations"]] == [0, 1]
    assert [item["recommended_strategy"] for item in result["recommendations"]] == [
        "median",
        "mode",
    ]


def test_dataframe_remains_unchanged():
    df = pd.DataFrame({"number": [1, None, 3], "category": ["a", None, "a"]})
    before = deepcopy(df)

    recommend_missing_value_treatment(df)

    pd.testing.assert_frame_equal(df, before)


def test_results_are_json_serializable():
    result = recommend_missing_value_treatment(
        pd.DataFrame({"number": [1, None], "category": ["secret", None]})
    )

    encoded = json.dumps(result)

    assert "secret" not in encoded


@pytest.mark.parametrize("threshold", [0, -0.1, 1.01, float("nan"), float("inf")])
def test_invalid_missingness_thresholds_raise_value_error(threshold):
    with pytest.raises(ValueError, match="high_missing_threshold"):
        recommend_missing_value_treatment(
            pd.DataFrame({"value": [1, None]}),
            high_missing_threshold=threshold,
        )


def test_identifier_column_with_missing_values_requires_review():
    result = _recommendation(
        pd.DataFrame({"customer_id": [101, None, 103, 104]})
    )

    assert result["recommended_action"] == "review"
    assert result["recommended_strategy"] == "review_identifier"
    assert "identifier" in result["reason"].lower()
    assert result["requires_human_approval"] is True


def test_categorical_column_with_tied_modes_requires_review():
    result = _recommendation(
        pd.DataFrame({"category": ["a", "b", "a", "b", None]})
    )

    assert result["recommended_action"] == "review"
    assert result["recommended_strategy"] == "manual_review"
    assert "insufficient evidence" in result["reason"]


def test_date_strings_loaded_from_csv_receive_specialized_review():
    df = pd.read_csv(
        StringIO("date\n2026-01-15\n2026-02-20\nNA\n2026-03-25\n")
    )
    result = _recommendation(df)

    assert result["recommended_action"] == "review"
    assert result["recommended_strategy"] == "specialized_review"


def test_object_boolean_values_with_missing_entry_use_mode():
    values = pd.Series([True, True, False, None], dtype=object)
    result = _recommendation(pd.DataFrame({"flag": values}))

    assert result["recommended_action"] == "impute"
    assert result["recommended_strategy"] == "mode"


def test_empty_target_column_is_reviewed_as_target_first():
    result = _recommendation(
        pd.DataFrame({"label": [None, None]}),
        target_column="label",
    )

    assert result["column_role"] == "target"
    assert result["recommended_action"] == "review"
    assert result["recommended_strategy"] == "review_missing_target"


@pytest.mark.parametrize(
    "values",
    [
        ["Monday", "Tuesday", "Monday", None],
        ["January", "February", "January", None],
    ],
)
def test_weekday_and_month_names_receive_mode_recommendations(values):
    result = _recommendation(pd.DataFrame({"period": values}))

    assert result["recommended_strategy"] == "mode"


def test_object_mixed_time_zones_receive_specialized_review():
    values = pd.Series(
        [
            pd.Timestamp("2026-01-15 12:00", tz="UTC"),
            pd.Timestamp("2026-02-20 12:00", tz="US/Eastern"),
            None,
        ],
        dtype=object,
    )
    result = _recommendation(pd.DataFrame({"timestamp": values}))

    assert result["recommended_strategy"] == "specialized_review"
    assert result["recommended_action"] == "review"


def test_repeated_customer_id_is_reviewed_as_identifier():
    result = _recommendation(
        pd.DataFrame({"customer_id": [101, 101, 102, None]})
    )

    assert result["recommended_strategy"] == "review_identifier"
    assert result["recommended_action"] == "review"


def test_mixed_time_zones_receive_specialized_review():
    values = [
        "2026-01-15T12:00:00+05:30",
        "2026-02-20T12:00:00+00:00",
        None,
    ]
    result = _recommendation(pd.DataFrame({"timestamp": values}))

    assert result["recommended_strategy"] == "specialized_review"
    assert result["recommended_action"] == "review"


def test_day_first_slash_dates_receive_specialized_review():
    result = _recommendation(
        pd.DataFrame({"date": ["15/01/2026", "20/02/2026", None]})
    )

    assert result["recommended_strategy"] == "specialized_review"
    assert result["recommended_action"] == "review"