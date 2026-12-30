import pandas as pd
import pytest

from services.target_analyzer import analyze_target


def test_analyze_target_raises_for_unknown_column():
    with pytest.raises(ValueError, match="does not exist"):
        analyze_target(pd.DataFrame({"label": [0, 1]}), "unknown")


def test_one_distinct_value_is_unusable_and_warned():
    result = analyze_target(
        pd.DataFrame({"label": [1, 1, None]}),
        "label",
    )

    assert result == {
        "task_type": "unusable",
        "total_rows": 3,
        "missing_target_count": 1,
        "unique_count": 1,
        "smallest_class_percentage": None,
        "warnings": [
            "Target contains missing values.",
            "Target has fewer than two distinct values and is unusable.",
            "Target has fewer than 50 labelled rows.",
        ],
    }


def test_boolean_target_is_classification_and_reports_imbalance():
    df = pd.DataFrame(
        {"label": pd.Series([True] * 8 + [False, pd.NA], dtype="boolean")}
    )

    result = analyze_target(df, "label")

    assert result["task_type"] == "classification"
    assert result["total_rows"] == 10
    assert result["missing_target_count"] == 1
    assert result["unique_count"] == 2
    assert result["smallest_class_percentage"] == 11.11
    assert result["warnings"] == [
        "Target contains missing values.",
        "The smallest class represents less than 20% of labelled rows.",
        "Target has fewer than 50 labelled rows.",
    ]


def test_datetime_target_is_unclear():
    df = pd.DataFrame(
        {"label": pd.date_range("2026-01-01", periods=2)}
    )

    result = analyze_target(df, "label")

    assert result["task_type"] == "unclear"
    assert result["smallest_class_percentage"] is None


def test_complex_target_is_unclear_and_warned_as_unsupported():
    result = analyze_target(
        pd.DataFrame({"label": [1 + 2j, 2 + 3j]}),
        "label",
    )

    assert result["task_type"] == "unclear"
    assert "Complex-valued targets are unsupported." in result["warnings"]


def test_date_string_target_is_unclear():
    df = pd.DataFrame(
        {"label": ["2026-01-01", "2026-01-02", "2026-01-03"]}
    )

    result = analyze_target(df, "label")

    assert result["task_type"] == "unclear"
    assert result["smallest_class_percentage"] is None


def test_numeric_strings_mixed_with_question_mark_are_unclear():
    df = pd.DataFrame({"label": ["1", "2", "?"]})

    result = analyze_target(df, "label")

    assert result["task_type"] == "unclear"
    assert result["unique_count"] == 3


def test_boolean_target_with_blanks_is_classification():
    df = pd.DataFrame(
        {"label": pd.Series([True, False, None], dtype=object)}
    )

    result = analyze_target(df, "label")

    assert result["task_type"] == "classification"
    assert result["missing_target_count"] == 1
    assert result["unique_count"] == 2
    assert result["smallest_class_percentage"] == 50


def test_small_whole_number_numeric_target_is_classification():
    df = pd.DataFrame({"label": [0, 0, 1, 1]})

    result = analyze_target(df, "label")

    assert result["task_type"] == "classification"
    assert result["smallest_class_percentage"] == 50


@pytest.mark.parametrize(
    "values",
    [
        list(range(11)),
        [1.5, 2.5, 1.5],
    ],
)
def test_numeric_target_outside_classification_rule_is_regression(values):
    result = analyze_target(pd.DataFrame({"label": values}), "label")

    assert result["task_type"] == "regression"
    assert result["smallest_class_percentage"] is None


def test_text_target_with_low_cardinality_is_classification():
    result = analyze_target(
        pd.DataFrame({"label": ["green", "blue", "green"]}),
        "label",
    )

    assert result["task_type"] == "classification"


def test_numeric_categorical_target_with_two_classes_is_classification():
    target = pd.Series(pd.Categorical([1, 2, 1, 2]))

    result = analyze_target(pd.DataFrame({"label": target}), "label")

    assert result["task_type"] == "classification"
    assert result["smallest_class_percentage"] == 50


def test_categorical_target_with_one_observed_class_is_unusable():
    target = pd.Series(pd.Categorical(["yes", "yes", "yes"]))

    result = analyze_target(pd.DataFrame({"label": target}), "label")

    assert result["task_type"] == "unusable"


def test_categorical_target_with_missing_labels_is_classification():
    target = pd.Series(pd.Categorical(["yes", "no", None, "yes"]))

    result = analyze_target(pd.DataFrame({"label": target}), "label")

    assert result["task_type"] == "classification"
    assert result["missing_target_count"] == 1
    assert result["smallest_class_percentage"] == 33.33


def test_unused_categorical_classes_do_not_affect_smallest_class_percentage():
    target = pd.Series(
        pd.Categorical(
            ["yes", "yes", "no", "no"],
            categories=["yes", "no", "unused"],
        )
    )

    result = analyze_target(pd.DataFrame({"label": target}), "label")

    assert result["task_type"] == "classification"
    assert result["smallest_class_percentage"] == 50


def test_categorical_datetime_target_is_unclear():
    target = pd.Series(
        pd.Categorical(pd.to_datetime(["2026-01-01", "2026-01-02"]))
    )

    result = analyze_target(pd.DataFrame({"label": target}), "label")

    assert result["task_type"] == "unclear"
    assert result["smallest_class_percentage"] is None


def test_text_target_is_unclear_only_when_both_cardinality_rules_match():
    high_unique_text = [f"class-{index}" for index in range(21)] + [
        "class-0" for _ in range(9)
    ]
    exactly_half_unique_text = [
        f"class-{index}" for index in range(22)
    ] * 2

    assert analyze_target(
        pd.DataFrame({"label": high_unique_text}), "label"
    )["task_type"] == "unclear"
    assert analyze_target(
        pd.DataFrame({"label": exactly_half_unique_text}), "label"
    )["task_type"] == "classification"


def test_fifty_labelled_rows_do_not_trigger_small_dataset_warning():
    result = analyze_target(
        pd.DataFrame({"label": [0, 1] * 25}),
        "label",
    )

    assert result["warnings"] == []


def test_analysis_does_not_change_input_dataframe():
    df = pd.DataFrame({"label": [0, 1, None]})
    original_df = df.copy(deep=True)

    analyze_target(df, "label")

    pd.testing.assert_frame_equal(df, original_df)
