import json

import pandas as pd

from services.advanced_quality_analyzer import analyze_advanced_quality


def test_identifies_all_null_columns_but_not_empty_dataframe():
    df = pd.DataFrame({
        "empty": [None, None, None],
        "partial": [1, None, 3],
    })

    result = analyze_advanced_quality(df)

    assert result["all_null_columns"] == [
        {
            "column_name": "empty",
            "column_index": 0,
            "missing_count": 3,
            "total_rows": 3,
        }
    ]
    assert analyze_advanced_quality(pd.DataFrame())["all_null_columns"] == []


def test_finds_near_constant_numerical_column_without_exposing_value():
    df = pd.DataFrame({"numeric": [7] * 49 + [8]})

    result = analyze_advanced_quality(df)

    assert result["near_constant_columns"] == [
        {
            "column_name": "numeric",
            "column_index": 0,
            "dominant_count": 49,
            "dominant_percentage": 98.0,
            "non_null_count": 50,
        }
    ]
    assert "dominant_value" not in result["near_constant_columns"][0]


def test_finds_near_constant_categorical_column():
    df = pd.DataFrame({
        "category": ["common"] * 49 + ["rare"]
    })

    result = analyze_advanced_quality(df)

    assert result["near_constant_columns"] == [
        {
            "column_name": "category",
            "column_index": 0,
            "dominant_count": 49,
            "dominant_percentage": 98.0,
            "non_null_count": 50,
        }
    ]


def test_excludes_exactly_constant_columns_from_near_constant_results():
    df = pd.DataFrame({"constant": ["same"] * 20})

    result = analyze_advanced_quality(df)

    assert result["near_constant_columns"] == []


def test_finds_high_cardinality_categorical_column():
    df = pd.DataFrame({"category": [f"value-{i}" for i in range(20)]})

    result = analyze_advanced_quality(df)

    assert result["high_cardinality_columns"] == [
        {
            "column_name": "category",
            "column_index": 0,
            "unique_count": 20,
            "non_null_count": 20,
            "uniqueness_ratio": 1.0,
        }
    ]


def test_ordinary_numeric_column_is_not_high_cardinality_categorical():
    df = pd.DataFrame({"number": list(range(25))})

    result = analyze_advanced_quality(df)

    assert result["high_cardinality_columns"] == []


def test_finds_case_inconsistent_category_values():
    df = pd.DataFrame({"city": ["Chennai", "chennai", " CHENNAI "]})

    result = analyze_advanced_quality(
    df,
    include_examples=True
)

    assert result["inconsistent_categories"] == [
        {
            "column_name": "city",
            "column_index": 0,
            "normalized_value": "chennai",
            "variants": ["Chennai", "chennai", " CHENNAI "],
            "variant_count": 3,
            "affected_rows": 3,
        }
    ]


def test_normalizes_leading_trailing_and_repeated_whitespace():
    df = pd.DataFrame({
        "label": ["  New   York ", "new york", "New York"],
    })

    result = analyze_advanced_quality(
    df,
    include_examples=True
)

    assert result["inconsistent_categories"] == [
        {
            "column_name": "label",
            "column_index": 0,
            "normalized_value": "new york",
            "variants": ["  New   York ", "new york", "New York"],
            "variant_count": 3,
            "affected_rows": 3,
        }
    ]


def test_finds_iqr_numeric_outlier_candidates():
    df = pd.DataFrame({"measurement": [10, 11, 12, 13, 14, 1000]})

    result = analyze_advanced_quality(df)

    assert result["numeric_outliers"] == [
        {
            "column_name": "measurement",
            "column_index": 0,
            "method": "interquartile_range",
            "lower_bound": 7.5,
            "upper_bound": 17.5,
            "outlier_count": 1,
            "outlier_percentage": 16.67,
            "analyzed_count": 6,
        }
    ]


def test_boolean_columns_are_excluded_from_numeric_outliers():
    df = pd.DataFrame({"flag": [True, False, True, False, True, False]})

    result = analyze_advanced_quality(df)

    assert result["numeric_outliers"] == []


def test_requires_at_least_five_finite_observations():
    df = pd.DataFrame({"measurement": [1, 2, 3, 4, float("nan")]})

    result = analyze_advanced_quality(df)

    assert result["numeric_outliers"] == []


def test_skips_zero_iqr_columns():
    df = pd.DataFrame({"measurement": [1, 1, 1, 1, 1, 100]})

    result = analyze_advanced_quality(df)

    assert result["numeric_outliers"] == []


def test_missing_values_are_excluded_from_numeric_denominator():
    df = pd.DataFrame({
        "measurement": [10, 11, 12, 13, 14, 1000, None, float("inf")],
    })

    result = analyze_advanced_quality(df)

    assert result["numeric_outliers"][0]["analyzed_count"] == 6
    assert result["numeric_outliers"][0]["outlier_count"] == 1
    assert result["numeric_outliers"][0]["outlier_percentage"] == 16.67


def test_duplicate_column_names_are_processed_positionally():
    df = pd.DataFrame(
        [[None, 1], [None, 2], [None, 3]],
        columns=["same", "same"],
    )

    result = analyze_advanced_quality(df)

    assert result["all_null_columns"] == [
        {
            "column_name": "same",
            "column_index": 0,
            "missing_count": 3,
            "total_rows": 3,
        }
    ]


def test_diagnostics_do_not_mutate_dataframe():
    df = pd.DataFrame({
        "category": [" A ", "a", "B"],
        "measurement": [10, 11, 1000],
    })
    original = df.copy(deep=True)

    analyze_advanced_quality(df)

    pd.testing.assert_frame_equal(df, original)


def test_results_are_json_serializable():
    df = pd.DataFrame({
        pd.Timestamp("2025-01-01"): [None, None],
        "category": ["Chennai", " chennai "],
        "measurement": [10, 11],
    })

    result = analyze_advanced_quality(df)

    json.dumps(result, allow_nan=False)
