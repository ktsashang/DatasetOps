import pandas as pd

from services.quality_analyzer import analyze_dataset_quality


def test_analyze_normal_dataset_identifies_column_types():
    df = pd.DataFrame({
        "age": [20, 30, 40],
        "city": ["Oslo", "Lima", "Oslo"],
    })

    result = analyze_dataset_quality(df)

    assert result["total_rows"] == 3
    assert result["total_columns"] == 2
    assert result["numerical_columns"] == ["age"]
    assert result["categorical_columns"] == ["city"]
    assert result["constant_columns"] == []
    assert result["identifier_columns"] == []


def test_analyze_missing_value_counts_and_percentages():
    df = pd.DataFrame({
        "score": [10, None, None, 40],
        "segment": ["A", "B", None, "D"],
    })

    result = analyze_dataset_quality(df)

    assert result["total_missing_values"] == 3
    assert result["missing_values_by_column"] == [
        {"column_name": "score", "count": 2, "percentage": 50.0},
        {"column_name": "segment", "count": 1, "percentage": 25.0},
    ]


def test_analyze_duplicate_row_count():
    df = pd.DataFrame({
        "value": [1, 1, 2],
        "label": ["same", "same", "different"],
    })

    result = analyze_dataset_quality(df)

    assert result["duplicate_rows"] == 1


def test_analyze_constant_columns_ignores_missing_values():
    df = pd.DataFrame({
        "constant": ["fixed", "fixed", None],
        "variable": ["a", "b", "a"],
        "number": [1, 2, 3],
    })

    result = analyze_dataset_quality(df)

    assert result["constant_columns"] == ["constant"]


def test_analyze_empty_dataframe():
    result = analyze_dataset_quality(pd.DataFrame())

    assert result == {
        "total_rows": 0,
        "total_columns": 0,
        "total_missing_values": 0,
        "missing_values_by_column": [],
        "duplicate_rows": 0,
        "numerical_columns": [],
        "categorical_columns": [],
        "constant_columns": [],
        "identifier_columns": [],
    }


def test_analyze_dataset_containing_only_missing_values():
    df = pd.DataFrame({
        "numeric": [float("nan"), float("nan")],
        "category": [None, None],
    })

    result = analyze_dataset_quality(df)

    assert result == {
        "total_rows": 2,
        "total_columns": 2,
        "total_missing_values": 4,
        "missing_values_by_column": [
            {"column_name": "numeric", "count": 2, "percentage": 100.0},
            {"column_name": "category", "count": 2, "percentage": 100.0},
        ],
        "duplicate_rows": 1,
        "numerical_columns": ["numeric"],
        "categorical_columns": ["category"],
        "constant_columns": [],
        "identifier_columns": [],
    }


def test_identifies_unique_customer_id_column():
    df = pd.DataFrame({
        "customer_id": [101, 102, 103, 104],
        "age": [20, 25, 30, 35],
    })

    result = analyze_dataset_quality(df)

    assert result["identifier_columns"] == ["customer_id"]


def test_does_not_identify_unique_age_column_by_uniqueness_alone():
    df = pd.DataFrame({"age": [20, 25, 30, 35]})

    result = analyze_dataset_quality(df)

    assert result["identifier_columns"] == []


def test_does_not_identify_repeated_categorical_column():
    df = pd.DataFrame({"status": ["active", "inactive", "active", "active"]})

    result = analyze_dataset_quality(df)

    assert result["identifier_columns"] == []


def test_identifier_detection_ignores_missing_values_and_empty_columns():
    df = pd.DataFrame({
        "record_id": [101, None, 103, None],
        "empty_id": [None, None, None, None],
    })

    result = analyze_dataset_quality(df)

    assert result["identifier_columns"] == ["record_id"]


def test_does_not_identify_customer_id_below_uniqueness_threshold():
    df = pd.DataFrame({
        "customer_id": [101, 101, 101, 102, 103, 104, 105, 106, 107, 108],
    })

    result = analyze_dataset_quality(df)

    assert result["identifier_columns"] == []


def test_does_not_identify_unique_reference_code_without_name_hint():
    df = pd.DataFrame({
        "reference_code": ["A-101", "A-102", "A-103", "A-104"],
    })

    result = analyze_dataset_quality(df)

    assert result["identifier_columns"] == []
