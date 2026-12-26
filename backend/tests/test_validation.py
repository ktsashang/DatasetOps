import pandas as pd

from services.validation import validate_dataset


def test_valid_dataset():
    df = pd.DataFrame({
        "student_id": [101, 102],
        "math_score": [80, 90],
        "science_score": [85, 95],
        "final_score": [82, 92]
    })

    result = validate_dataset(df, "final_score")

    assert result["is_valid"] is True
    assert result["target_column"] == "final_score"
    assert result["feature_columns"] == [
        "student_id",
        "math_score",
        "science_score"
    ]
    assert result["errors"] == []


def test_missing_target_column():
    df = pd.DataFrame({
        "student_id": [101, 102],
        "math_score": [80, 90]
    })

    result = validate_dataset(df, "final_score")

    assert result["is_valid"] is False
    assert result["feature_columns"] == []
    assert len(result["errors"]) == 1

def test_empty_dataset():
    df = pd.DataFrame()

    result = validate_dataset(df, "final_score")

    assert result["is_valid"] is False
    assert "Dataset contains no rows." in result["errors"]


def test_dataset_with_only_target_column():
    df = pd.DataFrame({
        "final_score": [80, 90, 95]
    })

    result = validate_dataset(df, "final_score")

    assert result["is_valid"] is False
    assert "Dataset must contain at least one feature column." in result["errors"]