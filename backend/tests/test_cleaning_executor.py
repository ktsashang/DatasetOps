import pandas as pd
import pytest

from services.cleaning_executor import apply_approved_cleaning


def test_median_imputation_changes_only_approved_column():
    df = pd.DataFrame({
        "score": [10.0, None, 30.0],
        "notes": ["keep", None, "keep"],
        "label": [0, 1, 0],
    })

    cleaned_df, changes = apply_approved_cleaning(
        df,
        approved_columns=["score"],
        target_column="label",
    )

    assert cleaned_df["score"].tolist() == [10.0, 20.0, 30.0]
    pd.testing.assert_series_equal(cleaned_df["notes"], df["notes"])
    assert changes == [
        {"column_name": "score", "strategy": "median", "cells_filled": 1}
    ]


def test_fractional_median_fills_nullable_integer_column():
    df = pd.DataFrame(
        {
            "score": pd.Series([1, 2, pd.NA], dtype="Int64"),
            "label": [0, 1, 0],
        }
    )

    cleaned_df, changes = apply_approved_cleaning(
        df,
        approved_columns=["score"],
        target_column="label",
    )

    assert cleaned_df["score"].tolist() == [1.0, 2.0, 1.5]
    assert changes == [
        {"column_name": "score", "strategy": "median", "cells_filled": 1}
    ]


def test_text_mode_imputation_uses_unique_observed_mode():
    df = pd.DataFrame({"category": ["east", "east", "west", None], "label": [0, 1, 0, 1]})

    cleaned_df, changes = apply_approved_cleaning(
        df,
        approved_columns=["category"],
        target_column="label",
    )

    assert cleaned_df["category"].tolist() == ["east", "east", "west", "east"]
    assert changes == [
        {"column_name": "category", "strategy": "mode", "cells_filled": 1}
    ]


def test_boolean_mode_imputation_fills_missing_values():
    df = pd.DataFrame(
        {"enabled": [True, True, False, None], "label": [0, 1, 0, 1]}
    )

    cleaned_df, changes = apply_approved_cleaning(
        df,
        approved_columns=["enabled"],
        target_column="label",
    )

    assert cleaned_df["enabled"].tolist() == [True, True, False, True]
    assert changes == [
        {"column_name": "enabled", "strategy": "mode", "cells_filled": 1}
    ]


def test_empty_approval_list_raises_value_error():
    with pytest.raises(ValueError, match="At least one column"):
        apply_approved_cleaning(
            pd.DataFrame({"feature": [1, None], "label": [0, 1]}),
            approved_columns=[],
            target_column="label",
        )


def test_repeated_approved_column_name_raises_value_error():
    with pytest.raises(ValueError, match="repeated"):
        apply_approved_cleaning(
            pd.DataFrame({"feature": [1, None], "label": [0, 1]}),
            approved_columns=["feature", "feature"],
            target_column="label",
        )


def test_unknown_approved_column_raises_value_error():
    with pytest.raises(ValueError, match="does not exist"):
        apply_approved_cleaning(
            pd.DataFrame({"feature": [1, None], "label": [0, 1]}),
            approved_columns=["unknown"],
            target_column="label",
        )


def test_duplicated_dataframe_column_name_raises_value_error():
    df = pd.DataFrame([[1, 2, 0], [None, 3, 1]], columns=["feature", "feature", "label"])

    with pytest.raises(ValueError, match="duplicated"):
        apply_approved_cleaning(
            df,
            approved_columns=["feature"],
            target_column="label",
        )


def test_target_column_cannot_be_approved():
    df = pd.DataFrame({"feature": [1, None], "label": [0, 1]})

    with pytest.raises(ValueError, match="target column"):
        apply_approved_cleaning(
            df,
            approved_columns=["label"],
            target_column="label",
        )


@pytest.mark.parametrize(
    "df, approved_column",
    [
        (
            pd.DataFrame({"customer_id": [1, 1, 2, None], "label": [0, 1, 0, 1]}),
            "customer_id",
        ),
        (
            pd.DataFrame({"feature": [1, None, None], "label": [0, 1, 0]}),
            "feature",
        ),
        (
            pd.DataFrame(
                {
                    "category": ["a", "b", "a", "b", None],
                    "label": [0, 1, 0, 1, 0],
                }
            ),
            "category",
        ),
        (
            pd.DataFrame(
                {
                    "date": pd.to_datetime(
                        ["2026-01-01", None, "2026-03-01"]
                    ),
                    "label": [0, 1, 0],
                }
            ),
            "date",
        ),
    ],
)
def test_columns_requiring_review_cannot_be_approved(df, approved_column):
    with pytest.raises(ValueError, match="requires review"):
        apply_approved_cleaning(
            df,
            approved_columns=[approved_column],
            target_column="label",
        )


def test_approved_column_without_missing_values_raises_value_error():
    with pytest.raises(ValueError, match="no missing values"):
        apply_approved_cleaning(
            pd.DataFrame({"feature": [1, 2], "label": [0, 1]}),
            approved_columns=["feature"],
            target_column="label",
        )


def test_target_column_is_required():
    with pytest.raises(ValueError, match="target_column is required"):
        apply_approved_cleaning(
            pd.DataFrame({"feature": [1, None]}),
            approved_columns=["feature"],
            target_column="",
        )


def test_input_dataframe_remains_unchanged():
    df = pd.DataFrame({"feature": [1.0, None, 3.0], "label": [0, 1, 0]})
    before = df.copy(deep=True)

    apply_approved_cleaning(
        df,
        approved_columns=["feature"],
        target_column="label",
    )

    pd.testing.assert_frame_equal(df, before)
