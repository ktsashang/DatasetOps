import pandas as pd
import pytest

from services.duplicate_handler import (
    find_duplicate_rows,
    remove_duplicate_rows,
)


def test_find_duplicate_rows_when_there_are_no_duplicates():
    df = pd.DataFrame({"city": ["Oslo", "Lima"], "population": [1, 2]})

    assert find_duplicate_rows(df) == {
        "total_rows": 2,
        "duplicate_count": 0,
        "duplicate_row_numbers": [],
    }


def test_find_duplicate_rows_reports_all_later_occurrences():
    df = pd.DataFrame(
        {"city": ["Oslo", "Lima", "Oslo", "Oslo"], "population": [1, 2, 1, 1]},
        index=[10, 20, 30, 40],
    )

    assert find_duplicate_rows(df) == {
        "total_rows": 4,
        "duplicate_count": 2,
        "duplicate_row_numbers": [3, 4],
    }


def test_find_duplicate_rows_treats_matching_missing_values_as_duplicates():
    df = pd.DataFrame(
        {"city": ["Oslo", None, None], "population": [1, pd.NA, pd.NA]}
    )

    assert find_duplicate_rows(df) == {
        "total_rows": 3,
        "duplicate_count": 1,
        "duplicate_row_numbers": [3],
    }


def test_remove_duplicate_rows_requires_true_approval():
    df = pd.DataFrame({"city": ["Oslo", "Oslo"]})

    with pytest.raises(ValueError, match="requires approval"):
        remove_duplicate_rows(df, approved=False)


def test_remove_duplicate_rows_keeps_first_and_leaves_input_unchanged():
    df = pd.DataFrame(
        {"city": ["Oslo", "Oslo", None, None], "population": [1, 1, 2, 2]}
    )
    original_df = df.copy(deep=True)

    cleaned_df, removed_count = remove_duplicate_rows(df, approved=True)

    pd.testing.assert_frame_equal(
        cleaned_df.reset_index(drop=True),
        original_df.iloc[[0, 2]].reset_index(drop=True),
    )
    assert removed_count == 2
    pd.testing.assert_frame_equal(df, original_df)
