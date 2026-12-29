"""Find and remove exact duplicate rows from a DataFrame."""

import pandas as pd


def find_duplicate_rows(df: pd.DataFrame) -> dict[str, int | list[int]]:
    """Return duplicate counts and one-based data-row positions."""
    duplicate_mask = df.duplicated(keep="first")
    duplicate_row_numbers = [
        row_position + 1
        for row_position, is_duplicate in enumerate(duplicate_mask)
        if is_duplicate
    ]

    return {
        "total_rows": len(df),
        "duplicate_count": len(duplicate_row_numbers),
        "duplicate_row_numbers": duplicate_row_numbers,
    }


def remove_duplicate_rows(
    df: pd.DataFrame,
    approved: bool,
) -> tuple[pd.DataFrame, int]:
    """Remove exact duplicate rows from a copy only when explicitly approved."""
    if approved is not True:
        raise ValueError("Duplicate-row removal requires approval.")

    cleaned_df = df.drop_duplicates(keep="first").copy(deep=True)
    removed_count = len(df) - len(cleaned_df)
    return cleaned_df, removed_count
