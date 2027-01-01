"""Apply explicitly approved missing-value treatments to a DataFrame copy."""

from typing import Any

import pandas as pd
from pandas.api.types import is_integer_dtype

from services.cleaning_recommender import recommend_missing_value_treatment


def fill_original_text(
    original: pd.DataFrame,
    df: pd.DataFrame,
    cleaned_df: pd.DataFrame,
) -> pd.DataFrame:
    """Put the filled values into the original text and change nothing else.

    Writing ``cleaned_df`` itself would turn 007 into 7 and 30 into 30.0.
    """
    result = original.copy()
    for position in range(len(df.columns)):
        filled = df.iloc[:, position].isna() & cleaned_df.iloc[:, position].notna()
        if filled.any():
            column = original.iloc[:, position].astype(object)
            values = cleaned_df.iloc[:, position].astype(object).map(str)
            result.isetitem(position, column.mask(filled, values))
    return result


def apply_approved_cleaning(
    df: pd.DataFrame,
    approved_columns: list[str],
    target_column: str,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Apply approved imputations to a copy for preview only.

    For model training, fill values must come from training data only.
    """
    if not target_column or not target_column.strip():
        raise ValueError("target_column is required.")
    if not approved_columns:
        raise ValueError("At least one column must be approved.")
    if any(not isinstance(column_name, str) for column_name in approved_columns):
        raise ValueError("Approved column names must be strings.")
    if len(set(approved_columns)) != len(approved_columns):
        raise ValueError("Approved columns must not contain repeated names.")

    recommendation_result = recommend_missing_value_treatment(
        df,
        target_column=target_column,
    )
    recommendations_by_index = {
        recommendation["column_index"]: recommendation
        for recommendation in recommendation_result["recommendations"]
    }

    plans: list[tuple[int, str, str, int, Any]] = []
    for column_name in approved_columns:
        if column_name == target_column:
            raise ValueError("The target column cannot be approved for imputation.")

        matching_positions = [
            index
            for index, existing_name in enumerate(df.columns)
            if existing_name == column_name
        ]
        if not matching_positions:
            raise ValueError(f"Approved column {column_name!r} does not exist.")
        if len(matching_positions) > 1:
            raise ValueError(
                f"Approved column {column_name!r} is ambiguous because its name is duplicated."
            )

        column_index = matching_positions[0]
        recommendation = recommendations_by_index.get(column_index)
        if recommendation is None:
            raise ValueError(
                f"Approved column {column_name!r} has no missing values."
            )
        if recommendation["recommended_action"] != "impute":
            raise ValueError(
                f"Approved column {column_name!r} requires review and cannot be imputed."
            )

        strategy = recommendation["recommended_strategy"]
        column = df.iloc[:, column_index]
        if strategy == "median":
            fill_value = column.median()
        elif strategy == "mode":
            fill_value = column.mode(dropna=True).iloc[0]
        else:
            raise ValueError(
                f"Approved column {column_name!r} has unsupported strategy "
                f"{strategy!r}."
            )

        plans.append(
            (
                column_index,
                column_name,
                strategy,
                int(recommendation["missing_count"]),
                fill_value,
            )
        )

    cleaned_df = df.copy(deep=True)
    changes: list[dict[str, Any]] = []
    for column_index, column_name, strategy, cells_filled, fill_value in plans:
        column = df.iloc[:, column_index]
        if (
            strategy == "median"
            and is_integer_dtype(column.dtype)
            and fill_value % 1 != 0
        ):
            filled_column = column.astype("Float64").fillna(fill_value)
        else:
            filled_column = column.fillna(fill_value)
        cleaned_df.isetitem(column_index, filled_column)
        changes.append(
            {
                "column_name": column_name,
                "strategy": strategy,
                "cells_filled": cells_filled,
            }
        )

    return cleaned_df, changes
