"""Summarize a dataset for the upload preview."""

import json
from typing import Any

import pandas as pd

PREVIEW_ROWS = 5


def summarize_dataset(df: pd.DataFrame) -> dict[str, Any]:
    """Return size, blank and duplicate counts, column details and first rows."""
    missing_values = df.isnull().sum()
    columns = []
    for column in df.columns:
        missing_count = int(missing_values[column])
        columns.append({
            "column_name": str(column),
            "data_type": str(df[column].dtype),
            "missing_values": missing_count,
            "missing_percentage": round(missing_count / len(df) * 100, 2),
            "unique_values": int(df[column].nunique()),
        })

    return {
        "total_rows": len(df),
        "total_columns": len(df.columns),
        "duplicate_rows": int(df.duplicated().sum()),
        "total_missing_values": int(missing_values.sum()),
        "columns": columns,
        "preview": json.loads(df.head(PREVIEW_ROWS).to_json(orient="records")),
    }
