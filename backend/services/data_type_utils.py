"""Helpers for recognizing data types that need special handling."""

import pandas as pd
from pandas.api.types import infer_dtype, is_complex_dtype


def is_complex_column(series: pd.Series) -> bool:
    """Return whether a column uses or contains complex numbers."""
    return is_complex_dtype(series.dtype) or infer_dtype(
        series,
        skipna=True,
    ) == "complex"
