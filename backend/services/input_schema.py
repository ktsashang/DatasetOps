"""Remember how training read each column, so prediction reads it the same way.

Pandas guesses column types separately for every file. The same cell can be
"1" in one file and 1.0 in another, depending on the other rows. Prediction
files are therefore read as text and converted with the schema saved here.
"""

import re
from typing import Any

import numpy as np
import pandas as pd
from pandas.api.types import infer_dtype, is_bool_dtype, is_float_dtype

from services.data_type_utils import WHOLE_NUMBER_TEXT, is_whole_number_text

# The spellings that Pandas reads as true or false.
TRUE_FALSE_WORDS = {
    "True": "True", "TRUE": "True", "true": "True",
    "False": "False", "FALSE": "False", "false": "False",
}
TRUE_FALSE_NUMBERS = {"True": 1, "False": 0}


def build_input_schema(prepared: dict, target_column: str) -> dict[str, Any]:
    """Describe the features that prepare_training_data chose."""
    data, categorical = prepared["data"], prepared["categorical"]
    true_false = [
        name for name in categorical
        if is_bool_dtype(data[name]) or infer_dtype(data[name], skipna=True) == "boolean"
    ]
    # Saved only when needed, so the schema of an ordinary file stays the same.
    corrections = {
        # Pandas already removed the zeros of these codes in training.
        "codes_without_zeros": list(prepared["codes"]),
        "messy_numbers": list(prepared["messy_numbers"]),
        "dates": dict(prepared["dates"]),
    }
    return {
        **{key: columns for key, columns in corrections.items() if columns},
        "features": list(prepared["used"]),
        "dtypes": {name: str(data[name].dtype) for name in prepared["used"]},
        "numeric": list(prepared["numeric"]),
        "categorical": list(categorical),
        "true_false": true_false,
        # Training keeps the word "None" in text columns, but not in columns of
        # long codes, which are otherwise read as numbers.
        "keeps_none": [
            name for name in categorical
            if name not in true_false and not is_whole_number_text(data[name])
        ],
        "unused_columns": [
            target_column,
            *(item["column_name"] for item in prepared["excluded"]),
        ],
    }


def schema_for_older_model(saved: dict) -> dict[str, Any]:
    """Rebuild a schema for a model saved before schemas existed.

    The original types and unused columns were not saved, so they are None.
    """
    known = saved["known_categories"]
    return {
        "features": saved["features"],
        "dtypes": None,
        "numeric": saved["numeric"],
        "categorical": list(known),
        "true_false": [
            name for name, values in known.items()
            if values and values <= set(TRUE_FALSE_NUMBERS)
        ],
        # Some of these models were trained when "None" always meant blank.
        "keeps_none": [name for name, values in known.items() if "None" in values],
        "unused_columns": None,
        # These models read very long codes as whole numbers, without zeros.
        "codes_without_zeros": [
            name for name, values in known.items()
            if values and all(
                re.fullmatch(r"-?\d+", value) and str(int(value)) == value
                for value in values
            )
        ],
    }


def read_like_training(column: pd.Series, name: str, schema: dict) -> pd.Series:
    """Return the values as training saw them, with every blank as NaN.

    Number columns are not converted here, so the caller can report bad values.
    """
    values = column.astype(object)
    values = values.mask(values.isna(), np.nan)
    if name not in schema["keeps_none"]:
        values = values.mask(values == "None", np.nan)

    if name in schema.get("messy_numbers", []):
        return values
    if name in schema["numeric"]:
        return values.map(
            lambda value: TRUE_FALSE_NUMBERS.get(TRUE_FALSE_WORDS.get(value), value)
            if isinstance(value, str) else value
        )

    # A caller's DataFrame may hold 1.0 only because another row was blank.
    from_float = is_float_dtype(column.dtype)
    drops_zeros = name in schema.get("codes_without_zeros", [])

    def as_text(value):
        if pd.isna(value):
            return np.nan
        if from_float and float(value).is_integer():
            return str(int(value))
        text = str(value)
        if drops_zeros and re.fullmatch(WHOLE_NUMBER_TEXT, text):
            return str(int(text))
        return TRUE_FALSE_WORDS.get(text, text) if name in schema["true_false"] else text

    return values.map(as_text).astype(object)


def find_new_columns(df: pd.DataFrame, schema: dict) -> list[str]:
    """Return columns that training never saw. Older models cannot tell."""
    if schema["unused_columns"] is None:
        return []
    known = {*schema["features"], *schema["unused_columns"]}
    return [str(name) for name in df.columns if name not in known]
