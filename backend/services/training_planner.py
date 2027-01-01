"""Explain what training will do with a dataset, before any model is trained.

The plan reads its columns, preparation steps and models from the training
code, so it cannot describe one thing while training does another.
"""

from typing import Any

import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype

from services.date_features import DATE_PARTS, DateParts, date_format_label
from services.model_comparer import SELECTION_SCORES, _candidates
from services.model_trainer import _build_pipeline, prepare_training_data

# Rules of thumb: below either limit, simple models usually do better.
SMALL_DATASET_ROWS = 500
ROWS_PER_INPUT = 10
SMALL_CLASS_SHARE = 0.2

STEP_DESCRIPTIONS = {
    "SimpleImputer:median": "Fill blanks with the median.",
    "SimpleImputer:most_frequent": "Fill blanks with the most common value.",
    "StandardScaler": "Scale so that large numbers do not dominate.",
    "OneHotEncoder": "Turn each category into its own yes/no input.",
}
SCORE_DESCRIPTIONS = {
    "balanced_accuracy": "Balanced accuracy counts every class equally, even rare ones.",
    "r2": "R2 is the share of the target's variation that the model explains.",
}


def _describe_step(step: Any) -> str:
    """Return a plain description of one scikit-learn preparation step."""
    if isinstance(step, DateParts):
        return (
            f"Read as {date_format_label(step.date_format)} and split into year, month, "
            "day and weekday."
        )
    name = type(step).__name__
    if name == "SimpleImputer":
        name = f"{name}:{step.strategy}"
    return STEP_DESCRIPTIONS[name]


def _preparation_steps(prepared: dict) -> dict[Any, list[str]]:
    """Read the steps for each column from the pipeline that training builds."""
    pipeline = _build_pipeline(
        "passthrough", prepared["numeric"], prepared["categorical"], prepared["dates"]
    )
    return {
        column: [_describe_step(step) for step in steps.named_steps.values()]
        for _, steps, columns in pipeline.named_steps["prepare"].transformers
        for column in columns
    }


def describe_columns(
    df: pd.DataFrame,
    decisions: list[dict],
    steps: dict[Any, list[str]] | None = None,
) -> list[dict]:
    """Return what select_features decided for every column, in file order.

    Leave out ``steps`` when no column is used, so nothing is prepared.
    """
    steps = steps or {}
    return [
        {
            "column_name": str(decision["column_name"]),
            "role": decision["role"],
            "used": decision["used"],
            "reason": decision["reason"],
            "needs_review": decision["needs_review"],
            "review_reason": decision["review_reason"],
            "can_change": decision["can_change"],
            "blocked_reason": decision["blocked_reason"],
            "user_choice": decision["user_choice"],
            "missing_count": int(df[decision["column_name"]].isna().sum()),
            "steps": steps.get(decision["column_name"], []),
        }
        for decision in decisions
    ]


def _explain_task(target: pd.Series, task_type: str, was_chosen: bool) -> str:
    """Return why this is a classification or regression problem."""
    if was_chosen:
        return f"You chose {task_type}."
    distinct = target.nunique()
    if task_type == "regression":
        return f"The target is a number with {distinct} different values."
    if is_numeric_dtype(target) and not is_bool_dtype(target):
        return f"The target has only {distinct} different whole numbers."
    return f"The target has {distinct} different categories."


def _rank_models(task_type: str, rows: int, inputs: int) -> list[dict]:
    """Order the models that training compares, most promising first."""
    linear = "logistic_regression" if task_type == "classification" else "ridge_regression"
    tree_reason = (
        "Shows its decisions as simple rules, but is usually less accurate "
        "than a random forest."
    )
    if rows < SMALL_DATASET_ROWS or rows < ROWS_PER_INPUT * inputs:
        ranked = [
            (linear, f"A simple model is safer with {rows} rows and {inputs} model inputs."),
            ("random_forest", "Finds complex patterns, but can memorize a small dataset."),
            ("decision_tree", tree_reason),
        ]
    else:
        ranked = [
            ("random_forest", f"{rows} rows are enough to learn how columns work together."),
            (linear, "Fast and easy to explain. Works well when effects are steady."),
            ("decision_tree", tree_reason),
        ]
    available = _candidates(task_type, rows)
    return [
        {"rank": rank, "model": name, "reason": reason}
        for rank, (name, reason) in enumerate(ranked, start=1)
        if name in available
    ]


def plan_training(
    df: pd.DataFrame,
    target_column: str,
    task_type: str | None = None,
    include_columns: list[str] | None = None,
    exclude_columns: list[str] | None = None,
) -> dict[str, Any]:
    """Return the training plan. Raise ValueError if training would be refused."""
    prepared = prepare_training_data(
        df, target_column, task_type, include_columns, exclude_columns
    )
    chosen_type, target = prepared["task_type"], prepared["target"]
    features, categorical = prepared["features"], prepared["categorical"]
    labelled_rows, rows = len(prepared["data"]), len(target)
    inputs = (
        len(prepared["numeric"])
        + len(DATE_PARTS) * len(prepared["dates"])
        + sum(int(features[name].nunique()) for name in categorical)
    )

    warnings = []
    if labelled_rows < len(df):
        warnings.append(
            f"{len(df) - labelled_rows} row(s) have no target value and will not be used."
        )
    if chosen_type == "classification":
        smallest_share = float(target.value_counts(normalize=True).min())
        if smallest_share < SMALL_CLASS_SHARE:
            warnings.append(
                f"The smallest class has only {smallest_share:.1%} of the rows, "
                "so do not judge a model by accuracy alone."
            )
    if rows < ROWS_PER_INPUT * inputs:
        warnings.append(
            f"There are {inputs} model inputs for only {rows} rows. "
            "Columns with many categories add the most inputs."
        )

    score = SELECTION_SCORES[chosen_type]
    return {
        "target_column": target_column,
        "task_type": chosen_type,
        "task_reason": _explain_task(
            df[target_column].dropna(), chosen_type, task_type is not None
        ),
        "labelled_rows": labelled_rows,
        "model_inputs": inputs,
        "columns": describe_columns(df, prepared["columns"], _preparation_steps(prepared)),
        "models": _rank_models(chosen_type, rows, inputs),
        "model_note": (
            "The order is a starting guess. Training compares all of these "
            "models and keeps the one with the best score."
        ),
        "selection_score": score,
        "score_reason": SCORE_DESCRIPTIONS[score],
        "warnings": warnings + prepared["warnings"],
        # The same list without the reviews that each column already shows.
        "general_warnings": warnings + prepared["general_warnings"],
    }
