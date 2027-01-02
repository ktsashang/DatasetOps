"""The five read-only tools of the agent. Each one wraps an existing service.

They return summaries for an LLM: counts, types and roles. Columns are named by IDs such
as c3, and no result contains a row, a cell value or text that an uploaded file controls.
"""

import unicodedata
from typing import Annotated, Any

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from services.advanced_quality_analyzer import analyze_advanced_quality
from services.column_profiler import profile_columns
from services.dataset_store import read_dataset
from services.duplicate_handler import find_duplicate_rows
from services.errors import UserInputError
from services.quality_analyzer import analyze_dataset_quality
from services.target_analyzer import analyze_target
from services.training_planner import plan_training

MAX_NAME_LENGTH = 60
MAX_LISTED_COLUMNS = 100
# An LLM is never told about more columns than this. Rules look at every column.
MAX_COLUMNS_SENT = 60
DUPLICATE_NOTE = "NA and empty cells count as the same."

ColumnId = Annotated[str, StringConstraints(strict=True, pattern=r"^c[1-9][0-9]{0,6}$")]
ColumnIds = Annotated[list[ColumnId], Field(max_length=MAX_LISTED_COLUMNS)]


class ToolInputError(UserInputError):
    """Arguments that make no sense. The message only repeats column IDs."""


class NoInput(BaseModel):
    """For tools that need nothing but the dataset and target of the session."""

    model_config = ConfigDict(extra="forbid")


class ProfileInput(NoInput):
    """Which columns to profile. Leave it empty for all."""

    columns: ColumnIds = []


class PlanInput(NoInput):
    """Changes to the recommended columns to try out."""

    include: ColumnIds = []
    exclude: ColumnIds = []


TOOLS: dict[str, tuple[type[NoInput], str]] = {
    "profile": (ProfileInput, "Types, blanks and distinct values of columns."),
    "quality_check": (NoInput, "Constant, identifier-like and inconsistent columns, and outliers."),
    "duplicate_check": (NoInput, "How many rows are exact copies of an earlier row."),
    "target_analysis": (NoInput, "Whether the target is a category or a number, and its problems."),
    "training_plan": (
        PlanInput, "Which columns training would use, why, and which ones need a review.",
    ),
}


def clean_name(name: Any) -> str:
    """Return a column name on one line, without invisible characters and not too long."""
    text = "".join(" " if unicodedata.category(c)[0] in "CZ" else c for c in str(name))
    return " ".join(text.split())[:MAX_NAME_LENGTH]


def column_ids(columns: Any) -> dict[str, Any]:
    """Return an ID for every column, in the order of the file."""
    return {f"c{number}": name for number, name in enumerate(columns, start=1)}


def _names(ids: list[str], columns: dict[str, Any]) -> list[Any]:
    unknown = [column_id for column_id in ids if column_id not in columns]
    if unknown:
        raise ToolInputError(f"Unknown column ID(s): {', '.join(unknown)}.")
    return [columns[column_id] for column_id in ids]


def _cut_off(rows: list[dict[str, Any]], max_columns: int | None) -> dict[str, Any]:
    """Return the first columns, and how many are missing."""
    shown = rows if max_columns is None else rows[:max_columns]
    return {"columns": shown, "columns_not_shown": len(rows) - len(shown)}


def _pick(row: dict[str, Any], *names: str) -> dict[str, Any]:
    return {name: row[name] for name in names}


def _profile(df: pd.DataFrame, arguments: ProfileInput, max_columns: int | None) -> dict:
    ids = column_ids(df.columns)
    _names(arguments.columns, ids)
    rows = [
        {
            "id": column_id,
            **_pick(
                profile, "data_type", "missing_count", "missing_percentage", "unique_count",
                "uniqueness_ratio",
            ),
            "identifier": profile["identifier"]["status"],
        }
        for column_id, profile in zip(ids, profile_columns(df))
        if not arguments.columns or column_id in arguments.columns
    ]
    return _cut_off(rows, max_columns)


def _quality_check(df: pd.DataFrame, max_columns: int | None) -> dict:
    basic, advanced = analyze_dataset_quality(df), analyze_advanced_quality(df)
    ids = {name: column_id for column_id, name in column_ids(df.columns).items()}

    def describe(rows: list[dict], *names: str) -> list[dict]:
        return [
            {"id": f"c{row['column_index'] + 1}", **_pick(row, *names)} for row in rows
        ][:max_columns]

    def name_only(names: list[Any]) -> list[str]:
        return [ids[name] for name in names][:max_columns]

    # The outlier bounds are left out, because they are close to real cell values.
    return {
        **_pick(basic, "total_rows", "total_columns", "total_missing_values"),
        "constant_columns": name_only(basic["constant_columns"]),
        "identifier_columns": name_only(basic["identifier_columns"]),
        "all_null_columns": describe(advanced["all_null_columns"]),
        "near_constant_columns": describe(advanced["near_constant_columns"], "dominant_percentage"),
        "high_cardinality_columns": describe(advanced["high_cardinality_columns"], "unique_count"),
        "inconsistent_categories": describe(
            advanced["inconsistent_categories"], "variant_count", "affected_rows"
        ),
        "numeric_outliers": describe(
            advanced["numeric_outliers"], "outlier_count", "outlier_percentage"
        ),
    }


def _name_by_id(warning: str, ids: dict[str, Any]) -> str:
    """Replace the column name that starts a warning by its ID."""
    matches = [
        (str(name), column_id) for column_id, name in ids.items()
        if warning.startswith(f"{name}: ")
    ]
    if not matches:
        return warning
    name, column_id = max(matches, key=lambda match: len(match[0]))
    return f"{column_id}{warning[len(name):]}"


def cut_plan(plan: dict[str, Any], max_columns: int | None) -> dict[str, Any]:
    """Return a result of training_plan with only the first columns and warnings."""
    return {
        **plan, **_cut_off(plan["columns"], max_columns), "warnings": plan["warnings"][:max_columns],
    }


def _training_plan(
    df: pd.DataFrame, target: str, task_type: str | None, arguments: PlanInput,
    max_columns: int | None,
) -> dict:
    ids = column_ids(df.columns)
    plan = plan_training(
        df, target, task_type, _names(arguments.include, ids), _names(arguments.exclude, ids)
    )
    rows = [
        {
            "id": column_id,
            **_pick(
                column, "role", "used", "reason", "needs_review", "review_reason", "can_change",
                "missing_count",
            ),
        }
        for column_id, column in zip(ids, plan["columns"])
    ]
    return cut_plan({
        **_pick(plan, "task_type", "labelled_rows", "model_inputs"),
        "columns": rows,
        "warnings": [_name_by_id(text, ids) for text in plan["general_warnings"]],
    }, max_columns)


def check_arguments(name: str, arguments: Any) -> NoInput:
    """Validate the input of a tool. Raises Pydantic's ValidationError."""
    return TOOLS[name][0].model_validate(arguments)


def run_tool(
    name: str,
    arguments: Any,
    dataset_id: str,
    target_column: str,
    task_type: str | None,
    max_columns: int | None,
) -> dict[str, Any]:
    """Validate the input, read the dataset and return a summary.

    ``max_columns`` limits what an LLM is sent. Rules look at every column.
    """
    checked = check_arguments(name, arguments)
    df = read_dataset(dataset_id, as_text=name == "duplicate_check").dataframe
    if name == "profile":
        return _profile(df, checked, max_columns)
    if name == "quality_check":
        return _quality_check(df, max_columns)
    if name == "duplicate_check":
        counts = find_duplicate_rows(df)
        return {**_pick(counts, "total_rows", "duplicate_count"), "note": DUPLICATE_NOTE}
    if name == "target_analysis":
        return analyze_target(df, target_column)
    return _training_plan(df, target_column, task_type, checked, max_columns)


def describe_overview(dataset_id: str, target_column: str, max_columns: int) -> dict[str, Any]:
    """Return the names of the columns. No tool result has them, so an LLM gets them here."""
    df = read_dataset(dataset_id).dataframe
    ids = column_ids(df.columns)
    rows = [{"id": column_id, "name": clean_name(name)} for column_id, name in ids.items()]
    return {
        "rows": len(df),
        "target": next(column_id for column_id, name in ids.items() if name == target_column),
        **_cut_off(rows, max_columns),
    }
