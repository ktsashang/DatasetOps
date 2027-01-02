"""Train a simple baseline model without leaking test data into training."""

import math

import numpy as np
import pandas as pd
from pandas.api.types import (
    infer_dtype,
    is_bool_dtype,
    is_numeric_dtype,
)
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from services.column_profiler import assess_identifier, matches_code_format
from services.data_type_utils import (
    COMMA_NUMBER_ADVICE,
    has_unclear_commas,
    is_comma_number_column,
    is_complex_column,
    is_datetime_column,
    is_number_column_with_bad_cells,
    read_amounts,
)
from services.date_features import (
    OTHER_ORDER,
    DateParts,
    date_format_label,
    describe_bad_dates,
    find_date_format,
    is_ambiguous_order,
    read_dates,
)
from services.errors import UserInputError
from services.identifier_utils import (
    has_identifier_name_hint,
    is_postal_code_name,
    is_unnamed_column,
)
from services.target_analyzer import analyze_target

MIN_LABELLED_ROWS = 50
MIN_ROWS_PER_CLASS = 5
# Fewer equal rows than this are usually chance, and hardly change a score.
MIN_COPIED_SHARE = 0.05
DUPLICATES_KEPT_WARNING = "Duplicate rows can make scores look better than they are."
# The scores square the errors, and larger numbers would overflow.
MAX_TARGET_SIZE = 1e100
TEST_SIZE = 0.2
RANDOM_SEED = 42
TASK_TYPES = ("classification", "regression")
EXCLUSION_REASONS = {
    "identifier": "Looks like an identifier.",
    "row_numbers": "Looks like row numbers.",
    "constant": "Empty or has only one value.",
    "date": "The dates are written in more than one format, or mixed with times.",
    "time": "Contains only times without a date, which training cannot use yet.",
    "free_text": "Too many different text values.",
}
UUID_REASON = "Looks like an identifier: almost every value is a different UUID."
SAME_DAY_REASON = "Every date is the same day."
COMMA_NUMBER_REASON = f"The column {COMMA_NUMBER_ADVICE}"
CODE_REASON = "Too many different text values. They look like codes, such as AB101."
REVIEW_REASONS = {
    "identifier": (
        "The values look like identifiers. Remove the column if it only says which "
        "person or thing a row belongs to."
    ),
    "row_numbers": "Looks like row numbers. Remove it if it is not a real measurement.",
}
INCLUDED_REASONS = {
    "identifier": (
        "You included this column, but it looks like an identifier. A model can memorize "
        "identifiers instead of learning a pattern."
    ),
    "row_numbers": (
        "You included this column, but it looks like row numbers. They rarely help with new rows."
    ),
}
USER_EXCLUDED_REASON = "You left this column out."
RANDOM_SPLIT_WARNING = (
    "Rows are split at random, not by date. The scores can look too good if you want to "
    "predict future dates."
)


class NoUsableColumnsError(UserInputError):
    """Raised when no column is left to learn from.

    ``decisions`` says why for every column, as returned by select_features, so that
    a user can still bring one back.
    """

    def __init__(self, message: str, decisions: list[dict]):
        super().__init__(message)
        self.decisions = decisions


def _is_number_column(column):
    """Return whether training uses the column as a number, not a category."""
    return is_numeric_dtype(column) and not is_bool_dtype(column)


def _has_unique_whole_numbers(column):
    """Ignore blanks: one blank cell makes Pandas store whole numbers as floats."""
    values = column.dropna()
    if values.empty or is_bool_dtype(values) or not is_numeric_dtype(values):
        return False
    return values.is_unique and all(float(value).is_integer() for value in values)


def _looks_like_row_numbers(column):
    """Return whether the column counts up row by row, allowing for blank cells."""
    values = column.dropna()
    if len(values) < 3 or len(values) < len(column) / 2:
        return False
    return (
        _has_unique_whole_numbers(column)
        and values.max() - values.min() < len(column)
    )


def _find_identifier_exclusion(name, column, assessment):
    """Return the role and reason if a column only tells rows apart, or None.

    ``assessment`` is the profiler's opinion. A user may overrule this check.
    """
    has_id_name = has_identifier_name_hint(name)
    # A yes/no column such as id_verified cannot tell rows apart.
    if has_id_name and column.nunique() > 2:
        return "identifier", EXCLUSION_REASONS["identifier"]
    # Without an identifier name, the profiler is only this certain about UUIDs.
    if assessment["status"] == "likely" and not has_id_name:
        return "identifier", UUID_REASON
    if is_unnamed_column(name) and _has_unique_whole_numbers(column):
        return "row_numbers", EXCLUSION_REASONS["row_numbers"]
    return None


def _find_fixed_exclusion(column, date_format=None):
    """Return the role and reason if training cannot use a column, or None.

    ``date_format`` is set for date columns that training can read. Nobody can
    overrule this check.
    """
    values = column.dropna()
    distinct = values.nunique()
    role = None
    if distinct <= 1:
        role = "constant"
    elif date_format:
        if read_dates(values, date_format).nunique() <= 1:
            return "constant", SAME_DAY_REASON
    elif is_datetime_column(column, infer_dtype(column, skipna=True)):
        only_times = values.astype(str).str.match(r"\s*\d{1,2}:").all()
        role = "time" if only_times else "date"
    elif not _is_number_column(column) and distinct > 20 and distinct / len(values) > 0.5:
        if matches_code_format(values.tolist()):
            return "free_text", CODE_REASON
        role = "free_text"
    return (role, EXCLUSION_REASONS[role]) if role else None


def _find_review_reason(all_rows, assessment):
    """Return why a person should check a column that training uses, or None.

    Blank cells leave gaps in row numbers. The profiler does not accept gaps, so
    the row-number check adds its own evidence. Both lead to a single reason.
    """
    if not (assessment["needs_human_review"] or _looks_like_row_numbers(all_rows)):
        return None
    # The only number pattern that the profiler reports is consecutive numbers.
    return REVIEW_REASONS["row_numbers" if _is_number_column(all_rows) else "identifier"]


def _describe_feature(column, correction):
    """Return the role of a column that training uses, and why it has that role."""
    if correction == "messy_number":
        return "number", "Almost every value is a number."
    if correction == "date":
        return "date", "Contains dates."
    if correction == "code":
        return "category", "A postal code is a label, not an amount."
    if _is_number_column(column):
        return "number", "Contains only numbers."
    return "category", "Contains text or true/false values."


def _without_none(column):
    """Read the word "None" as blank, as in every column that is not plain text."""
    return column.mask(column.astype(object) == "None")


def _correct_column_type(name, column):
    """Return the column with the type a person would give it, what changed, and
    the format if it holds dates.

    One bad cell makes Pandas read a number column as text, and postal codes look
    like numbers although they are labels. Nothing is learned from the data here.
    Dates stay text, because the pipeline reads them, but invalid ones become blank.
    """
    if is_bool_dtype(column):
        return column, None, None
    if is_numeric_dtype(column):
        values = column.dropna()
        if is_postal_code_name(name) and all(float(value).is_integer() for value in values):
            text = column.astype(object).map(
                lambda value: np.nan if pd.isna(value) else str(int(value))
            )
            return text.astype(object), "code", None
        return column, None, None
    if date_format := find_date_format(_without_none(column)):
        text = column.astype(object)
        return text.where(read_dates(column, date_format).notna(), np.nan), "date", date_format
    numbers = read_amounts(column)
    if is_number_column_with_bad_cells(column, numbers):
        return numbers, "messy_number", None
    return column, None, None


def _prepare_features(features, dates):
    """Split columns into numeric and categorical, without filling anything.

    Columns in ``dates`` belong to neither. They stay text until the pipeline.
    """
    features = features.copy()
    numeric, categorical = [], []
    for name in features.columns:
        column = features[name]
        if _is_number_column(column):
            features[name] = column.astype("float64").replace(
                [np.inf, -np.inf], np.nan
            )
            numeric.append(name)
        elif name in dates:
            features[name] = column.astype(object)
        else:
            text = column.astype(object)
            features[name] = text.map(
                lambda value: np.nan if pd.isna(value) else str(value)
            ).astype(object)
            categorical.append(name)
    return features, numeric, categorical


def _build_pipeline(model, numeric, categorical, dates=None):
    """Every fill value and encoding is learned inside the pipeline.

    ``dates`` maps each date column to its format.
    """
    def number_steps():
        return [
            ("fill", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scale", StandardScaler()),
        ]

    numeric_steps = Pipeline(number_steps())
    categorical_steps = Pipeline([
        ("fill", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
        ("encode", OneHotEncoder(handle_unknown="ignore")),
    ])
    prepare = ColumnTransformer([
        ("numeric", numeric_steps, numeric),
        ("categorical", categorical_steps, categorical),
        *(
            (f"date_{number}", Pipeline([("split", DateParts(date_format)), *number_steps()]), [name])
            for number, (name, date_format) in enumerate((dates or {}).items())
        ),
    ])
    return Pipeline([("prepare", prepare), ("model", model)])


def _scores(task_type, actual, predicted):
    if task_type == "classification":
        scores = {
            "accuracy": accuracy_score(actual, predicted),
            "balanced_accuracy": balanced_accuracy_score(actual, predicted),
            "f1_macro": f1_score(actual, predicted, average="macro", zero_division=0),
        }
    else:
        scores = {
            "mae": mean_absolute_error(actual, predicted),
            "rmse": mean_squared_error(actual, predicted) ** 0.5,
            "r2": r2_score(actual, predicted),
        }
    return {name: round(float(value), 4) for name, value in scores.items()}


def _choose_task_type(df, target_column, requested):
    """Use the requested task type when the target allows it, else detect it."""
    detected = analyze_target(df, target_column)["task_type"]
    if requested is None or detected == "unusable":
        if detected not in TASK_TYPES:
            raise UserInputError(f"Cannot train: the target type is {detected}.")
        return detected
    if requested not in TASK_TYPES:
        raise UserInputError(f"task_type must be one of: {', '.join(TASK_TYPES)}.")
    target = df[target_column]
    if requested == "regression" and (
        is_bool_dtype(target) or not is_numeric_dtype(target)
    ):
        raise UserInputError("Cannot train: regression needs a target with only numbers.")
    return requested


def _class_labels(target):
    """Return text labels. A blank cell turns 1 into 1.0, so undo that here."""
    if is_numeric_dtype(target) and not is_bool_dtype(target):
        if all(float(value).is_integer() for value in target):
            return target.map(lambda value: str(int(value)))
    return target.astype(str)


def _rarely_repeats_by_chance(column):
    """Return whether a number column has more possible values than rows.

    Ages repeat all the time, but amounts such as 1203.57 hardly ever do. The
    smallest step between two values shows how precise the column is.
    """
    values = np.unique(column.dropna())
    if len(values) < 2:
        return False
    with np.errstate(over="ignore"):
        return (values[-1] - values[0]) / np.diff(values).min() + 1 >= len(column)


def _find_copies(features, target, numeric):
    """Return which rows are later copies of an earlier row, or None if none are.

    A copy in both the training and the test rows makes scores look too good.
    Equal rows are normal when columns have few different values, so rows only
    count as copies if most repeated rows hold a precise number that is found
    nowhere else.
    """
    rows = pd.concat([features, target], axis=1)
    row_keys = pd.util.hash_pandas_object(rows, index=False)
    copies = row_keys.duplicated()
    if copies.mean() < MIN_COPIED_SHARE:
        return None

    repeats = row_keys.map(row_keys.value_counts())
    numbers = [features[name] for name in numeric]
    if is_numeric_dtype(target):
        numbers.append(target)
    found_nowhere_else = pd.Series(False, index=rows.index)
    for column in filter(_rarely_repeats_by_chance, numbers):
        found_nowhere_else |= column.map(column.value_counts()) == repeats
    if found_nowhere_else[repeats > 1].mean() < 0.5:
        return None

    left = target[~copies]
    if len(left) < MIN_LABELLED_ROWS or (
        not is_numeric_dtype(target)
        and left.value_counts().reindex(target.unique(), fill_value=0).min() < MIN_ROWS_PER_CLASS
    ):
        return None
    return copies


def _check_choices(df, target_column, include_columns, exclude_columns):
    """Return the user's two lists as sets. Raise ValueError if they make no sense.

    Forms send an empty field as "", so that is ignored. Every other name must
    match a column exactly.
    """
    included, excluded = (
        {name for name in names or [] if name != ""}
        for names in (include_columns, exclude_columns)
    )
    unknown = sorted(str(name) for name in (included | excluded) - set(df.columns))
    if unknown:
        raise UserInputError(f"Unknown column(s): {', '.join(unknown)}.")
    if target_column in included | excluded:
        raise UserInputError(f"{target_column} is the target, so it cannot be included or excluded.")
    both = sorted(str(name) for name in included & excluded)
    if both:
        raise UserInputError(f"Column(s) in both the included and excluded list: {', '.join(both)}.")
    return included, excluded


def select_features(
    df: pd.DataFrame,
    target_column: str,
    include_columns: list[str] | None = None,
    exclude_columns: list[str] | None = None,
) -> dict:
    """Decide which columns training uses. This is the only place that decides.

    ``include_columns`` can only bring back identifiers and row numbers, and only
    if they pass every other check. ``exclude_columns`` can remove any column.
    Choices that match the recommendation change nothing.

    Column names must be unique. Returns the rows that have a target, with
    corrected column types, as "data", one decision per column in file order as
    "columns", and "warnings". "general_warnings" has the same warnings without
    the reviews, which every decision already holds. Nothing is filled or fitted,
    and ``df`` is never changed.
    """
    included, excluded = _check_choices(df, target_column, include_columns, exclude_columns)
    has_target = df[target_column].notna()
    # A copy, because corrected columns replace the original ones below.
    data = df[has_target].copy()
    unclear_commas = has_unclear_commas(df)
    decisions, warnings, general_warnings, refused = [], [], [], []
    for name in df.columns:
        decision = {
            "column_name": name,
            "role": "target",
            "used": False,
            "reason": "This is the column to predict.",
            "needs_review": False,
            "review_reason": None,
            "can_change": False,
            "blocked_reason": None,
            "user_choice": None,
            "correction": None,
            "date_format": None,
        }
        decisions.append(decision)
        if name == target_column:
            continue

        original = data[name]
        comma_warning = None
        if unclear_commas and is_comma_number_column(original):
            comma_warning = f"{name}: {COMMA_NUMBER_ADVICE}"
        # Commas that are unclear must never be read as thousands.
        column, correction, date_format = (
            (original, None, None) if comma_warning else _correct_column_type(name, original)
        )
        if correction:
            data[name] = column
        # Check every row: leaving out unlabelled rows would create gaps.
        all_rows = read_amounts(df[name]) if correction == "messy_number" else df[name]
        # With one or two values, an identifier name proves nothing.
        known_name = name if column.nunique() > 2 else None
        assessment = assess_identifier(known_name, all_rows)

        identifier = _find_identifier_exclusion(name, column, assessment)
        fixed = _find_fixed_exclusion(column, date_format)
        if comma_warning and fixed and fixed[0] == "free_text":
            fixed = "free_text", COMMA_NUMBER_REASON
        decision["can_change"] = fixed is None
        if fixed:
            decision["blocked_reason"] = fixed[1]
            if name in included:
                refused.append(f"Cannot include {name}. {fixed[1]}")
        if fixed or (identifier and name not in included):
            decision["role"], decision["reason"] = identifier or fixed
            if comma_warning and decision["role"] == "free_text":
                general_warnings.append(comma_warning)
                warnings.append(comma_warning)
            continue
        if name in excluded:
            decision["role"], decision["reason"] = "user_excluded", USER_EXCLUDED_REASON
            decision["user_choice"] = "excluded"
            continue
        decision["role"], decision["reason"] = _describe_feature(column, correction)
        decision["used"] = True
        decision["correction"] = correction
        decision["date_format"] = date_format

        problems = [comma_warning] if comma_warning else []
        bad_cells = column.isna() & (_without_none(original) if date_format else original).notna()
        if bad_cells.any():
            position = np.flatnonzero(has_target)[bad_cells.argmax()]
            problem, hint = (
                describe_bad_dates(original[bad_cells], date_format) if date_format
                else (f"{int(bad_cells.sum())} cell(s) are not numbers", "")
            )
            problems.append(
                f"{name}: {problem} and are treated as blank. "
                f"The first is in data row {position + 1}.{hint}"
            )
        if date_format and is_ambiguous_order(column, date_format):
            chosen, other = (
                date_format_label(key) for key in (date_format, OTHER_ORDER[date_format])
            )
            problems.append(
                f"{name}: the dates fit both {chosen} and {other}. They are read as {chosen}. "
                "If that is wrong, write them as year-month-day."
            )
        if is_numeric_dtype(column) and (infinite := int(np.isinf(column).sum())):
            problems.append(f"{name}: {infinite} infinite value(s) are treated as blank.")
        general_warnings += problems
        warnings += problems

        if identifier:
            decision["user_choice"] = "included"
            review_reason = INCLUDED_REASONS[identifier[0]]
        else:
            review_reason = _find_review_reason(all_rows, assessment)
        if review_reason:
            decision["needs_review"] = True
            decision["review_reason"] = review_reason
            warnings.append(f"{name}: {review_reason[0].lower()}{review_reason[1:]}")
    if refused:
        raise UserInputError(" ".join(refused))
    return {
        "data": data,
        "columns": decisions,
        "warnings": warnings,
        "general_warnings": general_warnings,
    }


def list_excluded(decisions: list[dict]) -> list[dict]:
    """Return the columns that select_features left out, with the reasons."""
    return [
        {"column_name": str(item["column_name"]), "role": item["role"], "reason": item["reason"]}
        for item in decisions
        if not item["used"] and item["role"] != "target"
    ]


def describe_training(prepared: dict) -> dict:
    """Return which columns were used and how dates were read, for the results."""
    return {
        "features_used": [str(name) for name in prepared["used"]],
        "excluded_columns": prepared["excluded"],
        "date_formats": {
            str(name): date_format_label(key) for name, key in prepared["dates"].items()
        },
    }


def prepare_training_data(
    df: pd.DataFrame,
    target_column: str,
    task_type: str | None = None,
    include_columns: list[str] | None = None,
    exclude_columns: list[str] | None = None,
) -> dict:
    """Check the data and choose features. Nothing is filled or fitted here."""
    complex_columns = [
        str(column_name)
        for position, column_name in enumerate(df.columns)
        if is_complex_column(df.iloc[:, position])
    ]
    if complex_columns:
        raise UserInputError(
            "Cannot train with complex-valued columns: "
            f"{', '.join(complex_columns)}."
        )
    if df.columns.duplicated().any():
        raise UserInputError("Column names must be unique.")
    # A few different prices would otherwise be trained as categories.
    if (
        target_column in df.columns
        and has_unclear_commas(df)
        and is_comma_number_column(df[target_column])
    ):
        raise UserInputError(f"Cannot train: the target {target_column} {COMMA_NUMBER_ADVICE}")
    task_type = _choose_task_type(df, target_column, task_type)

    labels = df[target_column].dropna()
    if len(labels) < MIN_LABELLED_ROWS:
        raise UserInputError(
            f"Cannot train: at least {MIN_LABELLED_ROWS} labelled rows are needed."
        )

    if task_type == "classification":
        target = _class_labels(labels)
        if target.value_counts().min() < MIN_ROWS_PER_CLASS:
            raise UserInputError(
                f"Cannot train: every class needs at least {MIN_ROWS_PER_CLASS} rows."
            )
    else:
        target = labels.astype("float64")
        if not np.isfinite(target).all():
            raise UserInputError("Cannot train: the target contains infinite values.")
        if target.abs().max() > MAX_TARGET_SIZE:
            raise UserInputError("Cannot train: the target contains numbers that are too large.")

    selection = select_features(df, target_column, include_columns, exclude_columns)
    data, later_warnings = selection["data"], []
    used = [item["column_name"] for item in selection["columns"] if item["used"]]
    excluded = list_excluded(selection["columns"])
    corrected = {
        kind: [item["column_name"] for item in selection["columns"] if item["correction"] == kind]
        for kind in ("code", "messy_number")
    }
    if not used:
        # Without a used column, these warnings can only be about unclear commas.
        raise NoUsableColumnsError(
            " ".join(["Cannot train: no usable feature columns.", *selection["general_warnings"]]),
            selection["columns"],
        )

    dates = {
        item["column_name"]: item["date_format"]
        for item in selection["columns"] if item["date_format"]
    }
    if dates:
        later_warnings.append(RANDOM_SPLIT_WARNING)
    features, numeric, categorical = _prepare_features(data[used], dates)
    copies = _find_copies(features, target, numeric)
    if copies is not None:
        features, target = features[~copies], target[~copies]
        later_warnings.append(
            f"{int(copies.sum())} row(s) are exact copies, so each is used only once. "
            "Copies would make the scores look better than they are."
        )
    elif data.duplicated().any():
        later_warnings.append(DUPLICATES_KEPT_WARNING)
    # train_test_split rounds the number of test rows up in the same way.
    if math.ceil(len(target) * TEST_SIZE) < 30:
        later_warnings.append("Fewer than 30 test rows, so scores may change a lot.")
    return {
        "task_type": task_type,
        "data": data,
        "features": features,
        "target": target,
        "numeric": numeric,
        "categorical": categorical,
        "dates": dates,
        "codes": corrected["code"],
        "messy_numbers": corrected["messy_number"],
        "used": used,
        "excluded": excluded,
        "columns": selection["columns"],
        "warnings": selection["warnings"] + later_warnings,
        "general_warnings": selection["general_warnings"] + later_warnings,
    }


def split_data(prepared: dict):
    """Hold back the same 20% of rows every time."""
    stratify = prepared["task_type"] == "classification"
    return train_test_split(
        prepared["features"],
        prepared["target"],
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED,
        stratify=prepared["target"] if stratify else None,
    )


def train_baseline_model(
    df: pd.DataFrame,
    target_column: str,
    task_type: str | None = None,
    include_columns: list[str] | None = None,
    exclude_columns: list[str] | None = None,
) -> dict:
    """Train on 80% of labelled rows and score on the other 20%."""
    prepared = prepare_training_data(
        df, target_column, task_type, include_columns, exclude_columns
    )
    task_type, data = prepared["task_type"], prepared["data"]
    numeric, categorical = prepared["numeric"], prepared["categorical"]
    x_train, x_test, y_train, y_test = split_data(prepared)

    if task_type == "classification":
        model_name = "logistic_regression"
        model = LogisticRegression(max_iter=1000)
        dummy = DummyClassifier(strategy="most_frequent")
        main_score = "balanced_accuracy"
    else:
        model_name = "ridge_regression"
        model = Ridge()
        dummy = DummyRegressor(strategy="mean")
        main_score = "r2"

    pipeline = _build_pipeline(model, numeric, categorical, prepared["dates"])
    pipeline.fit(x_train, y_train)
    metrics = _scores(task_type, y_test, pipeline.predict(x_test))
    dummy.fit(x_train, y_train)
    baseline = _scores(task_type, y_test, dummy.predict(x_test))

    warnings = list(prepared["warnings"])
    if metrics[main_score] <= baseline[main_score]:
        warnings.append("The model is no better than simple guessing.")
    if metrics[main_score] >= 0.999:
        warnings.append("Near-perfect score: check for a column that reveals the answer.")

    return {
        "task_type": task_type,
        "model": model_name,
        "train_rows": len(x_train),
        "test_rows": len(x_test),
        "rows_without_target": int(len(df) - len(data)),
        **describe_training(prepared),
        "metrics": metrics,
        "simple_guess_metrics": baseline,
        "warnings": warnings,
    }
