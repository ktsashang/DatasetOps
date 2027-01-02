"""Compare several models fairly, then score only the winner on test rows."""

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score, r2_score
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from services.errors import UserInputError
from services.model_trainer import (
    RANDOM_SEED,
    _build_pipeline,
    _scores,
    describe_training,
    prepare_training_data,
    split_data,
)

MAX_FOLDS = 5
MAX_ROWS_PER_TREE = 40_000
SELECTION_SCORES = {"classification": "balanced_accuracy", "regression": "r2"}
SCORE_FUNCTIONS = {"balanced_accuracy": balanced_accuracy_score, "r2": r2_score}
# How far above guessing a model must be. In simulations with 200 rows, about 5%
# of models trained on noise got past these limits. Regression needs less: on
# noise it usually scores worse than guessing, so being above it is already rare.
MIN_STANDARD_ERRORS = {"classification": 2.0, "regression": 0.5}


def _forest_settings(training_rows: int) -> dict[str, Any]:
    """Return settings that keep a random forest fast to train and small to save.

    Above MAX_ROWS_PER_TREE, every tree learns from a random sample, so a larger
    file barely makes the trees larger. The depth matters most for the score: with
    a limit of 12, extra rows did not help. The fixed seed gives the same forest
    on any number of cores.
    """
    if training_rows < 1:
        raise UserInputError("Cannot train: at least 1 training row is needed.")
    return {
        "n_estimators": 100,
        "min_samples_leaf": 5,
        "max_depth": 20,
        "max_samples": min(1.0, MAX_ROWS_PER_TREE / training_rows),
        "n_jobs": -1,
        "random_state": RANDOM_SEED,
    }


def _candidates(task_type: str, training_rows: int) -> dict[str, Any]:
    """Simplest first, so that a tie goes to the simpler model."""
    if task_type == "classification":
        return {
            "simple_guess": DummyClassifier(strategy="most_frequent"),
            "logistic_regression": LogisticRegression(max_iter=1000),
            "decision_tree": DecisionTreeClassifier(
                max_depth=5, min_samples_leaf=5, random_state=RANDOM_SEED
            ),
            "random_forest": RandomForestClassifier(**_forest_settings(training_rows)),
        }
    return {
        "simple_guess": DummyRegressor(strategy="mean"),
        "ridge_regression": Ridge(),
        "decision_tree": DecisionTreeRegressor(
            max_depth=5, min_samples_leaf=5, random_state=RANDOM_SEED
        ),
        "random_forest": RandomForestRegressor(**_forest_settings(training_rows)),
    }


def _recording_scorer(score_name: str, kept: list) -> Callable:
    """Return a scorer that also keeps the answers it scored, in fold order."""
    def scorer(pipeline, features, actual):
        predicted = pipeline.predict(features)
        kept.append((actual.to_numpy(), predicted))
        return SCORE_FUNCTIONS[score_name](actual, predicted)
    return scorer


def _standard_errors_above_guess(task_type: str, model_folds: list, guess_folds: list) -> float:
    """Return how far a model is above guessing, measured in standard errors.

    Every training row was predicted once by a model that had not seen it. The
    standard error says how much the average gain could change by luck alone, so
    a weak model still counts when enough rows support it.
    """
    actual, predicted = (np.concatenate(part) for part in zip(*model_folds))
    if task_type == "classification":
        # Balanced accuracy is the average share of correct rows per class.
        correct = pd.Series(predicted == actual).groupby(actual).agg(["sum", "size"])
        margin = (correct["sum"] / correct["size"]).mean() - 1 / len(correct)
        # Adding one right and one wrong row avoids an error of 0 in tiny classes.
        share = (correct["sum"] + 1) / (correct["size"] + 2)
        error = math.sqrt((share * (1 - share) / correct["size"]).sum()) / len(correct)
    else:
        guessed = np.concatenate([answers for _, answers in guess_folds])
        gain = (actual - guessed) ** 2 - (actual - predicted) ** 2
        margin, error = gain.mean(), gain.std(ddof=1) / math.sqrt(len(gain))
    return float(margin / error) if error else 0.0


def ignore_step(step: str) -> None:
    """Used when nobody wants to know how far training is."""


def compare_models(
    df: pd.DataFrame,
    target_column: str,
    task_type: str | None = None,
    include_columns: list[str] | None = None,
    exclude_columns: list[str] | None = None,
    on_step: Callable[[str], None] = ignore_step,
) -> dict:
    """Choose a model by cross-validation on training rows only.

    The simple guess wins unless the best model is clearly better than it.
    ``on_step`` is told what happens next. An error that it raises stops the training.
    """
    on_step("Preparing the data")
    prepared = prepare_training_data(
        df, target_column, task_type, include_columns, exclude_columns
    )
    task_type = prepared["task_type"]
    numeric, categorical = prepared["numeric"], prepared["categorical"]
    dates = prepared["dates"]
    x_train, x_test, y_train, y_test = split_data(prepared)

    score_name = SELECTION_SCORES[task_type]
    if task_type == "classification":
        folds = min(MAX_FOLDS, int(y_train.value_counts().min()))
        splitter = StratifiedKFold(folds, shuffle=True, random_state=RANDOM_SEED)
    else:
        folds = MAX_FOLDS
        splitter = KFold(folds, shuffle=True, random_state=RANDOM_SEED)

    models = _candidates(task_type, len(x_train))
    leaderboard, answers = [], {name: [] for name in models}
    for number, (name, model) in enumerate(models.items(), start=1):
        on_step(f"Comparing models: {name.replace('_', ' ')} ({number} of {len(models)})")
        results = cross_val_score(
            _build_pipeline(model, numeric, categorical, dates),
            x_train,
            y_train,
            cv=splitter,
            scoring=_recording_scorer(score_name, answers[name]),
            error_score="raise",
        )
        leaderboard.append({
            "model": name,
            "mean_score": round(float(results.mean()), 4),
            "score_spread": round(float(results.std()), 4),
        })
    # sorting is stable, so tied models stay in simplest-first order
    leaderboard.sort(key=lambda row: row["mean_score"], reverse=True)
    best = leaderboard[0]["model"]
    if best != "simple_guess" and _standard_errors_above_guess(
        task_type, answers[best], answers["simple_guess"]
    ) < MIN_STANDARD_ERRORS[task_type]:
        best = "simple_guess"

    def test_scores(name):
        pipeline = _build_pipeline(models[name], numeric, categorical, dates)
        pipeline.fit(x_train, y_train)
        return _scores(task_type, y_test, pipeline.predict(x_test))

    on_step("Scoring on the test rows")
    metrics, guess_metrics = test_scores(best), test_scores("simple_guess")

    warnings = list(prepared["warnings"])
    if best == "simple_guess":
        warnings.append("No model was clearly better than simple guessing.")
    elif metrics[score_name] <= guess_metrics[score_name]:
        warnings.append(
            "The model was no better than simple guessing on the test rows, so do not rely on it yet."
        )
    if metrics[score_name] >= 0.999:
        warnings.append("Near-perfect score: check for a column that reveals the answer.")

    return {
        "task_type": task_type,
        "train_rows": len(x_train),
        "test_rows": len(x_test),
        "cv_folds": folds,
        "selection_score": score_name,
        "leaderboard": leaderboard,
        "best_model": best,
        "test_metrics": metrics,
        "simple_guess_metrics": guess_metrics,
        **describe_training(prepared),
        "warnings": warnings,
    }
