"""Compare several models fairly, then score only the winner on test rows."""

from typing import Any

import pandas as pd
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from services.model_trainer import (
    RANDOM_SEED,
    _build_pipeline,
    _scores,
    prepare_training_data,
    split_data,
)

MAX_FOLDS = 5
MAX_ROWS_PER_TREE = 40_000
SELECTION_SCORES = {"classification": "balanced_accuracy", "regression": "r2"}


def _forest_settings(training_rows: int) -> dict[str, Any]:
    """Return settings that keep a random forest fast to train and small to save.

    Above MAX_ROWS_PER_TREE, every tree learns from a random sample, so a larger
    file barely makes the trees larger. The depth matters most for the score: with
    a limit of 12, extra rows did not help. The fixed seed gives the same forest
    on any number of cores.
    """
    if training_rows < 1:
        raise ValueError("Cannot train: at least 1 training row is needed.")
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


def compare_models(
    df: pd.DataFrame,
    target_column: str,
    task_type: str | None = None,
) -> dict:
    """Choose a model by cross-validation on training rows only."""
    prepared = prepare_training_data(df, target_column, task_type)
    task_type = prepared["task_type"]
    numeric, categorical = prepared["numeric"], prepared["categorical"]
    x_train, x_test, y_train, y_test = split_data(prepared)

    score_name = SELECTION_SCORES[task_type]
    if task_type == "classification":
        folds = min(MAX_FOLDS, int(y_train.value_counts().min()))
        splitter = StratifiedKFold(folds, shuffle=True, random_state=RANDOM_SEED)
    else:
        folds = MAX_FOLDS
        splitter = KFold(folds, shuffle=True, random_state=RANDOM_SEED)

    models = _candidates(task_type, len(x_train))
    leaderboard = []
    for name, model in models.items():
        results = cross_val_score(
            _build_pipeline(model, numeric, categorical),
            x_train,
            y_train,
            cv=splitter,
            scoring=score_name,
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

    def test_scores(name):
        pipeline = _build_pipeline(models[name], numeric, categorical)
        pipeline.fit(x_train, y_train)
        return _scores(task_type, y_test, pipeline.predict(x_test))

    metrics = test_scores(best)

    warnings = list(prepared["warnings"])
    if best == "simple_guess":
        warnings.append("No model was better than simple guessing.")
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
        "simple_guess_metrics": test_scores("simple_guess"),
        "features_used": [str(name) for name in prepared["used"]],
        "excluded_columns": prepared["excluded"],
        "warnings": warnings,
    }
