"""The random forest must stay small, fast and repeatable."""

import joblib
import numpy as np
import pandas as pd
import pytest

import services.model_comparer as comparer
import services.predictor as predictor
import services.training_planner as planner
from tests.test_model_trainer import make_data

TASK_TYPES = ["classification", "regression"]


@pytest.fixture(autouse=True)
def model_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(predictor, "MODEL_DIR", tmp_path)
    return tmp_path


def forest_data(task_type, rows=600):
    """Columns matter in pairs, which suits a forest better than a line or one tree."""
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(rows, 4)).round(3), columns=["a", "b", "c", "d"])
    signal = df["a"] * df["b"] + df["c"] * df["d"]
    df["y"] = np.where(signal > 0, "yes", "no") if task_type == "classification" else signal
    return df


@pytest.mark.parametrize("task_type", TASK_TYPES)
def test_forest_settings(task_type):
    settings = comparer._candidates(task_type, 500)["random_forest"].get_params()

    assert settings["n_estimators"] == 100
    assert settings["min_samples_leaf"] == 5
    assert settings["max_depth"] == 20
    assert settings["n_jobs"] == -1
    assert settings["random_state"] == comparer.RANDOM_SEED


@pytest.mark.parametrize("task_type", TASK_TYPES)
@pytest.mark.parametrize("rows, share", [
    (50, 1.0), (39_999, 1.0), (40_000, 1.0), (40_001, 40_000 / 40_001),
    (80_000, 0.5), (160_000, 0.25),
])
def test_each_tree_sees_at_most_40000_rows(task_type, rows, share):
    assert comparer._candidates(task_type, rows)["random_forest"].max_samples == share


@pytest.mark.parametrize("task_type", TASK_TYPES)
@pytest.mark.parametrize("rows", [0, -1])
def test_no_training_rows_is_refused_with_a_clear_error(task_type, rows):
    with pytest.raises(ValueError, match="at least 1 training row"):
        comparer._candidates(task_type, rows)


def test_every_caller_passes_the_number_of_rows_it_trains_on(monkeypatch):
    seen = []
    original = comparer._candidates

    def spy(task_type, training_rows):
        seen.append(training_rows)
        return original(task_type, training_rows)

    for module in (comparer, predictor, planner):
        monkeypatch.setattr(module, "_candidates", spy)

    comparer.compare_models(make_data(), "churn")
    assert set(seen) == {80}  # only the training part of the split

    seen.clear()
    predictor.save_best_model(make_data(), "churn")
    assert seen[-1] == 100  # the saved model learns from every labelled row

    seen.clear()
    planner.plan_training(make_data(), "churn")
    assert seen == [100]


@pytest.mark.parametrize("task_type", TASK_TYPES)
def test_two_runs_give_the_same_forest_and_answers(task_type, model_folder):
    df = forest_data(task_type)
    rows = df.drop(columns="y")

    first, second = (predictor.save_best_model(df, "y") for _ in range(2))

    assert first["model"] == "random_forest"
    assert first["test_metrics"] == second["test_metrics"]
    assert (
        predictor.predict_rows(first["model_id"], rows)["predictions"]
        == predictor.predict_rows(second["model_id"], rows)["predictions"]
    )
    forests = [
        joblib.load(model_folder / f"{saved['model_id']}.joblib")["pipeline"].named_steps["model"]
        for saved in (first, second)
    ]
    for one, other in zip(*(forest.estimators_ for forest in forests)):
        np.testing.assert_array_equal(one.tree_.threshold, other.tree_.threshold)
