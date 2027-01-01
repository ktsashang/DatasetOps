"""A model is only saved when its score is more than luck or copied rows."""

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import services.model_comparer as comparer
import services.predictor as predictor
from main import app
from services.model_trainer import prepare_training_data, train_baseline_model
from services.training_planner import plan_training

TASK_TYPES = ["classification", "regression"]


@pytest.fixture(autouse=True)
def model_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(predictor, "MODEL_DIR", tmp_path)
    return tmp_path


def make_data(task_type, strength, seed=0, rows=200):
    """Only column "a" matters. With strength 0 the target is pure noise."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(rng.normal(size=(rows, 5)), columns=list("abcde"))
    signal = strength * df["a"] + rng.normal(size=rows)
    df["y"] = np.where(signal > 0, "yes", "no") if task_type == "classification" else signal
    return df


def is_saved(df):
    try:
        predictor.save_best_model(df, "y")
    except ValueError as error:
        assert str(error) == "Not saved: no model was clearly better than simple guessing."
        return False
    return True


@pytest.mark.parametrize("task_type", TASK_TYPES)
def test_models_trained_on_noise_are_refused(task_type, model_folder):
    saved = sum(is_saved(make_data(task_type, 0, seed)) for seed in range(8))

    assert saved <= 1  # luck can never be ruled out completely
    assert len(list(model_folder.iterdir())) == saved


@pytest.mark.parametrize("task_type, strength", [("classification", 0.8), ("regression", 0.6)])
def test_weak_but_real_models_are_saved(task_type, strength):
    assert all(is_saved(make_data(task_type, strength, seed)) for seed in range(4))


def test_a_lucky_winner_is_reported_as_a_simple_guess():
    results = [comparer.compare_models(make_data("classification", 0, seed), "y") for seed in range(4)]

    refused = [item for item in results if item["best_model"] == "simple_guess"]
    assert any(item["leaderboard"][0]["model"] != "simple_guess" for item in refused)
    for result in refused:
        assert "No model was clearly better than simple guessing." in result["warnings"]


@pytest.mark.parametrize("task_type", TASK_TYPES)
def test_bad_test_score_is_warned_about(task_type, monkeypatch):
    original = comparer._scores

    def no_better_than_guessing(*args):
        return original(*args) | {"balanced_accuracy": 0.5, "r2": 0.0}

    monkeypatch.setattr(comparer, "_scores", no_better_than_guessing)
    saved = predictor.save_best_model(make_data(task_type, 2), "y")

    assert any("no better than simple guessing on the test rows" in text for text in saved["warnings"])


def test_good_model_has_no_warning():
    assert predictor.save_best_model(make_data("classification", 2), "y")["warnings"] == []


@pytest.mark.parametrize("task_type", TASK_TYPES)
def test_copied_noise_does_not_look_like_a_good_model(task_type):
    noise = make_data(task_type, 0, rows=100)
    copies = pd.concat([noise] * 4, ignore_index=True)

    assert not is_saved(copies)
    result = train_baseline_model(copies, "y")
    assert result["train_rows"] + result["test_rows"] == 100
    assert result["rows_without_target"] == 0
    assert any(text.startswith("300 row(s) are exact copies") for text in result["warnings"])


def test_copies_are_found_when_only_an_unused_id_differs():
    noise = make_data("classification", 0, rows=100)
    copies = pd.concat([noise] * 2, ignore_index=True)
    copies["customer_id"] = range(200)

    assert len(prepare_training_data(copies, "y")["target"]) == 100


def test_plan_explains_copies_and_does_not_call_them_unlabelled():
    copies = pd.concat([make_data("classification", 1, rows=100)] * 2, ignore_index=True)

    plan = plan_training(copies, "y")

    assert plan["labelled_rows"] == 200
    assert any("100 row(s) are exact copies" in text for text in plan["warnings"])
    assert not any("no target value" in text for text in plan["warnings"])


def test_ordinary_repeats_in_small_category_data_are_kept():
    """With few categories, equal rows are different people, not copies."""
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"plan": rng.choice(list("abc"), 300), "visits": rng.integers(0, 5, 300)})
    df["y"] = np.where(rng.random(300) < 0.2 + 0.6 * (df["plan"] == "a"), "yes", "no")

    prepared = prepare_training_data(df, "y")

    assert len(prepared["target"]) == 300
    assert any("Duplicate rows" in text for text in prepared["warnings"])
    assert is_saved(df)


def test_people_of_the_same_age_are_not_copies():
    ages = np.random.default_rng(0).integers(18, 90, 1000)
    df = pd.DataFrame({"age": ages, "y": np.where(ages > 50, "old", "young")})

    assert len(prepare_training_data(df, "y")["target"]) == 1000


def test_copies_of_a_single_precise_column_are_found():
    precise = make_data("classification", 0, rows=100)[["a", "y"]]

    assert len(prepare_training_data(pd.concat([precise] * 3, ignore_index=True), "y")["target"]) == 100


def test_a_few_equal_rows_are_chance_and_not_copies():
    df = make_data("classification", 1)
    df.loc[195:] = df.loc[:4].to_numpy()

    prepared = prepare_training_data(df, "y")

    assert len(prepared["target"]) == 200
    assert any("Duplicate rows" in text for text in prepared["warnings"])


def test_copies_are_kept_when_too_few_rows_would_be_left():
    copies = pd.concat([make_data("classification", 2, rows=30)] * 4, ignore_index=True)

    prepared = prepare_training_data(copies, "y")

    assert len(prepared["target"]) == 120
    assert any("Duplicate rows" in text for text in prepared["warnings"])


def test_api_refuses_noise_with_a_clear_message(model_folder):
    content = make_data("regression", 0).to_csv(index=False).encode()
    response = TestClient(app).post(
        "/datasets/save-model",
        files={"file": ("d.csv", content, "text/csv")},
        data={"target_column": "y"},
    )

    assert response.status_code == 400
    assert response.json()["detail"].startswith("Not saved: no model was clearly better")
    assert list(model_folder.iterdir()) == []
