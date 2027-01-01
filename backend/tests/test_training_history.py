"""Every training request leaves a run that explains what happened."""

import logging

import pytest
import sklearn
from fastapi.testclient import TestClient

import main
from services import predictor
from services.model_trainer import RANDOM_SEED, TEST_SIZE
from tests.test_model_trainer import make_data
from tests.test_saved_datasets import block_writes, files, saved_id

client = TestClient(main.app)
SECRET = "Asha Rao, 9876543210"


def make_csv(rows=120):
    df = make_data(rows)
    df["joined"] = [f"{n % 28 + 1:02}/{n % 12 + 1:02}/2026" for n in range(rows)]
    return df.to_csv(index=False).encode()


def train(path="compare-models", contents=None, **fields):
    return client.post(
        f"/datasets/{path}",
        files={"file": ("d.csv", contents or make_csv(), "text/csv")},
        data={"target_column": "churn", **fields},
    )


def runs():
    return client.get("/runs").json()["runs"]


def only_run():
    (run,) = runs()
    return client.get(f"/runs/{run['run_id']}").json()["run"]


def model_files():
    return list(predictor.MODEL_DIR.glob("*")) if predictor.MODEL_DIR.exists() else []


def test_run_stores_everything_needed_to_explain_it():
    dataset_id = saved_id(make_csv())
    response = client.post(f"/datasets/{dataset_id}/save-model", data={
        "target_column": "churn", "exclude_columns": ["age"], "include_columns": [""],
    })
    saved = response.json()["saved_model"]

    run = only_run()

    assert (run["kind"], run["status"], run["error"]) == ("save", "succeeded", None)
    assert run["dataset_id"] == dataset_id and run["dataset_name"] == "my file.csv"
    assert run["target_column"] == "churn"
    assert run["requested_task_type"] is None and run["task_type"] == "classification"
    assert run["include_columns"] == [] and run["exclude_columns"] == ["age"]
    assert run["features_used"] == saved["required_columns"]
    assert run["date_formats"] == {"joined": "day/month/year"}
    assert run["excluded_columns"] == saved["excluded_columns"]
    assert {c["column_name"] for c in run["excluded_columns"]} == {"customer_id", "age"}
    assert all(c["reason"] for c in run["excluded_columns"])
    assert run["best_model"] == saved["model"] and run["model_id"] == saved["model_id"]
    assert run["metrics"] == saved["test_metrics"]
    assert set(run["simple_guess_metrics"]) == set(run["metrics"])
    assert len(run["leaderboard"]) == 4
    assert run["warnings"] == saved["warnings"]
    settings = run["settings"]
    assert settings["random_seed"] == RANDOM_SEED and settings["test_size"] == TEST_SIZE
    assert settings["cv_folds"] == 5
    assert settings["sklearn_version"] == sklearn.__version__
    assert settings["train_rows"] + settings["test_rows"] == 120
    assert run["created_at"] <= run["started_at"] <= run["finished_at"]


@pytest.mark.parametrize("path, kind, folds", [
    ("train-baseline", "baseline", None), ("compare-models", "compare", 5),
])
def test_direct_uploads_are_recorded_without_a_dataset(path, kind, folds):
    assert train(path).status_code == 200

    run = only_run()

    assert run["kind"] == kind and run["status"] == "succeeded"
    assert run["dataset_id"] is None and run["dataset_name"] == "d.csv"
    assert run["settings"]["cv_folds"] == folds
    assert run["metrics"] and run["simple_guess_metrics"] and run["best_model"]
    assert run["model_id"] is None


def test_runs_are_listed_newest_first_and_unknown_runs_are_not_found():
    for path in ("train-baseline", "compare-models"):
        train(path)

    assert [run["kind"] for run in runs()] == ["compare", "baseline"]
    for run_id in ("0" * 32, "abc"):
        assert client.get(f"/runs/{run_id}").status_code == 404


def test_refused_training_is_recorded_with_the_app_message():
    response = train(target_column="nope")
    assert response.status_code == 400

    run = only_run()

    assert run["status"] == "failed" and run["error"] == response.json()["detail"]
    assert run["settings"]["random_seed"] == RANDOM_SEED
    assert run["metrics"] is None and run["finished_at"]


def test_run_without_usable_columns_says_why():
    contents = b"customer_id,y\n" + b"".join(b"%d,%d\n" % (n, n % 2) for n in range(60))

    assert train(contents=contents, target_column="y").status_code == 400

    (column,) = only_run()["excluded_columns"]
    assert column["column_name"] == "customer_id" and column["reason"]


def test_model_no_better_than_guessing_keeps_its_leaderboard():
    contents = b"x,y\n" + b"".join(b"%d,%d\n" % (n % 2, n // 2 % 2) for n in range(200))

    response = train("save-model", contents, target_column="y")
    assert response.status_code == 400 and "simple guessing" in response.json()["detail"]

    run = only_run()
    assert run["status"] == "failed" and len(run["leaderboard"]) == 4
    assert run["simple_guess_metrics"] and run["features_used"] == ["x"]
    assert run["model_id"] is None and model_files() == []


@pytest.mark.parametrize("error, status", [(ValueError, 400), (RuntimeError, 500), (MemoryError, 500)])
def test_library_errors_never_put_cell_values_in_the_history_or_log(monkeypatch, caplog, error, status):
    def fail(*args):
        raise error(f"could not convert string to float: '{SECRET}'")

    monkeypatch.setattr(main, "compare_models", fail)
    with caplog.at_level(logging.DEBUG):
        response = train()

    assert response.status_code == status
    run = only_run()
    assert run["status"] == "failed" and "unexpected" in run["error"]
    assert SECRET not in str(run) and SECRET not in caplog.text
    assert error.__name__ in caplog.text and "test_training_history.py" in caplog.text
    if status == 500:
        assert SECRET not in response.text


def test_history_has_no_rows_of_the_data(caplog):
    df = make_data(120)
    df["note"] = [f"{SECRET} {n}" for n in range(120)]
    df["amount"] = [SECRET if n == 5 else f"{n}.5" for n in range(120)]
    df["joined"] = ["31/31/2026" if n == 7 else f"{n % 28 + 1:02}/05/2026" for n in range(120)]
    with caplog.at_level(logging.DEBUG):
        assert train("save-model", df.to_csv(index=False).encode()).status_code == 200

    run = str(only_run())
    assert SECRET not in run and "31/31" not in run and "31/31" not in caplog.text
    assert SECRET not in caplog.text


@pytest.mark.parametrize("table", ["training_runs", "models"])
def test_refused_database_write_leaves_no_model_and_no_run(table, caplog):
    block_writes(table)

    response = train("save-model")

    assert response.status_code == 500
    assert model_files() == [] and runs() == []
    assert client.get("/models").json()["models"] == []
    assert "Chennai" not in caplog.text and "d.csv" not in caplog.text


@pytest.mark.parametrize("path, key", [("compare-models", "comparison"), ("train-baseline", "training")])
def test_result_is_still_returned_when_the_history_cannot_be_saved(path, key):
    block_writes("training_runs")

    response = train(path)

    assert response.status_code == 200
    assert response.json()[key]["features_used"]
    assert "history" in response.json()[key]["warnings"][-1]


def test_failed_training_keeps_its_own_error_when_the_history_cannot_be_saved():
    block_writes("training_runs")

    response = train(target_column="nope")

    assert response.status_code == 400 and "nope" in response.json()["detail"]


def test_deleting_the_dataset_keeps_its_runs_and_models():
    dataset_id = saved_id(make_csv())
    model_id = client.post(
        f"/datasets/{dataset_id}/save-model", data={"target_column": "churn"}
    ).json()["saved_model"]["model_id"]

    assert client.delete(f"/datasets/{dataset_id}").status_code == 200

    assert files() == []
    run = only_run()
    assert run["dataset_id"] == dataset_id and run["dataset_deleted"] is True
    assert run["dataset_name"] == "my file.csv"
    (model,) = client.get("/models").json()["models"]
    assert model["model_id"] == model_id
    response = client.post(
        "/datasets/predict", files={"file": ("n.csv", make_csv(10), "text/csv")}, data={"model_id": model_id}
    )
    assert response.status_code == 200
