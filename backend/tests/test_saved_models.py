"""List and delete saved models, including files from before there was a database."""

import asyncio

import pytest
from fastapi.testclient import TestClient

import main
from services import database, predictor
from tests.test_model_trainer import make_data
from tests.test_saved_datasets import block_writes, saved_id
from tests.test_training_history import runs, train

client = TestClient(main.app)


def models():
    return client.get("/models").json()["models"]


def predict(model_id):
    rows = make_data(5).drop(columns="churn").to_csv(index=False).encode()
    return client.post(
        "/datasets/predict", files={"file": ("n.csv", rows, "text/csv")}, data={"model_id": model_id}
    )


@pytest.fixture
def model_id():
    return train("save-model", make_data().to_csv(index=False).encode()).json()["saved_model"]["model_id"]


@pytest.fixture
def older_model_id():
    """A file that was saved without a database entry, as older versions did."""
    return predictor.save_best_model(make_data(), "churn")["model_id"]


def path_of(model_id):
    return predictor.MODEL_DIR / f"{model_id}.joblib"


def test_model_saved_through_an_upload_is_listed(model_id):
    (model,) = models()

    assert model["model_id"] == model_id and model["run_id"] == runs()[0]["run_id"]
    assert model["target_column"] == "churn" and model["task_type"] == "classification"
    assert model["model_type"] in ("logistic_regression", "decision_tree", "random_forest")
    assert model["score_name"] == "balanced_accuracy" and 0 < model["score"] <= 1
    assert model["file_size_bytes"] == path_of(model_id).stat().st_size
    assert model["created_at"] and model["details_known"] and not model["file_missing"]


def test_older_model_is_listed_without_loading_it_and_still_predicts(older_model_id, monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(predictor.joblib, "load", lambda path: pytest.fail("The list loaded a model"))
        (model,) = models()

    assert model["model_id"] == older_model_id and model["details_known"] is False
    assert model["target_column"] is None and model["score"] is None
    assert model["file_size_bytes"] > 0 and model["created_at"]
    assert predict(older_model_id).status_code == 200


def test_only_files_with_a_generated_name_are_listed(model_id):
    for name in ("notes.txt", "model.joblib", f"{'A' * 32}.joblib", f"{'a' * 32}.pkl",
                 f"{'a' * 32}.{'b' * 32}.tmp", f"{'a' * 33}.joblib"):
        (predictor.MODEL_DIR / name).write_bytes(b"x")
    (predictor.MODEL_DIR / f"{'c' * 32}.joblib").mkdir()

    assert [model["model_id"] for model in models()] == [model_id]


def test_delete_removes_the_file_and_entry_but_keeps_the_run(model_id):
    assert client.delete(f"/models/{model_id}").status_code == 200

    assert models() == [] and not path_of(model_id).exists()
    response = predict(model_id)
    assert response.status_code == 404 and "deleted" in response.json()["detail"]
    (run,) = runs()
    assert run["status"] == "succeeded" and run["model_id"] == model_id
    assert run["model_deleted"] is True
    assert client.delete(f"/models/{model_id}").status_code == 404


def test_older_model_can_be_deleted(older_model_id, model_id):
    assert client.delete(f"/models/{older_model_id}").status_code == 200

    assert [model["model_id"] for model in models()] == [model_id]
    assert predict(older_model_id).status_code == 404


@pytest.mark.parametrize("bad_id", ["0" * 32, "abc", "model", "..%2Fsecret", "A" * 32])
def test_unknown_or_unsafe_ids_delete_nothing(bad_id):
    predictor.MODEL_DIR.mkdir()
    (predictor.MODEL_DIR / "model.joblib").write_bytes(b"keep me")

    assert client.delete(f"/models/{bad_id}").status_code == 404
    assert (predictor.MODEL_DIR / "model.joblib").exists()


def test_missing_model_file_gives_404_and_is_marked(model_id):
    path_of(model_id).unlink()

    response = predict(model_id)

    assert response.status_code == 404 and "missing" in response.json()["detail"]
    assert models()[0]["file_missing"] is True
    assert client.delete(f"/models/{model_id}").status_code == 200
    assert models() == []


def test_file_that_disappears_while_loading_gives_404(model_id, monkeypatch):
    def gone(path):
        raise FileNotFoundError(path)

    monkeypatch.setattr(predictor.joblib, "load", gone)

    assert predict(model_id).status_code == 404


def test_failed_delete_keeps_the_model(model_id):
    block_writes("models", "UPDATE")

    assert client.delete(f"/models/{model_id}").status_code == 500
    assert predict(model_id).status_code == 200 and len(models()) == 1


def test_models_and_runs_survive_a_restart(model_id):
    database.close_engine()

    with TestClient(main.app) as restarted:
        (model,) = restarted.get("/models").json()["models"]
        assert len(restarted.get("/runs").json()["runs"]) == 1
    assert model["model_id"] == model_id and predict(model_id).status_code == 200


def test_database_and_file_work_runs_outside_the_event_loop(model_id, monkeypatch):
    on_event_loop = []

    def watch(module, name):
        original = getattr(module, name)

        def spy(*args, **options):
            try:
                asyncio.get_running_loop()
                on_event_loop.append(name)
            except RuntimeError:
                pass
            return original(*args, **options)

        monkeypatch.setattr(module, name, spy)

    watch(database, "get_engine")
    watch(database, "run_migrations")
    watch(predictor, "write_atomically")
    with TestClient(main.app) as started:
        dataset_id = saved_id(make_data().to_csv(index=False).encode())
        for path in ("/datasets", f"/datasets/{dataset_id}", "/runs", "/models"):
            assert started.get(path).status_code == 200
        for path in ("plan", "save-model"):
            response = started.post(f"/datasets/{dataset_id}/{path}", data={"target_column": "churn"})
            assert response.status_code == 200
        assert started.delete(f"/datasets/{dataset_id}").status_code == 200
        assert started.delete(f"/models/{model_id}").status_code == 200

    assert on_event_loop == []
