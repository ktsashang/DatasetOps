"""The API never guesses a target: a bad choice is always refused."""

import pytest
from fastapi.testclient import TestClient

import services.predictor as predictor
from main import app
from tests.test_model_trainer import make_data

ENDPOINTS = ["analyze-target", "plan", "train-baseline", "compare-models", "save-model"]


@pytest.fixture(autouse=True)
def model_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(predictor, "MODEL_DIR", tmp_path)
    return tmp_path


def post(endpoint, data):
    return TestClient(app).post(
        f"/datasets/{endpoint}",
        files={"file": ("d.csv", make_data().to_csv(index=False).encode(), "text/csv")},
        data=data,
    )


@pytest.mark.parametrize("endpoint", ENDPOINTS)
@pytest.mark.parametrize("data", [{}, {"target_column": ""}], ids=["missing", "empty"])
def test_missing_target_is_refused(endpoint, data, model_folder):
    response = post(endpoint, data)

    assert response.status_code == 422
    error = response.json()["detail"][0]
    assert error["loc"] == ["body", "target_column"]
    assert error["msg"] == "Field required"
    assert list(model_folder.iterdir()) == []


@pytest.mark.parametrize("endpoint", ENDPOINTS)
@pytest.mark.parametrize("target", ["   ", "unknown"])
def test_blank_or_unknown_target_is_refused(endpoint, target, model_folder):
    response = post(endpoint, {"target_column": target})

    assert response.status_code == 400
    assert response.json()["detail"] == f"Target column {target!r} does not exist."
    assert list(model_folder.iterdir()) == []
