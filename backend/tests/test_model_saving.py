"""A model file is either complete or absent, even when saving fails."""

import os

import joblib
import pytest
from fastapi.testclient import TestClient

import services.predictor as predictor
from main import app
from tests.test_model_trainer import make_data


@pytest.fixture(autouse=True)
def model_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(predictor, "MODEL_DIR", tmp_path)
    return tmp_path


def fail_halfway(contents, file):
    file.write(b"half a model")
    raise OSError("No space left on device")


def refuse_replace(source, target):
    raise PermissionError("Replace refused")


def test_interrupted_save_leaves_no_files(model_folder, monkeypatch):
    monkeypatch.setattr(predictor.joblib, "dump", fail_halfway)

    with pytest.raises(OSError, match="No space"):
        predictor.save_best_model(make_data(), "churn")

    assert list(model_folder.iterdir()) == []


def test_content_that_cannot_be_serialized_leaves_no_files(model_folder):
    with pytest.raises(Exception, match="pickle"):
        predictor._write_model(
            {"data": b"x" * 100_000, "bad": lambda: None},
            model_folder / "model.joblib",
        )

    assert list(model_folder.iterdir()) == []


def test_keyboard_interrupt_also_cleans_up(model_folder, monkeypatch):
    def interrupt(contents, file):
        file.write(b"half a model")
        raise KeyboardInterrupt

    monkeypatch.setattr(predictor.joblib, "dump", interrupt)
    with pytest.raises(KeyboardInterrupt):
        predictor._write_model({}, model_folder / "model.joblib")

    assert list(model_folder.iterdir()) == []


@pytest.mark.parametrize("where", ["dump", "replace"])
def test_failed_save_keeps_the_existing_model(model_folder, monkeypatch, where):
    path = model_folder / "model.joblib"
    predictor._write_model({"version": 1}, path)
    before = path.read_bytes()
    if where == "dump":
        monkeypatch.setattr(predictor.joblib, "dump", fail_halfway)
    else:
        monkeypatch.setattr(predictor.os, "replace", refuse_replace)

    with pytest.raises(OSError):
        predictor._write_model({"version": 2}, path)

    assert path.read_bytes() == before
    assert list(model_folder.iterdir()) == [path]


def test_file_is_complete_and_in_the_same_folder_before_it_is_moved(model_folder, monkeypatch):
    moves = []
    original = os.replace

    def spy(source, target):
        moves.append((source.parent == target.parent, joblib.load(source), target.exists()))
        original(source, target)

    monkeypatch.setattr(predictor.os, "replace", spy)
    predictor._write_model({"version": 1}, model_folder / "model.joblib")

    assert moves == [(True, {"version": 1}, False)]


def test_successful_save_keeps_the_file_name_and_predicts(model_folder):
    model_id = predictor.save_best_model(make_data(), "churn")["model_id"]

    assert [path.name for path in model_folder.iterdir()] == [f"{model_id}.joblib"]
    assert predictor.MODEL_ID_PATTERN.fullmatch(model_id)
    rows = make_data(5).drop(columns="churn")
    assert len(predictor.predict_rows(model_id, rows)["predictions"]) == 5


def test_api_reports_a_failed_save(model_folder, monkeypatch):
    monkeypatch.setattr(predictor.os, "replace", refuse_replace)
    client = TestClient(app, raise_server_exceptions=False)

    response = client.post(
        "/datasets/save-model",
        files={"file": ("d.csv", make_data().to_csv(index=False).encode(), "text/csv")},
        data={"target_column": "churn"},
    )

    assert response.status_code == 500
    assert list(model_folder.iterdir()) == []
