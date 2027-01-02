"""A model file that cannot be used must lead to a clear answer, not a crash."""

import io

import joblib
import pytest
import sklearn

from services import predictor
from tests.test_model_trainer import make_data
from tests.test_saved_models import path_of, predict

SECRET = "Asha Rao, 9876543210"


def dumped(value):
    file = io.BytesIO()
    joblib.dump(value, file)
    return file.getvalue()


@pytest.fixture(scope="module")
def good_model(shared_storage):
    model_id = predictor.save_best_model(make_data(), "churn")["model_id"]
    return path_of(model_id).read_bytes()


def predict_with(contents):
    model_id = "d" * 32
    predictor.MODEL_DIR.mkdir(exist_ok=True)
    path_of(model_id).write_bytes(contents)
    return predict(model_id)


def assert_is_explained(response):
    assert response.status_code == 400
    assert "damaged" in response.json()["detail"] and "Train" in response.json()["detail"]


@pytest.mark.parametrize("share", [0, 0.1, 0.5, 0.9, 0.99])
def test_cut_off_file_is_explained(good_model, share):
    assert_is_explained(predict_with(good_model[:int(len(good_model) * share)]))


@pytest.mark.parametrize("contents", [
    b"not a model", b"\0" * 1000, dumped([1, 2]), dumped({"a": 1}), dumped(None),
    dumped({"sklearn_version": sklearn.__version__}),
])
def test_other_contents_are_explained(contents):
    assert_is_explained(predict_with(contents))


@pytest.mark.parametrize("error", [ValueError, KeyError, MemoryError, ModuleNotFoundError])
def test_original_error_text_is_never_shown_or_logged(good_model, monkeypatch, caplog, error):
    def fail(path):
        raise error(SECRET)

    monkeypatch.setattr(predictor.joblib, "load", fail)
    response = predict_with(good_model)

    assert_is_explained(response)
    assert SECRET not in response.text and SECRET not in caplog.text
    assert error.__name__ in caplog.text


def test_pipeline_that_loads_but_cannot_predict_is_explained(good_model):
    saved = joblib.load(io.BytesIO(good_model))
    saved["pipeline"].named_steps["model"].classes_ = None

    assert_is_explained(predict_with(dumped(saved)))


def test_disk_error_is_not_called_a_damaged_model(good_model, monkeypatch):
    def fail(path):
        raise OSError(5, "Input/output error")

    monkeypatch.setattr(predictor.joblib, "load", fail)

    assert predict_with(good_model).status_code == 500


def test_intact_model_still_predicts(good_model):
    assert predict_with(good_model).status_code == 200
