"""An unexpected crash in any endpoint must not write cell values to the log."""

import logging

import pytest
from fastapi.testclient import TestClient

import main

SECRET = "Asha Rao, 9876543210"


@pytest.mark.parametrize("path, function", [
    ("predict", "predict_rows"), ("plan", "plan_training"), ("preview", "summarize_dataset"),
])
def test_crash_is_logged_without_its_message(monkeypatch, caplog, path, function):
    def crash(*args):
        raise RuntimeError(f"cannot use '{SECRET}'")

    monkeypatch.setattr(main, function, crash)
    with caplog.at_level(logging.DEBUG):
        # The client raises every error that the web server would print in full.
        response = TestClient(main.app).post(
            f"/datasets/{path}",
            files={"file": ("d.csv", b"a,b\n1,2\n", "text/csv")},
            data={"target_column": "b", "model_id": "x"},
        )

    assert response.status_code == 500 and SECRET not in response.text
    assert "RuntimeError at test_private_logs.py" in caplog.text
    assert SECRET not in caplog.text
