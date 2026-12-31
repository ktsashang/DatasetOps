"""Slow work must run in a thread, or one request freezes all the others."""

import asyncio

import pandas as pd
import pytest
from fastapi.testclient import TestClient

import main

client = TestClient(main.app)


@pytest.mark.parametrize("path, function, fields", [
    ("train-baseline", "train_baseline_model", {"target_column": "b"}),
    ("compare-models", "compare_models", {"target_column": "b"}),
    ("save-model", "save_best_model", {"target_column": "b"}),
    ("predict", "predict_rows", {"model_id": "x"}),
    ("profile-columns", "profile_columns", {}),
    ("preview", "summarize_dataset", {}),
    ("plan", "plan_training", {"target_column": "b"}),
])
def test_slow_work_runs_outside_the_event_loop(monkeypatch, path, function, fields):
    on_event_loop = []

    def spy(*args, **options):
        try:
            asyncio.get_running_loop()
            on_event_loop.append(True)
        except RuntimeError:
            on_event_loop.append(False)
        return {}

    monkeypatch.setattr(main, function, spy)
    response = client.post(
        f"/datasets/{path}",
        files={"file": ("d.csv", b"a,b\n1,2\n", "text/csv")},
        data=fields,
    )

    assert response.status_code == 200
    assert on_event_loop == [False]


@pytest.mark.parametrize("path, fields", [
    ("remove-duplicates", {"approved": "true"}),
    ("apply-cleaning", {"target_column": "b", "approved_columns": "a"}),
])
def test_csv_output_is_built_outside_the_event_loop(monkeypatch, path, fields):
    on_event_loop = []
    original = pd.DataFrame.to_csv

    def spy(self, *args, **options):
        try:
            asyncio.get_running_loop()
            on_event_loop.append(True)
        except RuntimeError:
            on_event_loop.append(False)
        return original(self, *args, **options)

    monkeypatch.setattr(pd.DataFrame, "to_csv", spy)
    response = client.post(
        f"/datasets/{path}",
        files={"file": ("d.csv", b"a,b\n1,2\n1,2\n,3\n", "text/csv")},
        data=fields,
    )

    assert response.status_code == 200
    assert on_event_loop == [False]
