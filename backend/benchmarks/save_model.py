"""Measure how long save-model takes, how big the file is and how well it scores.

This is slow, so it is not part of the test suite. Run it from backend/:

    python benchmarks/save_model.py

To compare with another version, give the path of its backend folder:

    python benchmarks/save_model.py --backend /path/to/other/backend
"""

import argparse
import importlib.util
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

TASK_TYPES = ("classification", "regression")


def make_csv(rows: int, task_type: str) -> bytes:
    """Return 10 generated feature columns and a target that a forest suits."""
    rng = np.random.default_rng(0)
    df = pd.DataFrame({
        f"number_{i}": rng.normal(size=rows).round(3) for i in range(7)
    })
    for i in range(3):
        df[f"category_{i}"] = rng.choice(list("abcde"), rows)
    signal = (
        df["number_0"] + df["number_1"] * df["number_2"]
        + np.sin(2 * df["number_3"]) + 1.5 * (df["category_0"] == "a")
        + rng.normal(size=rows)
    )
    if task_type == "classification":
        df["target"] = np.where(signal > signal.median(), "yes", "no")
    else:
        df["target"] = signal.round(3)
    return df.to_csv(index=False).encode()


def measure(rows: int, task_type: str) -> str:
    """Save one model through the API, in a temporary folder, and describe it."""
    from fastapi.testclient import TestClient

    import services.predictor as predictor
    from main import app

    contents = make_csv(rows, task_type)
    with tempfile.TemporaryDirectory() as folder:
        predictor.MODEL_DIR = Path(folder)
        # Versions without a database have nothing to prepare.
        if importlib.util.find_spec("services.database"):
            from services import database

            os.environ["DATABASE_URL"] = f"sqlite:///{Path(folder) / 'benchmark.db'}"
            database.run_migrations()
        start = time.perf_counter()
        response = TestClient(app).post(
            "/datasets/save-model",
            files={"file": ("data.csv", contents, "text/csv")},
            data={"target_column": "target", "task_type": task_type},
        )
        seconds = time.perf_counter() - start
        response.raise_for_status()
        saved = response.json()["saved_model"]
        size = (Path(folder) / f"{saved['model_id']}.joblib").stat().st_size
    score = "balanced_accuracy" if task_type == "classification" else "r2"
    return (
        f"{rows:>6} rows  {task_type:<14}  {seconds:6.1f} s  {size / 1e6:6.1f} MB  "
        f"{score} {saved['test_metrics'][score]:.4f}  {saved['model']}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--backend", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--rows", type=int, nargs="+", default=[10_000, 60_000])
    parser.add_argument("--task-types", nargs="+", choices=TASK_TYPES, default=TASK_TYPES)
    options = parser.parse_args()

    sys.path.insert(0, str(options.backend.resolve()))
    for rows in options.rows:
        for task_type in options.task_types:
            print(measure(rows, task_type), flush=True)


if __name__ == "__main__":
    main()
