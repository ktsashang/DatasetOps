"""The real app for tests that start a server process. Not used by the app itself.

TEST_STORAGE is the folder for the database, datasets and models. If HOLD_TRAINING is
set, scikit-learn keeps training until the file "release" appears in that folder, so
a test can act during training without guessing how long it takes.
"""

import os
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from services import dataset_store, predictor, training_worker

STORAGE = Path(os.environ["TEST_STORAGE"])
predictor.MODEL_DIR = STORAGE / "models"
dataset_store.DATASET_DIR = STORAGE / "datasets"
fit_best_model = training_worker.fit_best_model


def keep_training_until_released(*args, **options):
    rows = np.random.default_rng(0).normal(size=(20_000, 10))
    (STORAGE / "training").touch()
    while not (STORAGE / "release").exists():
        RandomForestClassifier(50, n_jobs=-1).fit(rows, rows[:, 0] > 0)
    return fit_best_model(*args, **options)


if os.environ.get("HOLD_TRAINING"):
    training_worker.fit_best_model = keep_training_until_released

from main import app  # noqa: E402, F401
