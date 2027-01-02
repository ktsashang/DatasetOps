"""Train the waiting runs one at a time, in one background thread.

The database is the queue, so no waiting run is only in memory. The thread is a daemon:
scikit-learn cannot be interrupted, and a daemon thread does not keep the app alive.
"""

import logging
import time
from collections.abc import Callable
from threading import Event, Lock, Thread
from typing import Any

from services import dataset_store, predictor
from services.database import SQLAlchemyError
from services.dataset_store import DatasetNotFoundError, read_dataset
from services.errors import UserInputError, describe_error
from services.predictor import fit_best_model, remove_temporary_files, write_model_file
from services.run_store import (
    STOPPED_MESSAGE,
    RunEndedError,
    clean_up_after_stop,
    describe_failure,
    fail_run,
    fail_unfinished_runs,
    finish_run,
    save_step,
    start_next_run,
)

logger = logging.getLogger(__name__)

# How long the worker waits before it uses a failing database again.
RETRY_SECONDS = 3
# The server must exit within about 5 seconds, so stopping gets a little less.
STOP_SECONDS = 4
NOT_SAVED_MESSAGE = "The result could not be saved, so there is no model. Please train again."


def clean_up() -> None:
    """Repair what an earlier server left behind. Call this before a worker starts."""
    clean_up_after_stop()
    for folder in (predictor.MODEL_DIR, dataset_store.DATASET_DIR):
        remove_temporary_files(folder)


class TrainingStopped(Exception):
    """Raised inside a run to leave it when the server stops."""


class TrainingWorker:
    """One thread that trains. Create a new worker for every start of the app.

    ``on_change`` is called in this thread when a run has started or ended, so others
    do not have to ask again and again. It must return at once.
    """

    def __init__(self, on_change: Callable[[], None] = lambda: None) -> None:
        self._on_change = on_change
        self._thread = Thread(target=self._work, name="training worker", daemon=True)
        self._wake = Event()
        self._stopping = Event()
        # Held while a model file and its row are saved. Stopping waits for it.
        self._saving = Lock()
        # Whether a run may still be stored as running although nothing trains it.
        self.has_lost_run = False

    @property
    def is_stopping(self) -> bool:
        """Return whether the worker was told to stop."""
        return self._stopping.is_set()

    def start(self) -> None:
        """Begin to train waiting runs."""
        self._thread.start()

    def wake(self) -> None:
        """Say that there is a new run."""
        self._wake.set()

    def join(self) -> None:
        """Wait until the thread has ended."""
        self._thread.join()

    def stop(self) -> bool:
        """Fail all unfinished runs and stop. Return whether the thread has ended.

        A save that has started may finish first, and none can start afterwards. If the
        disk or database hangs, the time limit wins and the next start cleans up.
        """
        deadline = time.monotonic() + STOP_SECONDS
        self._stopping.set()
        self._wake.set()
        if self._saving.acquire(timeout=STOP_SECONDS):
            self._saving.release()
            # In a thread of its own, because a database can hang for longer.
            marking = Thread(target=self._fail_all, daemon=True)
            marking.start()
            marking.join(max(0.0, deadline - time.monotonic()))
            # An idle worker ends at once. One that is training is left behind.
            self._thread.join(min(0.5, max(0.0, deadline - time.monotonic())))
        return not self._thread.is_alive()

    def _fail_all(self) -> None:
        try:
            fail_unfinished_runs(STOPPED_MESSAGE)
        except Exception as error:
            logger.error("Unfinished runs were not marked as failed: %s", describe_error(error))

    def _work(self) -> None:
        """Train run after run. No error may end this loop."""
        while not self.is_stopping:
            if self.has_lost_run:
                self._stopping.wait(RETRY_SECONDS)
            try:
                found_run = not self.is_stopping and self._train_next()
            except Exception as error:
                if not self.has_lost_run:  # log a long outage only once
                    logger.error("The worker will try again: %s", describe_error(error))
                self.has_lost_run = True
                continue
            self._on_change()
            if not found_run and not self.has_lost_run:
                self._wake.wait()
                self._wake.clear()

    def _train_next(self) -> bool:
        """Train the oldest waiting run. Return False if there is none."""
        if self.has_lost_run:
            # Nothing is training now, so every run stored as running was lost.
            fail_unfinished_runs(NOT_SAVED_MESSAGE, ("running",))
            self.has_lost_run = False
        run = start_next_run()
        if run is None:
            return False
        self._on_change()
        try:
            self._train(run)
        except (TrainingStopped, RunEndedError):
            logger.warning("A training run was ended before it finished.")
        except Exception as error:
            if not self.is_stopping:
                failure = describe_failure(run["settings"], error)
                fail_run(run["run_id"], failure.pop("error"), **failure)
        return True

    def _train(self, run: dict[str, Any]) -> None:
        def on_step(step: str) -> None:
            if self.is_stopping:
                raise TrainingStopped
            try:
                save_step(run["run_id"], step)
            except SQLAlchemyError as error:
                logger.error("The current step was not saved: %s", describe_error(error))

        on_step("Reading the dataset")
        try:
            df = read_dataset(run["dataset_id"]).dataframe
        except DatasetNotFoundError:
            raise UserInputError(
                "The dataset was deleted, or its file is missing, so training could not start."
            ) from None
        contents, result = fit_best_model(df, *run["choices"], on_step=on_step)
        on_step("Saving the model")
        with self._saving:
            if self.is_stopping:
                raise TrainingStopped
            try:
                write_model_file(contents, run["run_id"])
                finish_run(run["run_id"], run["settings"], result)
            except (SQLAlchemyError, OSError) as error:
                logger.error("A result was not saved: %s", describe_error(error))
                raise UserInputError(NOT_SAVED_MESSAGE) from None
