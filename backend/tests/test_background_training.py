"""Runs that train in the background, one at a time, without blocking the app."""

import asyncio
import logging
import threading
import time
import uuid
from contextlib import contextmanager

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text

import main
from services import dataset_store, predictor, run_store, training_worker
from services.database import write_session
from services.run_store import STOPPED_MESSAGE
from services.training_worker import TrainingWorker
from tests.test_database import make_run
from tests.test_model_trainer import make_data
from tests.test_saved_datasets import block_writes, files, saved_id
from tests.test_training_history import SECRET, make_csv, model_files

# The server has not started here, so nothing trains the runs this client adds.
idle_client = TestClient(main.app)
UNKNOWN_ID = "0" * 32
TIMEOUT = 30


@pytest.fixture
def client():
    """A started app with its worker."""
    with TestClient(main.app) as started:
        yield started


@pytest.fixture(autouse=True)
def quick_retries(monkeypatch):
    monkeypatch.setattr(training_worker, "RETRY_SECONDS", 0.01)


@pytest.fixture
def gate(monkeypatch):
    """Hold every training until the test opens the gate."""
    gate = Gate(training_worker.fit_best_model)
    monkeypatch.setattr(training_worker, "fit_best_model", gate)
    yield gate
    gate.release.set()


class Gate:
    def __init__(self, train):
        self.train = train
        self.started, self.release = threading.Event(), threading.Event()
        self.targets = []

    def __call__(self, df, target_column, *args, **options):
        self.targets.append(target_column)
        self.started.set()
        assert self.release.wait(TIMEOUT)
        return self.train(df, target_column, *args, **options)


def add_run(client, dataset_id, **fields):
    return client.post("/runs", data={"dataset_id": dataset_id, "target_column": "churn", **fields})


def added(client, dataset_id, **fields):
    response = add_run(client, dataset_id, **fields)
    assert response.status_code == 202, response.text
    return response.json()["run_id"]


def view(run_id, client=idle_client):
    return client.get(f"/runs/{run_id}").json()["run"]


def wait_until(condition):
    """Return as soon as the condition holds. Only a broken app reaches the limit."""
    deadline = time.monotonic() + TIMEOUT
    while not (result := condition()):
        assert time.monotonic() < deadline, "The app did not get there in time"
        time.sleep(0.005)
    return result


def finished(run_id):
    wait_until(lambda: view(run_id)["status"] in ("succeeded", "failed"))
    return view(run_id)


def execute(sql):
    with write_session() as session:
        session.execute(text(sql))


@contextmanager
def refuse_updates(condition):
    """Make the database refuse some changes of runs."""
    execute(
        f"CREATE TRIGGER refuse_update BEFORE UPDATE ON training_runs WHEN {condition} "
        "BEGIN SELECT RAISE(ABORT, 'refused'); END"
    )
    yield
    execute("DROP TRIGGER refuse_update")


# Success


def test_run_is_answered_at_once_and_then_succeeds(client, gate):
    dataset_id = saved_id(make_csv())

    response = add_run(client, dataset_id, exclude_columns=["age"])

    assert response.status_code == 202
    assert response.json()["status"] == "queued"
    run_id = response.json()["run_id"]
    assert gate.started.wait(TIMEOUT)
    run = view(run_id)
    assert run["status"] == "running" and run["current_step"]
    assert run["started_at"] and run["finished_at"] is None
    assert run["score"] is None and run["metrics"] is None

    gate.release.set()
    run = finished(run_id)

    assert (run["status"], run["error"], run["current_step"]) == ("succeeded", None, None)
    assert run["kind"] == "save" and run["dataset_id"] == dataset_id
    assert run["exclude_columns"] == ["age"] and "age" not in run["features_used"]
    assert len(run["leaderboard"]) == 4 and run["metrics"] and run["simple_guess_metrics"]
    assert run["created_at"] <= run["started_at"] <= run["finished_at"]
    (model,) = client.get("/models").json()["models"]
    assert model["model_id"] == run["model_id"] and model["run_id"] == run_id
    response = client.post(
        "/datasets/predict",
        files={"file": ("n.csv", make_csv(10), "text/csv")}, data={"model_id": run["model_id"]},
    )
    assert response.status_code == 200


def test_background_run_gives_the_same_result_as_direct_training(client):
    dataset_id = saved_id(make_csv())
    fields = {"target_column": "churn", "task_type": "classification", "include_columns": ["customer_id"]}
    client.post(f"/datasets/{dataset_id}/save-model", data=fields)
    (direct,) = client.get("/runs").json()["runs"]

    background = finished(added(client, dataset_id, **fields))

    direct = view(direct["run_id"])
    own = {"run_id", "model_id", "created_at", "started_at", "finished_at"}
    assert {k: v for k, v in background.items() if k not in own} == {
        k: v for k, v in direct.items() if k not in own
    }


def test_every_step_is_saved_while_training(client, monkeypatch):
    steps, original = [], training_worker.save_step

    def spy(run_id, step):
        original(run_id, step)
        steps.append(view(run_id)["current_step"])

    monkeypatch.setattr(training_worker, "save_step", spy)
    finished(added(client, saved_id(make_csv())))

    assert "Reading" in steps[0] and "Saving" in steps[-1]
    assert [step for step in steps if "random forest" in step and "4 of 4" in step]
    assert len(steps) == len(set(steps)) == 9


def test_score_comes_from_the_stored_metrics():
    client = idle_client
    for target, score_name in (("churn", "balanced_accuracy"), ("monthly_spend", "r2")):
        client.post(
            "/datasets/train-baseline",
            files={"file": ("d.csv", make_csv(), "text/csv")}, data={"target_column": target},
        )
        newest = client.get("/runs").json()["runs"][0]
        assert newest["score_name"] == score_name
        assert newest["score"] == view(newest["run_id"])["metrics"][score_name]


# Refused requests


@pytest.mark.parametrize("fields, status", [
    ({"target_column": "nope"}, 400),
    ({"exclude_columns": ["nope"]}, 400),
    ({"exclude_columns": ["churn"]}, 400),
    ({"include_columns": ["age"], "exclude_columns": ["age"]}, 400),
    ({"target_column": "city", "task_type": "regression"}, 400),
    ({"task_type": "guess"}, 422),
    ({"target_column": ""}, 422),
    ({"dataset_id": UNKNOWN_ID}, 404),
    ({"dataset_id": "../secret"}, 404),
])
def test_refused_request_creates_no_run(fields, status):
    dataset_id = saved_id(make_csv())

    response = add_run(idle_client, **{"dataset_id": dataset_id, **fields})

    assert response.status_code == status and response.json()["detail"]
    assert idle_client.get("/runs").json()["runs"] == []


def test_validation_runs_outside_the_event_loop(monkeypatch):
    on_event_loop, original = [], main.prepare_training_data

    def spy(*args):
        try:
            asyncio.get_running_loop()
            on_event_loop.append(True)
        except RuntimeError:
            on_event_loop.append(False)
        return original(*args)

    monkeypatch.setattr(main, "prepare_training_data", spy)
    added(idle_client, saved_id(make_csv()))

    assert on_event_loop == [False]


def test_simultaneous_requests_cannot_exceed_the_limit():
    dataset_id, barrier, answers = saved_id(make_csv()), threading.Barrier(15), []

    def add():
        barrier.wait()
        answers.append(add_run(idle_client, dataset_id))

    threads = [threading.Thread(target=add) for _ in range(15)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert sorted(answer.status_code for answer in answers) == [202] * 10 + [429] * 5
    refused = next(answer for answer in answers if answer.status_code == 429)
    assert "10" in refused.json()["detail"]
    assert len(idle_client.get("/runs").json()["runs"]) == 10


def test_the_running_run_does_not_count_as_waiting(client, gate):
    dataset_id = saved_id(make_csv())
    added(client, dataset_id)
    assert gate.started.wait(TIMEOUT)

    statuses = [add_run(client, dataset_id).status_code for _ in range(11)]

    assert statuses == [202] * 10 + [429]


def test_refused_insert_gives_an_error_and_no_run():
    dataset_id = saved_id(make_csv())
    block_writes("training_runs")

    response = add_run(idle_client, dataset_id)

    assert response.status_code == 500 and "refused" not in response.text
    assert idle_client.get("/runs").json()["runs"] == []


# Order and survival


def test_two_queued_runs_train_in_order(client, gate):
    dataset_id = saved_id(make_csv())
    ids = [added(client, dataset_id, target_column=name) for name in ("churn", "monthly_spend", "age")]
    assert gate.started.wait(TIMEOUT)
    assert [view(run_id)["status"] for run_id in ids] == ["running", "queued", "queued"]

    gate.release.set()
    runs = [finished(run_id) for run_id in ids]

    assert gate.targets == ["churn", "monthly_spend", "age"]
    for earlier, later in zip(runs, runs[1:]):
        assert earlier["finished_at"] <= later["started_at"]


def test_dataset_deleted_while_queued_fails_only_that_run(client, gate):
    first, doomed = saved_id(make_csv()), saved_id(make_csv())
    added(client, first)
    assert gate.started.wait(TIMEOUT)
    doomed_run, last_run = added(client, doomed), added(client, first)
    assert client.delete(f"/datasets/{doomed}").status_code == 200

    gate.release.set()

    run = finished(doomed_run)
    assert run["status"] == "failed" and "deleted" in run["error"]
    assert finished(last_run)["status"] == "succeeded"


@pytest.mark.parametrize("error", [RuntimeError, ValueError, MemoryError, KeyError])
def test_worker_survives_a_crash_without_storing_cell_values(client, monkeypatch, caplog, error):
    original = training_worker.fit_best_model

    def crash(*args, **options):
        monkeypatch.setattr(training_worker, "fit_best_model", original)
        raise error(f"cannot use '{SECRET}'")

    monkeypatch.setattr(training_worker, "fit_best_model", crash)
    dataset_id = saved_id(make_csv())
    with caplog.at_level(logging.DEBUG):
        run = finished(added(client, dataset_id))

    assert run["status"] == "failed" and "unexpected" in run["error"]
    assert SECRET not in str(run) and SECRET not in caplog.text
    assert error.__name__ in caplog.text
    assert finished(added(client, dataset_id))["status"] == "succeeded"


def test_model_no_better_than_guessing_fails_with_its_leaderboard(client):
    contents = b"x,y\n" + b"".join(b"%d,%d\n" % (n % 2, n // 2 % 2) for n in range(200))

    run = finished(added(client, saved_id(contents), target_column="y"))

    assert run["status"] == "failed" and "simple guessing" in run["error"]
    assert len(run["leaderboard"]) == 4 and run["simple_guess_metrics"]
    assert run["model_id"] is None and model_files() == []


def test_other_requests_are_answered_during_training(client, gate):
    dataset_id = saved_id(make_csv())
    added(client, dataset_id)
    assert gate.started.wait(TIMEOUT)

    for path in ("/health", "/datasets", f"/datasets/{dataset_id}", "/runs", "/models"):
        assert client.get(path).status_code == 200
    response = client.post(f"/datasets/{dataset_id}/train-baseline", data={"target_column": "churn"})

    assert response.status_code == 200
    assert not gate.release.is_set()


# A failing database


def test_training_continues_when_a_step_cannot_be_saved(client):
    dataset_id = saved_id(make_csv())
    with refuse_updates("OLD.status = 'running' AND NEW.status = 'running'"):
        run = finished(added(client, dataset_id))

    assert run["status"] == "succeeded" and run["model_id"]


def test_refused_model_row_removes_the_file_and_fails_the_run(client, caplog):
    dataset_id = saved_id(make_csv())
    block_writes("models")

    run = finished(added(client, dataset_id))

    assert run["status"] == "failed" and "could not be saved" in run["error"]
    assert run["model_id"] is None and run["metrics"] is None and model_files() == []
    assert "my file" not in caplog.text and "Chennai" not in caplog.text
    execute("DROP TRIGGER refuse")
    assert finished(added(client, dataset_id))["status"] == "succeeded"


def test_lost_run_is_marked_as_failed_once_the_database_works_again(client, gate):
    """No other run follows, so the worker must try again on its own."""
    dataset_id = saved_id(make_csv())
    run_id = added(client, dataset_id)
    assert gate.started.wait(TIMEOUT)
    with refuse_updates("NEW.status IN ('succeeded', 'failed')"):
        worker = main.app.state.worker
        gate.release.set()
        wait_until(lambda: worker.has_lost_run)
        assert view(run_id)["status"] == "running" and model_files() == []

    run = finished(run_id)

    assert run["status"] == "failed" and "could not be saved" in run["error"]
    assert finished(added(client, dataset_id))["status"] == "succeeded"


def test_run_stays_queued_until_the_database_can_start_it(client):
    dataset_id = saved_id(make_csv())
    with refuse_updates("NEW.status = 'running'"):
        run_id = added(client, dataset_id)
        wait_until(lambda: main.app.state.worker.has_lost_run)
        assert view(run_id)["status"] == "queued"

    assert finished(run_id)["status"] == "succeeded"


# Ended runs


@pytest.mark.parametrize("error", [None, RuntimeError("late")])
def test_a_failed_run_never_changes_or_gets_a_model(client, gate, monkeypatch, error):
    if error:
        def fail(*args, **options):
            raise error
        gate.train = fail
    dataset_id = saved_id(make_csv())
    run_id = added(client, dataset_id)
    assert gate.started.wait(TIMEOUT)
    assert run_store.fail_unfinished_runs("Ended by the test.") == 1
    before = view(run_id)

    gate.release.set()
    finished(added(client, dataset_id, target_column="age"))

    assert view(run_id) == before and before["error"] == "Ended by the test."
    assert run_id not in {path.stem for path in model_files()}


def test_ending_a_run_is_one_conditional_update():
    with write_session() as session:
        session.add(make_run(status="running"))

    assert run_store.fail_run("a" * 32, "first") is True
    assert run_store.fail_run("a" * 32, "second") is False
    assert view("a" * 32)["error"] == "first"


# Stopping


def start_worker():
    worker = TrainingWorker()
    worker.start()
    return worker


def test_stop_fails_the_current_and_the_waiting_runs(gate):
    worker, dataset_id = start_worker(), saved_id(make_csv())
    ids = [added(idle_client, dataset_id) for _ in range(3)]
    worker.wake()
    assert gate.started.wait(TIMEOUT)

    begin = time.monotonic()
    ended = worker.stop()

    assert ended is False  # scikit-learn cannot be interrupted, only abandoned
    assert time.monotonic() - begin < training_worker.STOP_SECONDS + 1
    for run_id in ids:
        run = view(run_id)
        assert (run["status"], run["error"]) == ("failed", STOPPED_MESSAGE)
        assert run["finished_at"]

    gate.release.set()
    worker.join()
    assert model_files() == [] and {view(run_id)["status"] for run_id in ids} == {"failed"}


def test_stop_of_an_idle_worker_is_immediate():
    worker = start_worker()

    assert worker.stop() is True


@pytest.fixture
def slow_save(monkeypatch):
    """Hold the save after the file was written, before its row is stored."""
    started, release = threading.Event(), threading.Event()
    original = run_store.build_model_entry

    def hold(result):
        started.set()
        assert release.wait(TIMEOUT)
        return original(result)

    monkeypatch.setattr(run_store, "build_model_entry", hold)
    yield started, release
    release.set()


def test_stop_waits_for_a_save_that_has_started(slow_save, monkeypatch):
    started, release = slow_save
    monkeypatch.setattr(training_worker, "STOP_SECONDS", TIMEOUT)
    worker, dataset_id = start_worker(), saved_id(make_csv())
    run_id = added(idle_client, dataset_id)
    worker.wake()
    assert started.wait(TIMEOUT)
    answers = []
    stopping = threading.Thread(target=lambda: answers.append(worker.stop()))
    stopping.start()
    wait_until(lambda: worker.is_stopping)
    assert answers == []

    release.set()
    stopping.join()

    assert answers == [True]
    run = view(run_id)
    assert run["status"] == "succeeded" and run["model_id"]
    assert [path.stem for path in model_files()] == [run["model_id"]]


def test_time_limit_wins_when_a_save_hangs_and_the_next_start_cleans_up(slow_save, monkeypatch):
    started, release = slow_save
    monkeypatch.setattr(training_worker, "STOP_SECONDS", 0.05)
    worker, dataset_id = start_worker(), saved_id(make_csv())
    run_id = added(idle_client, dataset_id)
    worker.wake()
    assert started.wait(TIMEOUT)

    assert worker.stop() is False
    assert [path.stem for path in model_files()] == [run_id]  # what a killed process leaves

    training_worker.clean_up()
    assert view(run_id)["error"] == STOPPED_MESSAGE and model_files() == []

    release.set()
    worker.join()
    assert view(run_id)["status"] == "failed" and view(run_id)["model_id"] is None


def test_stop_ends_in_time_when_the_database_hangs(gate, monkeypatch):
    monkeypatch.setattr(training_worker, "STOP_SECONDS", 0.05)
    hang = threading.Event()
    monkeypatch.setattr(training_worker, "fail_unfinished_runs", lambda *args: hang.wait(TIMEOUT))
    worker, dataset_id = start_worker(), saved_id(make_csv())
    run_id = added(idle_client, dataset_id)
    worker.wake()
    assert gate.started.wait(TIMEOUT)

    begin = time.monotonic()
    worker.stop()

    assert time.monotonic() - begin < 5 and view(run_id)["status"] == "running"
    hang.set()
    gate.release.set()
    worker.join()


# Starting again


def test_restart_fails_unfinished_runs_and_keeps_the_others(storage):
    statuses = ("queued", "running", "failed", "succeeded")
    ids = {status: uuid.uuid4().hex for status in statuses}
    with write_session() as session:
        for status, run_id in ids.items():
            session.add(make_run(id=run_id, status=status))

    with TestClient(main.app) as client:
        runs = {status: view(run_id, client) for status, run_id in ids.items()}

    for status in ("queued", "running"):
        assert (runs[status]["status"], runs[status]["error"]) == ("failed", STOPPED_MESSAGE)
        assert runs[status]["finished_at"]
    assert runs["failed"]["error"] is None and runs["succeeded"]["status"] == "succeeded"


def test_restart_deletes_only_model_files_of_unfinished_runs():
    """An unlisted file can be an older model, so its name alone proves nothing."""
    listed = idle_client.post(
        "/datasets/save-model",
        files={"file": ("d.csv", make_csv(), "text/csv")}, data={"target_column": "churn"},
    ).json()["saved_model"]["model_id"]
    older = predictor.save_best_model(make_data(), "churn")["model_id"]
    left_over, ended = uuid.uuid4().hex, uuid.uuid4().hex
    with write_session() as session:
        session.add(make_run(id=left_over, status="running"))
        session.add(make_run(id=ended, status="failed"))
    for model_id in (left_over, ended):
        predictor.model_path(model_id).write_bytes(b"model")

    with TestClient(main.app) as client:
        models = {model["model_id"] for model in client.get("/models").json()["models"]}

    assert models == {path.stem for path in model_files()} == {listed, older, ended}


def test_restart_deletes_only_temporary_files_with_our_names():
    ours, other = f"{'a' * 32}.{'b' * 32}.tmp", [
        "notes.tmp", f"{'a' * 32}.tmp", f"{'g' * 32}.{'b' * 32}.tmp", f"{'a' * 32}.{'b' * 32}.tmp.csv",
        f"x{'a' * 32}.{'b' * 32}.tmp",
    ]
    for folder in (predictor.MODEL_DIR, dataset_store.DATASET_DIR):
        folder.mkdir()
        for name in (ours, *other):
            (folder / name).write_bytes(b"x")

    with TestClient(main.app):
        pass

    assert {path.name for path in model_files()} == set(other) and files() == sorted(other)
