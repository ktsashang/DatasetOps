"""Start, stop and kill real server processes. Nothing here uses the real storage."""

import os
import signal
import socket
import sqlite3
import subprocess
import sys
import time

import httpx2
import pytest

from services.database import BACKEND_DIR
from services.run_store import STOPPED_MESSAGE
from tests.test_training_history import make_csv

TIMEOUT = 60


def wait_until(condition):
    """Return as soon as the condition holds. Only a broken server reaches the limit."""
    deadline = time.monotonic() + TIMEOUT
    while not (result := condition()):
        assert time.monotonic() < deadline, "The server did not get there in time"
        time.sleep(0.02)
    return result


class Server:
    """One server process, with its log in a file."""

    def __init__(self, folder, port, log, *options, hold=False):
        self.url, self.log = f"http://127.0.0.1:{port}", folder / log
        environment = {**os.environ, "TEST_STORAGE": str(folder), "DATABASE_URL": f"sqlite:///{folder / 'server.db'}"}
        if hold:
            environment["HOLD_TRAINING"] = "1"
        with self.log.open("wb") as output:
            self.process = subprocess.Popen(
                [sys.executable, "-m", "uvicorn", "tests.server_app:app", "--port", str(port), *options],
                cwd=BACKEND_DIR, env=environment, stdout=output, stderr=subprocess.STDOUT,
            )

    def call(self, method, path, **options):
        return httpx2.request(method, self.url + path, timeout=TIMEOUT, **options)

    def is_up(self):
        assert self.process.poll() is None, self.log.read_text()
        try:
            return self.call("GET", "/health").status_code == 200
        except httpx2.TransportError:
            return False

    def add_dataset(self):
        response = self.call("POST", "/datasets", files={"file": ("d.csv", make_csv(), "text/csv")})
        return response.json()["dataset"]["dataset_id"]

    def add_run(self, dataset_id):
        response = self.call("POST", "/runs", data={"dataset_id": dataset_id, "target_column": "churn"})
        assert response.status_code == 202, response.text
        return response.json()["run_id"]

    def view(self, run_id):
        return self.call("GET", f"/runs/{run_id}").json()["run"]

    def finished(self, run_id):
        wait_until(lambda: self.view(run_id)["status"] in ("succeeded", "failed"))
        return self.view(run_id)


@pytest.fixture
def start(storage):
    """Return a function that starts servers. All of them end with the test."""
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    servers = []

    def start_server(*options, wait=True, **settings):
        servers.append(Server(storage, port, f"server{len(servers)}.log", *options, **settings))
        if wait:
            wait_until(servers[-1].is_up)
        return servers[-1]

    yield start_server
    for server in servers:
        if server.process.poll() is None:
            server.process.terminate()
            try:
                server.process.wait(10)
            except subprocess.TimeoutExpired:
                server.process.kill()
                server.process.wait()


def stored_runs(storage):
    """Read the runs without the app, because starting it would repair them."""
    with sqlite3.connect(storage / "server.db") as connection:
        return dict(
            (run_id, (status, error))
            for run_id, status, error in connection.execute("SELECT id, status, error FROM training_runs")
        )


def model_files(storage):
    return list((storage / "models").glob("*"))


def test_ctrl_c_during_training_stops_the_server_within_5_seconds(start, storage):
    server = start(hold=True)
    dataset_id = server.add_dataset()
    ids = [server.add_run(dataset_id) for _ in range(3)]
    wait_until((storage / "training").exists)

    begin = time.monotonic()
    server.process.send_signal(signal.SIGINT)
    server.process.wait(TIMEOUT)

    assert time.monotonic() - begin < 5
    assert stored_runs(storage) == {run_id: ("failed", STOPPED_MESSAGE) for run_id in ids}
    assert model_files(storage) == []


def test_killed_server_leaves_a_failed_run_and_trains_again(start, storage):
    server = start(hold=True)
    dataset_id = server.add_dataset()
    killed_run = server.add_run(dataset_id)
    wait_until((storage / "training").exists)
    server.process.kill()
    server.process.wait(TIMEOUT)
    assert stored_runs(storage) == {killed_run: ("running", None)}

    server = start()

    run = server.view(killed_run)
    assert (run["status"], run["error"]) == ("failed", STOPPED_MESSAGE)
    assert server.call("GET", "/models").json()["models"] == [] and model_files(storage) == []
    run = server.finished(server.add_run(dataset_id))
    assert run["status"] == "succeeded"
    assert [model["model_id"] for model in server.call("GET", "/models").json()["models"]] == [run["model_id"]]


def test_second_copy_stops_and_changes_nothing(start, storage):
    first = start(hold=True)
    dataset_id = first.add_dataset()
    ids = [first.add_run(dataset_id) for _ in range(2)]
    wait_until((storage / "training").exists)
    (storage / "models").mkdir(exist_ok=True)
    being_written = storage / "models" / f"{'a' * 32}.{'b' * 32}.tmp"
    being_written.write_bytes(b"half")

    second = start(wait=False)

    assert second.process.wait(TIMEOUT) != 0
    assert "DatasetOps is already running" in second.log.read_text()
    assert being_written.exists()
    assert [first.view(run_id)["status"] for run_id in ids] == ["running", "queued"]
    (storage / "release").touch()
    assert [first.finished(run_id)["status"] for run_id in ids] == ["succeeded"] * 2


def test_reload_restarts_the_app(start, storage):
    watched = storage / "watched"
    watched.mkdir()
    server = start("--reload", "--reload-dir", str(watched))

    def starts():
        return server.log.read_text().count("Application startup complete")

    def change_a_file_until_it_restarts():
        (watched / "changed.py").write_text(f"# {time.monotonic()}")
        return starts() >= 2

    wait_until(change_a_file_until_it_restarts)
    wait_until(server.is_up)

    assert "already running" not in server.log.read_text()
