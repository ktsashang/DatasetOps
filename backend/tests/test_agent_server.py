"""A real server process with an LLM that never answers."""

import signal
import threading
import time

import pytest

from services.run_store import STOPPED_MESSAGE
from tests.agent_helpers import make_copies
from tests.test_agent_llm import INVESTIGATE
from tests.test_llm_client import KEY, reply, serve  # noqa: F401
from tests.test_real_server import start, wait_until  # noqa: F401


@pytest.fixture
def slow_llm(serve, monkeypatch):
    """Answer nothing until the test says so. The server process finds it by its settings."""
    answers, release = list(INVESTIGATE), threading.Event()

    def answer(handler):
        if release.is_set():
            reply(handler, answers.pop(0).encode())
        else:
            release.wait(30)

    server, settings = serve(answer)
    for name, value in (("BASE_URL", settings.base_url), ("MODEL", "m"), ("API_KEY", KEY)):
        monkeypatch.setenv(f"LLM_{name}", value)
    yield server, release
    release.set()


@pytest.mark.parametrize("how", [signal.SIGINT, signal.SIGKILL])
def test_server_stops_quickly_during_an_llm_request_and_then_continues(start, slow_llm, how):
    llm_server, release = slow_llm
    server = start()
    session_id = server.call("POST", "/agent/sessions", json={
        "dataset_id": server.add_dataset(), "target_column": "churn", "use_llm": True,
    }).json()["session_id"]
    wait_until(lambda: llm_server.requests)

    begin = time.monotonic()
    server.process.send_signal(how)
    server.process.wait(60)
    assert time.monotonic() - begin < 5
    release.set()

    server = start()

    def view():
        return server.call("GET", f"/agent/sessions/{session_id}").json()["session"]

    wait_until(lambda: view()["status"] == "waiting_for_approval")
    session = view()
    assert session["method"] == "llm"
    assert [request["status"] for request in session["llm_requests"]] == [
        "interrupted" if how == signal.SIGINT else "sent", "answered", "answered",
    ]
    assert KEY not in server.log.read_text() and KEY not in str(session)


def test_restart_during_training_ends_the_session_and_keeps_the_new_dataset(start, storage):
    server = start(hold=True)
    dataset_id = server.call(
        "POST", "/datasets", files={"file": ("d.csv", make_copies(), "text/csv")}
    ).json()["dataset"]["dataset_id"]
    url = "/agent/sessions/" + server.call(
        "POST", "/agent/sessions", json={"dataset_id": dataset_id, "target_column": "churn"}
    ).json()["session_id"]

    def session():
        return server.call("GET", url).json()["session"]

    wait_until(lambda: session()["status"] == "waiting_for_approval")
    (proposal,) = session()["proposals"]
    server.call("POST", f"{url}/decisions", json={
        "decisions": [{"proposal_id": proposal["proposal_id"], "decision": "approve"}],
    })
    wait_until((storage / "training").exists)
    assert session()["status"] == "training"
    server.process.send_signal(signal.SIGINT)
    server.process.wait(60)

    server = start()

    wait_until(lambda: session()["status"] == "failed")
    assert session()["error"] == STOPPED_MESSAGE and STOPPED_MESSAGE in session()["explanation"]
    assert session()["training_dataset_id"] != dataset_id
    assert len(server.call("GET", "/datasets").json()["datasets"]) == 2
