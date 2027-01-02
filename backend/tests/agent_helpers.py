"""A fake LLM and small helpers that the agent tests share."""

import json
import threading

import pytest
from fastapi.testclient import TestClient

import main
from services import agent_llm, agent_worker, training_worker
from services.llm_client import LLMError
from tests.test_background_training import wait_until
from tests.test_model_trainer import make_data
from tests.test_saved_datasets import saved_id

ENDED = ("succeeded", "failed", "cancelled")
TIMEOUT = 30


def make_copies(rows=120, copies=5):
    """Return a CSV whose last rows are copies. customer_id makes every other row unique."""
    lines = make_data(rows).to_csv(index=False).splitlines(keepends=True)
    return "".join(lines + lines[1:copies + 1]).encode()


def call(name, **arguments):
    return {"name": name, "arguments": json.dumps(arguments)}


def tool_answer(*calls):
    """Return what an OpenAI-compatible server answers when the model calls tools."""
    return json.dumps({"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [
        {"id": f"x{number}", "type": "function", "function": item} for number, item in enumerate(calls)
    ]}}]})


def text_answer(text):
    return json.dumps({"choices": [{"message": {"role": "assistant", "content": text}}]})


def propose(*actions):
    return tool_answer(call("propose_actions", actions=list(actions)))


REMOVE = {"action": "remove_duplicates", "reason": "Copies repeat.", "evidence_from": "duplicate_check"}


def exclude(column, reason="It may not help.", evidence_from="training_plan", action="exclude_column"):
    return {"action": action, "column": column, "reason": reason, "evidence_from": evidence_from}


class FakeLLM:
    """Answers from a list, or with a function. Keeps every body it was sent."""

    model, host = "fake-model", "llm.example"

    def __init__(self):
        self.answers, self.bodies = [], []
        self.always = None

    def complete(self, body, seconds):
        self.bodies.append(body)
        answer = self.always or self.answers.pop(0)
        answer = answer(json.loads(body)) if callable(answer) else answer
        if isinstance(answer, Exception):
            raise answer
        return answer


@pytest.fixture(autouse=True)
def no_real_llm(monkeypatch):
    """A developer's own settings must never reach the tests."""
    for name in ("LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEY", "LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(agent_worker, "RETRY_SECONDS", 0.01)
    monkeypatch.setattr(training_worker, "RETRY_SECONDS", 0.01)


@pytest.fixture
def llm(monkeypatch):
    fake = FakeLLM()
    monkeypatch.setattr(agent_llm, "create_llm", lambda: fake)
    return fake


@pytest.fixture
def client():
    with TestClient(main.app) as started:
        yield started


def start(client, contents=None, **fields):
    dataset_id = fields.pop("dataset_id", None) or saved_id(contents or make_copies())
    response = client.post("/agent/sessions", json={"dataset_id": dataset_id, "target_column": "churn", **fields})
    assert response.status_code == 202, response.text
    return response.json()["session_id"]


def view(client, session_id):
    response = client.get(f"/agent/sessions/{session_id}")
    assert response.status_code == 200, response.text
    return response.json()["session"]


def reach(client, session_id, *statuses):
    """Wait until the session has one of these statuses, and return it."""
    def check():
        session = view(client, session_id)
        assert session["status"] in statuses or session["status"] not in ENDED, session["error"]
        return session if session["status"] in statuses else None
    return wait_until(check)


def proposed(client, contents=None, **fields):
    return reach(client, start(client, contents, **fields), "waiting_for_approval")


def decisions_for(session, *approved_actions):
    """Approve the proposals with these actions and reject all others."""
    return {"decisions": [
        {"proposal_id": item["proposal_id"],
         "decision": "approve" if item["action"] in approved_actions else "reject"}
        for item in session["proposals"]
    ]}


def decide(client, session, *approved_actions):
    return client.post(
        f"/agent/sessions/{session['session_id']}/decisions", json=decisions_for(session, *approved_actions)
    )


def cancel(client, session_id):
    return client.post(f"/agent/sessions/{session_id}/cancel")


def timeout_error():
    return LLMError("The LLM did not answer in time.", can_retry=True)


def at_the_same_moment(*actions):
    """Run functions in threads that start together. Return their results in order."""
    barrier, results = threading.Barrier(len(actions)), [None] * len(actions)

    def run(number, action):
        barrier.wait()
        results[number] = action()

    threads = [threading.Thread(target=run, args=item) for item in enumerate(actions)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return results
