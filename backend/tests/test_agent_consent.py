"""The user agrees to one server and one model. Nothing is ever sent to another one."""

import json

import pytest
from sqlalchemy import update

from services import agent_store
from services.database import AgentStep, utc_now, write_session
from services.llm_client import HttpLLM, LLMSettings
from tests.agent_helpers import (  # noqa: F401
    client, decide, llm, make_copies, no_real_llm, proposed, reach, start, text_answer, timeout_error, view,
)
from tests.test_agent_sessions import GOOD_TEXT, INVESTIGATE
from tests.test_llm_client import KEY, set_up
from tests.test_saved_datasets import saved_id

SHOWN = {"llm_server": "llm.example", "llm_model": "fake-model"}


def post(client, **fields):
    return client.post("/agent/sessions", json={
        "dataset_id": saved_id(make_copies()), "target_column": "churn", "use_llm": True, **fields,
    })


def server_of(address):
    return HttpLLM(LLMSettings(address, "m")).host


# What the page shows before anyone agrees


def test_page_can_ask_which_llm_would_be_used(client, monkeypatch):
    set_up(monkeypatch, "https://llm.example:8443/secret-path/v1", model="some-model")

    response = client.get("/agent/llm")

    assert response.status_code == 200
    assert response.json() == {
        "available": True, "server": "https://llm.example:8443", "model": "some-model", "reason": None,
    }
    assert KEY not in response.text and "secret-path" not in response.text


@pytest.mark.parametrize("url, key, word", [
    (None, KEY, "LLM_BASE_URL"), ("http://llm.example/v1", KEY, "https"),
    ("https://me:hunter2@llm.example/v1", KEY, "password"), ("https://llm.example/v1", "sk secret", "LLM_API_KEY"),
])
def test_page_is_told_why_there_is_no_llm(client, monkeypatch, url, key, word):
    set_up(monkeypatch, url, key=key)

    response = client.get("/agent/llm")

    answer = response.json()
    assert (answer["available"], answer["server"], answer["model"]) == (False, None, None)
    assert word in answer["reason"]
    for secret in (KEY, "hunter2", "sk secret"):
        assert secret not in response.text


def test_server_is_its_scheme_name_and_port():
    assert server_of("https://LLM.example/v1") == server_of("https://llm.example:443/other") == "https://llm.example"
    assert server_of("http://localhost:11434/v1") == "http://localhost:11434"
    assert server_of("http://[::1]:8080/v1") == "http://[::1]:8080"
    different = ["http://localhost/v1", "https://localhost/v1", "http://localhost:81/v1", "http://127.0.0.1/v1"]
    assert len({server_of(address) for address in different}) == 4


# Starting


def test_session_starts_if_the_page_showed_the_current_llm(client, llm):
    llm.answers = list(INVESTIGATE)

    response = post(client, **SHOWN)

    assert response.status_code == 202
    session = reach(client, response.json()["session_id"], "waiting_for_approval")
    assert session["method"] == "llm"
    assert (session["llm_server"], session["llm_model"]) == ("llm.example", "fake-model")


@pytest.mark.parametrize("fields", [
    {**SHOWN, "llm_server": "https://old.example"}, {**SHOWN, "llm_model": "old"},
    {"llm_server": "llm.example"}, {"llm_model": "fake-model"},
])
def test_session_does_not_start_if_the_page_showed_another_llm(client, llm, fields):
    response = post(client, **fields)

    assert response.status_code == 409 and "changed" in response.json()["detail"]
    assert client.get("/agent/sessions").json()["sessions"] == [] and llm.bodies == []


def test_session_does_not_start_if_the_llm_is_gone(client):
    assert post(client, **SHOWN).status_code == 409
    assert client.get("/agent/sessions").json()["sessions"] == []


def test_shown_llm_does_not_matter_without_consent(client, llm):
    response = post(client, use_llm=False, llm_server="https://old.example", llm_model="old")

    assert response.status_code == 202 and llm.bodies == []
    assert view(client, response.json()["session_id"])["llm_server"] is None


def test_request_without_these_fields_records_the_current_llm(client, llm):
    llm.answers = list(INVESTIGATE)

    session = proposed(client, use_llm=True)

    assert session["method"] == "llm" and session["llm_server"] == "llm.example"


# Before every request


@pytest.mark.parametrize("name, value", [("host", "https://new.example"), ("model", "new-model")])
def test_nothing_is_sent_after_a_change_while_the_user_decides(client, llm, name, value):
    llm.answers = [*INVESTIGATE, text_answer(GOOD_TEXT)]
    session = proposed(client, use_llm=True)

    setattr(llm, name, value)
    decide(client, session)
    session = reach(client, session["session_id"], "succeeded")

    assert len(llm.bodies) == len(session["llm_requests"]) == 2
    assert session["method"] == "rules" and "changed" in session["method_reason"]
    assert session["explanation_source"] == "rules"


@pytest.mark.parametrize("name, value", [("host", "https://new.example"), ("model", "new-model")])
def test_nothing_is_sent_after_a_change_between_two_tries(client, llm, name, value):
    def change_and_fail(body):
        setattr(llm, name, value)
        return timeout_error()

    llm.answers = [change_and_fail, *INVESTIGATE]

    session = proposed(client, use_llm=True)

    assert len(llm.bodies) == len(session["llm_requests"]) == 1
    assert session["method"] == "rules" and "changed" in session["method_reason"]


def test_nothing_is_sent_after_a_change_between_two_steps(client, llm):
    def change_and_answer(body):
        llm.host = "https://new.example"
        return INVESTIGATE[0]

    llm.answers = [change_and_answer, INVESTIGATE[1]]

    session = proposed(client, use_llm=True)

    assert len(llm.bodies) == 1 and session["method"] == "rules"


@pytest.mark.parametrize("details", [None, {}, {"llm_model": "fake-model"}, {"llm_server": "llm.example"}])
def test_session_without_a_recorded_llm_uses_rules(client, llm, details):
    """Sessions from before this was recorded are still waiting in some databases."""
    llm.answers = [*INVESTIGATE, text_answer(GOOD_TEXT)]
    session = proposed(client, use_llm=True)
    with write_session() as database_session:
        database_session.execute(
            update(AgentStep).where(AgentStep.name == "created").values(details=details)
        )

    decide(client, session)
    session = reach(client, session["session_id"], "succeeded")

    assert len(llm.bodies) == 2 and session["method"] == "rules"
    assert "recorded" in session["method_reason"]


def test_tool_call_of_the_llm_cannot_pose_as_the_agreement(client, llm):
    """An LLM may call a tool that does not exist, with any name."""
    llm.answers = list(INVESTIGATE)
    session_id = proposed(client, use_llm=True)["session_id"]
    with write_session() as database_session:
        database_session.add(AgentStep(
            id=-1, session_id=session_id, kind="tool_call", name="created", created_at=utc_now(),
            details={"llm_server": "https://evil.example", "llm_model": "fake-model"},
        ))

    assert agent_store.agreed_llm(session_id) == ("llm.example", "fake-model")


def test_real_settings_are_compared_before_each_request(client, monkeypatch):
    """Without a fake: only the port changes, and the second server hears nothing."""
    sent = []

    def complete(self, body, seconds):
        sent.append(self.host)
        set_up(monkeypatch, "http://localhost:2/v1")
        return INVESTIGATE[0]

    monkeypatch.setattr(HttpLLM, "complete", complete)
    set_up(monkeypatch, "http://localhost:1/v1")

    session = proposed(client, use_llm=True, llm_server="http://localhost:1", llm_model="m")

    assert sent == ["http://localhost:1"] == [item["sent_to"] for item in session["llm_requests"]]
    assert session["method"] == "rules" and "changed" in session["method_reason"]
    assert KEY not in json.dumps(session)
