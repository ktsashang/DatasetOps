"""Restarts, limits that outlive them, and checkpoints that are missing or damaged."""

import functools
import logging
import pickle
import sqlite3
import time
from contextlib import contextmanager

import pytest
from fastapi.testclient import TestClient

import main
from services import agent_graph, agent_llm, agent_worker, database, run_store
from services.checkpoints import checkpoint_path
from services.database import AgentLLMRequest, utc_now, write_session
from tests.agent_helpers import (  # noqa: F401
    call, client, decide, exclude, llm, no_real_llm, propose, proposed, reach, start, tool_answer, view,
)
from tests.test_agent_sessions import INVESTIGATE, runs, steps
from tests.test_background_training import TIMEOUT, Gate, execute, wait_until
from tests.test_saved_datasets import files


@contextmanager
def app():
    """Start the app, and stop it again like a server."""
    with TestClient(main.app) as started:
        yield started
    database.close_engine()


def checkpoints():
    return sqlite3.connect(checkpoint_path())


def stop_during(monkeypatch, name):
    """Make one node of the graph fail as if the process ended right after its work."""
    original = getattr(agent_graph.AgentGraph, name)

    @functools.wraps(original)  # the graph names its nodes after the methods
    def crash(self, state):
        original(self, state)
        raise agent_graph.AgentStopped

    monkeypatch.setattr(agent_graph.AgentGraph, name, crash)


# Restarts


def test_approval_still_works_after_a_restart():
    with app() as first:
        session = proposed(first)
    with app() as second:
        assert view(second, session["session_id"])["status"] == "waiting_for_approval"
        assert decide(second, session, "remove_duplicates").status_code == 200
        ended = reach(second, session["session_id"], "succeeded")

    assert steps(ended, "tool_call") == steps(session, "tool_call")
    assert len(files()) == 2


@pytest.mark.parametrize("name", ["choose_tool", "run_tool", "propose", "apply", "queue_training"])
def test_nothing_is_lost_or_repeated_if_the_server_ends_after_a_step(monkeypatch, name):
    """The work was stored in the database, but the checkpoint does not know it yet."""
    with monkeypatch.context() as patch:
        stop_during(patch, name)
        with app() as first:
            session_id = start(first)
            if name in ("apply", "queue_training"):
                decide(first, reach(first, session_id, "waiting_for_approval"), "remove_duplicates")
            wait_until(lambda: not first.app.state.agent_worker.is_running)

    with app() as second:
        if name in ("choose_tool", "run_tool", "propose"):
            session = reach(second, session_id, "waiting_for_approval")
            assert len(steps(session, "tool_call")) == 5 and len(session["proposals"]) == 1
            decide(second, session, "remove_duplicates")
        session = reach(second, session_id, "succeeded", "failed")

        assert len(runs(second)) == 1 and len(files()) == 2
        if name == "queue_training":  # Phase 7 fails the runs of an ended server
            assert session["status"] == "failed" and session["error"] == run_store.STOPPED_MESSAGE
        else:
            assert session["status"] == "succeeded"


def test_stop_during_an_llm_request_is_quick_and_the_session_continues(llm):
    hold = Gate(lambda *args, **options: INVESTIGATE[0])
    llm.always = lambda body: hold(None, None)
    with app() as first:
        session_id = start(first, use_llm=True)
        assert hold.started.wait(TIMEOUT)
        begin = time.monotonic()
    assert time.monotonic() - begin < 2
    llm.always, llm.answers = None, list(INVESTIGATE)

    with app() as second:
        session = reach(second, session_id, "waiting_for_approval")
        hold.release.set()

    assert [request["status"] for request in session["llm_requests"]] == ["interrupted", "answered", "answered"]
    assert session["method"] == "llm" and len(session["proposals"]) == 2


# Limits


def test_limits_are_counted_in_the_database_and_survive_a_restart(llm, monkeypatch):
    with app() as first:
        hold = Gate(lambda *args, **options: "")
        llm.always = lambda body: hold(None, None)
        session_id = start(first, use_llm=True)
        assert hold.started.wait(TIMEOUT)
    hold.release.set()
    with write_session() as session:
        for _ in range(agent_llm.MAX_LLM_REQUESTS - 2):
            session.add(make_request(session_id, duration_ms=10))
    llm.always = tool_answer(call("profile"))
    before = len(llm.bodies)

    with app() as second:
        session = reach(second, session_id, "waiting_for_approval")

    assert len(llm.bodies) == before + 1
    assert len(session["llm_requests"]) == agent_llm.MAX_LLM_REQUESTS
    assert session["method"] == "rules" and "requests" in session["method_reason"]


def make_request(session_id, **fields):
    return AgentLLMRequest(**{
        "session_id": session_id, "purpose": "investigate", "model": "m", "sent_to": "h", "body": "{}",
        "status": "answered", "created_at": utc_now(), **fields,
    })


@pytest.mark.parametrize("fields", [
    {"duration_ms": agent_llm.MAX_LLM_SECONDS * 1000},
    # A killed server could not store how long its request took.
    {"status": "sent", "duration_ms": None},
])
def test_used_time_survives_a_restart(llm, monkeypatch, fields):
    monkeypatch.setattr(agent_llm, "REQUEST_SECONDS", agent_llm.MAX_LLM_SECONDS)
    with app() as first:
        hold = Gate(lambda *args, **options: "")
        llm.always = lambda body: hold(None, None)
        session_id = start(first, use_llm=True)
        assert hold.started.wait(TIMEOUT)
    hold.release.set()
    with write_session() as session:
        session.add(make_request(session_id, **fields))
    before = len(llm.bodies)

    with app() as second:
        session = reach(second, session_id, "waiting_for_approval")

    assert len(llm.bodies) == before
    assert session["method"] == "rules" and "time" in session["method_reason"]


def test_tool_calls_of_an_earlier_server_count(llm, monkeypatch):
    llm.always = tool_answer(call("profile"), call("profile"), call("profile"), call("profile"))
    original = agent_graph.AgentGraph.run_tool

    @functools.wraps(original)
    def crash_after_the_llm_called_tools(self, state):
        result = original(self, state)
        if llm.bodies:  # the server runs a tool by itself before it asks the LLM
            raise agent_graph.AgentStopped
        return result

    with monkeypatch.context() as patch:
        patch.setattr(agent_graph.AgentGraph, "run_tool", crash_after_the_llm_called_tools)
        with app() as first:
            session_id = start(first, use_llm=True)
            wait_until(lambda: not first.app.state.agent_worker.is_running)
    llm.always = lambda body: (
        tool_answer(*[call("profile")] * 4) if len(body["tools"]) > 1 else propose(exclude("c2", evidence_from="profile"))
    )

    with app() as second:
        session = reach(second, session_id, "waiting_for_approval")

    chosen = [step["details"]["chosen_by"] for step in session["steps"] if step["kind"] == "tool_call"]
    assert chosen.count("llm") == 6 and session["method"] == "llm"


# Checkpoints


def damage(sql, *values):
    with checkpoints() as connection:
        assert connection.execute(sql, values).rowcount > 0
    connection.close()


class Exploit:
    def __reduce__(self):
        return (open, (str(checkpoint_path().with_name("exploited")), "w"))


@pytest.mark.parametrize("sql, values", [
    ("DELETE FROM checkpoints WHERE thread_id = ?", ()),
    ("UPDATE checkpoints SET checkpoint = x'00ff00' WHERE thread_id = ?", ()),
    ("UPDATE checkpoints SET type = 'pickle', checkpoint = ?2 WHERE thread_id = ?1", (pickle.dumps(Exploit),)),
    ("UPDATE checkpoints SET checkpoint = x'' WHERE thread_id = ?", ()),
])
def test_missing_or_damaged_checkpoint_fails_only_its_session(sql, values):
    values = tuple(pickle.dumps(Exploit()) for _ in values)
    with app() as first:
        broken, healthy = proposed(first), proposed(first)
    damage(sql, broken["session_id"], *values)

    with app() as second:
        session = reach(second, broken["session_id"], "failed")
        assert "saved state" in session["error"] and session["finished_at"]
        assert decide(second, broken, "remove_duplicates").status_code == 409
        decide(second, healthy)
        reach(second, healthy["session_id"], "succeeded")
        assert second.get("/health").status_code == 200

    assert not checkpoint_path().with_name("exploited").exists()


def test_checkpoint_damaged_while_the_app_runs_fails_only_its_session(client):
    broken, healthy = proposed(client), proposed(client)
    damage("DELETE FROM checkpoints WHERE thread_id = ?", broken["session_id"])

    decide(client, broken, "remove_duplicates")
    decide(client, healthy)

    assert "saved state" in reach(client, broken["session_id"], "failed")["error"]
    reach(client, healthy["session_id"], "succeeded")


def test_damaged_checkpoint_file_is_set_aside_and_new_sessions_work(caplog):
    with app() as first:
        broken = proposed(first)
    path = checkpoint_path()
    path.write_bytes(b"this is not a database" * 100)

    with app() as second:
        assert "saved state" in reach(second, broken["session_id"], "failed")["error"]
        session = proposed(second)
        decide(second, session)
        reach(second, session["session_id"], "succeeded")

    (kept,) = path.parent.glob("*.damaged-*")
    assert kept.read_bytes().startswith(b"this is not a database")


def test_missing_checkpoint_file_fails_waiting_sessions_only():
    with app() as first:
        broken = proposed(first)
    for path in checkpoint_path().parent.glob(f"{checkpoint_path().name}*"):
        path.unlink()

    with app() as second:
        assert "saved state" in reach(second, broken["session_id"], "failed")["error"]
        proposed(second)


def test_checkpoints_hold_no_user_data_and_are_deleted_at_the_end(client, llm, monkeypatch):
    def crash(*args, **options):
        raise RuntimeError("cannot use 'Asha Rao'")

    session = proposed(client)
    with checkpoints() as connection:
        rows = connection.execute("SELECT checkpoint FROM checkpoints").fetchall()
        rows += connection.execute("SELECT value FROM writes").fetchall()
    connection.close()
    stored = b"".join(value for (value,) in rows)
    assert stored and b"churn" not in stored and b"my file" not in stored
    decide(client, session)
    reach(client, session["session_id"], "succeeded")
    monkeypatch.setattr(agent_graph, "run_tool", crash)
    reach(client, start(client), "failed")

    def left():
        with checkpoints() as connection:
            return sum(connection.execute(f"SELECT count(*) FROM {name}").fetchone()[0] for name in ("checkpoints", "writes"))

    wait_until(lambda: left() == 0)


def test_an_error_message_never_reaches_a_checkpoint(client, monkeypatch):
    """LangGraph stores the text of an error, and Pandas can quote cells in it."""
    def crash(*args, **options):
        raise RuntimeError("cannot use 'Asha Rao'")

    monkeypatch.setattr(agent_graph, "run_tool", crash)
    monkeypatch.setattr(agent_worker.AgentWorker, "_forget_ended_sessions", lambda self: None)
    reach(client, start(client), "failed")

    with checkpoints() as connection:
        stored = b"".join(value for (value,) in connection.execute("SELECT value FROM writes"))
    connection.close()
    assert b"SessionProblem" in stored and b"Asha" not in stored


def test_only_plain_types_can_be_loaded_from_a_checkpoint():
    from services.checkpoints import make_serializer
    serializer = make_serializer()

    with pytest.raises(NotImplementedError):
        serializer.loads_typed(("pickle", pickle.dumps({"a": 1})))
    with pytest.raises(TypeError):
        serializer.dumps_typed(lambda: None)
    assert serializer.loads_typed(serializer.dumps_typed({"session_id": "x"})) == {"session_id": "x"}


# A failing database


def test_session_continues_when_the_database_works_again(client, caplog):
    session = proposed(client)
    execute(
        "CREATE TRIGGER refuse_runs BEFORE INSERT ON training_runs BEGIN SELECT RAISE(ABORT, 'refused'); END"
    )
    with caplog.at_level(logging.ERROR):
        decide(client, session)
        wait_until(lambda: "will try again" in caplog.text)
    assert view(client, session["session_id"])["status"] == "applying"

    execute("DROP TRIGGER refuse_runs")

    reach(client, session["session_id"], "succeeded")


def test_nothing_is_sent_to_langsmith_even_if_tracing_is_switched_on(client, monkeypatch):
    from langsmith.utils import tracing_is_enabled
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    # If this ever breaks, the test must not send anything to the real service.
    monkeypatch.setenv("LANGSMITH_ENDPOINT", "http://127.0.0.1:1")
    enabled, original = [], agent_graph.run_tool
    monkeypatch.setattr(agent_graph, "run_tool", lambda *args, **options: (
        enabled.append(tracing_is_enabled()), original(*args, **options)
    )[1])

    proposed(client)

    assert enabled and not any(enabled)
