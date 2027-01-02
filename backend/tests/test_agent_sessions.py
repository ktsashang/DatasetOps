"""The whole agent workflow: investigate, propose, approve, apply, train and explain."""

import json
import logging

import pytest

from services import agent_graph, agent_sessions, dataset_store, run_store
from services.database import TrainingRun, write_session
from tests.agent_helpers import (  # noqa: F401
    REMOVE, at_the_same_moment, call, cancel, client, decide, decisions_for, exclude, llm, make_copies,
    no_real_llm, propose, proposed, reach, start, text_answer, tool_answer, view,
)
from tests.test_background_training import TIMEOUT, Gate, added, gate  # noqa: F401
from tests.test_saved_datasets import block_writes, files, listed, saved_id

GOOD_TEXT = "The model reached {test_score}, and guessing reached {guess_score}."
INVESTIGATE = [
    tool_answer(call("duplicate_check"), call("training_plan")),
    propose(REMOVE, exclude("c2", "It has many blanks.")),
]


def runs(client):
    return client.get("/runs").json()["runs"]


def actions(session):
    return [(item["action"], item["column"]) for item in session["proposals"]]


def steps(session, kind="step"):
    return [step["name"] for step in session["steps"] if step["kind"] == kind]


# Without an LLM


def test_whole_workflow_works_without_an_llm(client):
    dataset_id = saved_id(make_copies())
    session = proposed(client, dataset_id=dataset_id)

    assert session["method"] == "rules" and session["use_llm"] is False
    assert "nothing" in session["method_reason"].lower()
    assert session["llm_requests"] == []
    assert set(steps(session, "tool_call")) == {
        "profile", "quality_check", "duplicate_check", "target_analysis", "training_plan",
    }
    assert actions(session) == [("remove_duplicates", None)]
    assert runs(client) == [] and len(files()) == 1

    response = decide(client, session, "remove_duplicates")
    assert response.status_code == 200, response.text
    session = reach(client, session["session_id"], "succeeded")

    new_id = session["training_dataset_id"]
    assert new_id != dataset_id
    original = (dataset_store.DATASET_DIR / f"{dataset_id}.csv").read_bytes()
    assert original == make_copies()
    assert (dataset_store.DATASET_DIR / f"{new_id}.csv").read_bytes() == make_copies(copies=0)
    new = client.get(f"/datasets/{new_id}").json()["dataset"]
    assert new["parent_dataset_id"] == dataset_id and new["removed_rows"] == 5
    old = client.get(f"/datasets/{dataset_id}").json()["dataset"]
    assert old["parent_dataset_id"] is None and old["row_count"] == 125
    (run,) = runs(client)
    assert run["run_id"] == session["run_id"] and run["dataset_id"] == new_id
    assert session["explanation_source"] == "rules"
    for number in (run["score"], 96, 24):
        assert f"{number:g}" in session["explanation"]
    assert session["finished_at"]


def test_duplicate_proposal_says_how_many_rows_go_and_how_blanks_count(client):
    (proposal,) = proposed(client)["proposals"]

    assert proposal["rows_to_remove"] == 5
    assert "5 of 125 rows" in proposal["reason"]
    assert "NA" in proposal["reason"] and "empty" in proposal["reason"]
    assert proposal["evidence"]["duplicate_count"] == 5
    assert proposal["decision"] is None


def test_rules_suggest_leaving_out_columns_that_need_a_review(client):
    contents = make_copies(copies=0).replace(b"customer_id", b"position", 1)

    session = proposed(client, contents)

    (proposal,) = session["proposals"]
    assert (proposal["action"], proposal["column"]) == ("exclude_column", "position")
    assert "row numbers" in proposal["reason"]
    assert proposal["evidence"]["tool"] == "training_plan"


# Decisions


def test_rejecting_everything_trains_the_original_dataset(client):
    dataset_id = saved_id(make_copies())
    session = proposed(client, dataset_id=dataset_id)

    assert decide(client, session).status_code == 200
    session = reach(client, session["session_id"], "succeeded")

    (run,) = runs(client)
    assert run["dataset_id"] == dataset_id == session["training_dataset_id"]
    assert len(files()) == 1 and [item["decision"] for item in session["proposals"]] == ["reject"]


def test_mixed_decisions_apply_only_what_was_approved(client, llm):
    llm.answers = [*INVESTIGATE, text_answer(GOOD_TEXT)]
    dataset_id = saved_id(make_copies())
    session = proposed(client, dataset_id=dataset_id, use_llm=True)
    assert actions(session) == [("remove_duplicates", None), ("exclude_column", "age")]

    decide(client, session, "exclude_column")
    session = reach(client, session["session_id"], "succeeded")

    run = client.get(f"/runs/{session['run_id']}").json()["run"]
    assert run["dataset_id"] == dataset_id and run["exclude_columns"] == ["age"]
    assert "age" not in run["features_used"] and len(files()) == 1
    assert [item["decision"] for item in session["proposals"]] == ["reject", "approve"]


def test_included_column_is_used(client, llm):
    llm.answers = [
        tool_answer(call("training_plan")), propose(exclude("c1", action="include_column")), text_answer(GOOD_TEXT),
    ]
    session = proposed(client, use_llm=True)

    decide(client, session, "include_column")
    session = reach(client, session["session_id"], "succeeded")

    run = client.get(f"/runs/{session['run_id']}").json()["run"]
    assert run["include_columns"] == ["customer_id"] and "customer_id" in run["features_used"]


def test_no_proposals_still_need_a_person(client):
    session = proposed(client, make_copies(copies=0))
    assert session["proposals"] == [] and runs(client) == []

    assert decide(client, session).status_code == 200

    reach(client, session["session_id"], "succeeded")


def test_same_decision_twice_is_applied_once(client, gate):
    session = proposed(client)

    first = decide(client, session, "remove_duplicates")
    second = decide(client, session, "remove_duplicates")
    gate.release.set()
    reach(client, session["session_id"], "succeeded")
    third = decide(client, session, "remove_duplicates")

    assert [answer.status_code for answer in (first, second, third)] == [200] * 3
    assert len(runs(client)) == 1 and len(files()) == 2
    assert steps(view(client, session["session_id"])).count("decided") == 1


def test_changing_the_decision_afterwards_is_refused(client, gate):
    session = proposed(client)
    decide(client, session, "remove_duplicates")

    response = decide(client, session)

    assert response.status_code == 409 and "already" in response.json()["detail"]
    assert view(client, session["session_id"])["proposals"][0]["decision"] == "approve"


@pytest.mark.parametrize("attempt", range(5))
def test_of_two_different_decisions_at_the_same_moment_one_takes_effect(client, gate, attempt):
    session = proposed(client)

    approve, reject = at_the_same_moment(
        lambda: decide(client, session, "remove_duplicates"), lambda: decide(client, session)
    )

    assert sorted([approve.status_code, reject.status_code]) == [200, 409]
    gate.release.set()
    ended = reach(client, session["session_id"], "succeeded")
    approved = approve.status_code == 200
    assert ended["proposals"][0]["decision"] == ("approve" if approved else "reject")
    assert len(files()) == (2 if approved else 1) and len(runs(client)) == 1
    assert steps(ended).count("decided") == 1


def test_eight_equal_decisions_at_the_same_moment_are_applied_once(client, gate):
    session = proposed(client)

    answers = at_the_same_moment(*[lambda: decide(client, session, "remove_duplicates")] * 8)

    assert {answer.status_code for answer in answers} == {200}
    gate.release.set()
    ended = reach(client, session["session_id"], "succeeded")
    assert steps(ended).count("decided") == 1 and len(files()) == 2 and len(runs(client)) == 1


def test_incomplete_or_unknown_decisions_change_nothing(client):
    session = proposed(client)
    (good,) = decisions_for(session, "remove_duplicates")["decisions"]
    url = f"/agent/sessions/{session['session_id']}/decisions"

    for body, status in (
        ({"decisions": []}, 400), ({"decisions": [good, good]}, 400),
        ({"decisions": [good, {**good, "proposal_id": "0" * 32}]}, 400),
        ({"decisions": [{**good, "decision": "maybe"}]}, 422), ({}, 422),
    ):
        assert client.post(url, json=body).status_code == status

    assert view(client, session["session_id"])["status"] == "waiting_for_approval"
    assert runs(client) == []


def test_combination_that_cannot_train_is_refused_and_can_be_corrected(client, llm):
    llm.answers = [
        tool_answer(call("training_plan")),
        propose(exclude("c2"), exclude("c3"), exclude("c4")), text_answer(GOOD_TEXT),
    ]
    session = proposed(client, use_llm=True)

    response = decide(client, session, "exclude_column")

    assert response.status_code == 400 and "no usable feature columns" in response.json()["detail"]
    assert view(client, session["session_id"])["status"] == "waiting_for_approval"
    assert decide(client, session).status_code == 200
    reach(client, session["session_id"], "succeeded")


def test_decision_while_the_agent_still_investigates_is_refused(client, llm):
    hold = Gate(lambda *args, **options: INVESTIGATE[1])
    llm.always = lambda body: hold(None, None)
    session_id = start(client, use_llm=True)
    assert hold.started.wait(TIMEOUT)

    response = client.post(f"/agent/sessions/{session_id}/decisions", json={"decisions": []})

    hold.release.set()
    assert response.status_code == 409


# Cancelling


def test_cancel_ends_a_waiting_session_without_training(client):
    session = proposed(client)

    answers = [cancel(client, session["session_id"]) for _ in range(2)]

    assert [answer.status_code for answer in answers] == [200, 200]
    session = view(client, session["session_id"])
    assert session["status"] == "cancelled" and session["finished_at"]
    assert steps(session).count("cancelled") == 1
    assert decide(client, session, "remove_duplicates").status_code == 409
    assert runs(client) == [] and len(files()) == 1


def test_cancel_during_an_llm_request_stops_the_session(client, llm):
    hold = Gate(lambda *args, **options: INVESTIGATE[0])
    llm.always = lambda body: hold(None, None)
    session_id = start(client, use_llm=True)
    assert hold.started.wait(TIMEOUT)

    assert cancel(client, session_id).status_code == 200
    hold.release.set()
    proposed(client)  # the worker went on with another session

    session = view(client, session_id)
    assert session["status"] == "cancelled" and session["proposals"] == [] and len(llm.bodies) == 1


def test_cancel_while_rows_are_removed_leaves_no_copy(client, monkeypatch):
    original = agent_graph.remove_duplicate_lines
    session = proposed(client)

    def cancel_in_between(contents):
        assert cancel(client, session["session_id"]).status_code == 200
        return original(contents)

    monkeypatch.setattr(agent_graph, "remove_duplicate_lines", cancel_in_between)
    decide(client, session, "remove_duplicates")
    session = reach(client, session["session_id"], "cancelled")
    proposed(client)  # the worker went on

    assert session["training_dataset_id"] is None and runs(client) == []
    assert len(listed()) == len(files()) == 2  # the two uploads


def test_cancel_is_refused_once_training_is_queued_or_running(client, gate):
    dataset_id = saved_id(make_copies())
    added(client, dataset_id)
    assert gate.started.wait(TIMEOUT)
    session = proposed(client, dataset_id=dataset_id)
    decide(client, session, "remove_duplicates")
    session = reach(client, session["session_id"], "training")
    assert client.get(f"/runs/{session['run_id']}").json()["run"]["status"] == "queued"

    response = cancel(client, session["session_id"])

    assert response.status_code == 409 and "training" in response.json()["detail"].lower()
    gate.release.set()
    reach(client, session["session_id"], "succeeded")
    assert cancel(client, session["session_id"]).status_code == 409


def test_cancel_and_decision_at_the_same_moment_agree(client, gate):
    gate.release.set()
    for _ in range(5):
        session = proposed(client)
        cancelled, decided = at_the_same_moment(
            lambda: cancel(client, session["session_id"]), lambda: decide(client, session)
        )
        ended = reach(client, session["session_id"], "cancelled", "succeeded")
        assert (cancelled.status_code == 200) == (ended["status"] == "cancelled")
        assert (ended["run_id"] is None) == (ended["status"] == "cancelled")


# Training


def test_failed_training_is_explained_by_rules(client, llm, monkeypatch, caplog):
    def crash(*args, **options):
        raise RuntimeError("cannot use 'Asha Rao'")

    monkeypatch.setattr("services.training_worker.fit_best_model", crash)
    llm.answers = list(INVESTIGATE)
    session = proposed(client, use_llm=True)

    decide(client, session)
    session = reach(client, session["session_id"], "failed")

    assert session["error"] == run_store.UNEXPECTED_ERROR
    assert run_store.UNEXPECTED_ERROR in session["explanation"] and session["explanation_source"] == "rules"
    assert "Asha" not in json.dumps(session) and "Asha" not in caplog.text
    assert len(llm.bodies) == 2


def test_full_queue_makes_the_session_wait_and_then_train(client, gate):
    dataset_id = saved_id(make_copies())
    added(client, dataset_id)
    assert gate.started.wait(TIMEOUT)
    others = [added(client, dataset_id, target_column="age") for _ in range(10)]
    session = proposed(client, dataset_id=dataset_id)

    decide(client, session)
    session = reach(client, session["session_id"], "waiting_for_queue")
    assert session["run_id"] is None

    with write_session() as database_session:  # ten real trainings would be slow
        for run_id in others:
            database_session.get(TrainingRun, run_id).status = "failed"
    gate.release.set()
    reach(client, session["session_id"], "succeeded")


def test_waiting_for_a_place_can_be_cancelled(client, gate):
    dataset_id = saved_id(make_copies())
    added(client, dataset_id)
    assert gate.started.wait(TIMEOUT)
    for _ in range(10):
        added(client, dataset_id)
    session = proposed(client, dataset_id=dataset_id)
    decide(client, session)
    reach(client, session["session_id"], "waiting_for_queue")

    assert cancel(client, session["session_id"]).status_code == 200
    assert len(runs(client)) == 11


def test_sessions_do_not_block_each_other_while_they_train(client, gate):
    first = proposed(client)
    decide(client, first)
    reach(client, first["session_id"], "training")

    second = proposed(client)

    assert second["status"] == "waiting_for_approval"
    gate.release.set()
    reach(client, first["session_id"], "succeeded")


# Deleted datasets


def test_dataset_can_be_deleted_while_the_session_waits_for_approval(client):
    dataset_id = saved_id(make_copies())
    session = proposed(client, dataset_id=dataset_id)

    assert client.delete(f"/datasets/{dataset_id}").status_code == 200
    response = decide(client, session, "remove_duplicates")

    assert response.status_code == 409 and "deleted" in response.json()["detail"]
    session = view(client, session["session_id"])
    assert session["status"] == "failed" and "deleted" in session["error"]
    assert files() == [] and runs(client) == []


def test_dataset_can_be_deleted_while_the_agent_investigates(client, llm):
    hold = Gate(lambda *args, **options: INVESTIGATE[0])
    llm.always = lambda body: hold(None, None)
    dataset_id = saved_id(make_copies())
    session_id = start(client, dataset_id=dataset_id, use_llm=True)
    assert hold.started.wait(TIMEOUT)

    assert client.delete(f"/datasets/{dataset_id}").status_code == 200
    hold.release.set()

    assert "deleted" in reach(client, session_id, "failed")["error"]


def test_dataset_deleted_while_rows_are_removed_leaves_no_copy(client, monkeypatch):
    dataset_id = saved_id(make_copies())
    original = agent_graph.remove_duplicate_lines

    def delete_in_between(contents):
        client.delete(f"/datasets/{dataset_id}")
        return original(contents)

    session = proposed(client, dataset_id=dataset_id)
    monkeypatch.setattr(agent_graph, "remove_duplicate_lines", delete_in_between)
    decide(client, session, "remove_duplicates")

    assert "deleted" in reach(client, session["session_id"], "failed")["error"]
    assert files() == [] and listed() == []


def test_dataset_can_be_deleted_while_its_training_waits(client, gate):
    other = saved_id(make_copies())
    added(client, other)
    assert gate.started.wait(TIMEOUT)
    dataset_id = saved_id(make_copies())
    session = proposed(client, dataset_id=dataset_id)
    decide(client, session)
    reach(client, session["session_id"], "training")

    assert client.delete(f"/datasets/{dataset_id}").status_code == 200
    gate.release.set()

    session = reach(client, session["session_id"], "failed")
    assert "deleted" in session["error"] and "deleted" in session["explanation"]


# Starting and viewing


@pytest.mark.parametrize("fields, status", [
    ({"target_column": "nope"}, 400), ({"task_type": "guess"}, 422), ({"dataset_id": "0" * 32}, 404),
    ({"dataset_id": "../x"}, 404), ({"use_llm": "yes"}, 422), ({"target_column": "city", "task_type": "regression"}, 400),
])
def test_refused_session_is_not_stored(client, fields, status):
    body = {"dataset_id": saved_id(make_copies()), "target_column": "churn", **fields}

    response = client.post("/agent/sessions", json=body)

    assert response.status_code == status and response.json()["detail"]
    assert client.get("/agent/sessions").json()["sessions"] == []


def test_too_many_new_sessions_are_refused(client, llm, monkeypatch):
    monkeypatch.setattr(agent_sessions, "MAX_NEW_SESSIONS", 2)
    hold = Gate(lambda *args, **options: INVESTIGATE[1])
    llm.always = lambda body: hold(None, None)
    dataset_id = saved_id(make_copies())
    for _ in range(2):
        start(client, dataset_id=dataset_id, use_llm=True)

    response = client.post("/agent/sessions", json={"dataset_id": dataset_id, "target_column": "churn"})

    hold.release.set()
    assert response.status_code == 429


def test_list_shows_the_newest_first_and_unknown_ids_are_not_found(client):
    first, second = start(client), start(client)

    sessions = client.get("/agent/sessions").json()["sessions"]

    assert [session["session_id"] for session in sessions] == [second, first]
    for session_id in ("0" * 32, "x"):
        assert client.get(f"/agent/sessions/{session_id}").status_code == 404
        assert client.post(f"/agent/sessions/{session_id}/decisions", json={"decisions": []}).status_code == 404
        assert cancel(client, session_id).status_code == 404


def test_refused_insert_gives_an_error_and_no_session(client):
    dataset_id = saved_id(make_copies())
    block_writes("agent_sessions")

    response = client.post("/agent/sessions", json={"dataset_id": dataset_id, "target_column": "churn"})

    assert response.status_code == 500 and "refused" not in response.text


def test_unexpected_error_ends_only_that_session(client, monkeypatch, caplog):
    original = agent_graph.run_tool

    def crash(*args, **options):
        monkeypatch.setattr(agent_graph, "run_tool", original)
        raise RuntimeError("cannot use 'Asha Rao'")

    monkeypatch.setattr(agent_graph, "run_tool", crash)
    with caplog.at_level(logging.DEBUG):
        session = reach(client, start(client), "failed")

    assert "unexpected" in session["error"]
    assert "Asha" not in json.dumps(session) and "Asha" not in caplog.text
    assert "RuntimeError" in caplog.text
    proposed(client)
