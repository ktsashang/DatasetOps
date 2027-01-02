"""Rules complete the work of the LLM, and the user learns who found what and what was refused."""

import functools
import io
import json
import uuid

import pandas as pd
import pytest

from services import agent_graph, agent_store
from services.agent_llm import MAX_COLUMNS_SENT, MAX_TOOL_CALLS
from services.llm_client import LLMError
from tests.agent_helpers import (  # noqa: F401
    REMOVE, call, client, decide, exclude, llm, make_copies, no_real_llm, propose, proposed, reach, start,
    text_answer, timeout_error, tool_answer,
)
from tests.test_agent_recovery import app
from tests.test_agent_sessions import GOOD_TEXT, actions, steps
from tests.test_background_training import wait_until
from tests.test_model_trainer import make_data

DUPLICATES, REFERRAL = ("remove_duplicates", None), ("exclude_column", "referral")


def referral_csv(extra=0, copies=5):
    """Return data like the one that showed the problem.

    The rules propose to remove the copies and to leave out "referral", the last column. They
    already leave out customer_id (c1) and country, and churn (c5) is the target.
    """
    df = make_data(120)
    for number in range(extra):
        df[f"extra{number}"] = [(row + number) % 7 for row in range(120)]
    df["country"] = "India"
    df["referral"] = [str(uuid.UUID(int=row % 40 + 10**30)) for row in range(120)]
    return pd.concat([df, df[:copies]]).to_csv(index=False).encode()


def found(session):
    return {(item["action"], item["column"]): item["found_by"] for item in session["proposals"]}


def refused(session):
    return [(item["action"], item["column"], item["reason"]) for item in session["refused_suggestions"]]


def chosen_by(session, who):
    return [
        step["name"] for step in session["steps"]
        if step["kind"] == "tool_call" and step["details"]["chosen_by"] == who
    ]


def investigate(client, llm, *suggestions, contents=None, tools=("duplicate_check",)):
    llm.answers = [tool_answer(*map(call, tools)), propose(*suggestions)]
    return proposed(client, contents or referral_csv(), use_llm=True)


# An LLM session never shows less than a rules session


def test_rules_add_what_the_llm_left_out(client, llm):
    session = investigate(client, llm, REMOVE)

    assert session["method"] == "llm"
    assert actions(session) == [DUPLICATES, REFERRAL]
    assert found(session) == {DUPLICATES: "both", REFERRAL: "rules"}
    referral = session["proposals"][1]
    assert referral["reason_source"] == "rules" and "identifiers" in referral["reason"]


def test_rules_session_says_that_rules_found_everything(client):
    session = proposed(client, referral_csv())

    assert found(session) == {DUPLICATES: "rules", REFERRAL: "rules"}
    assert session["refused_suggestions"] == []


def test_same_change_is_shown_once_with_the_reason_of_the_llm(client, llm):
    session = investigate(client, llm, exclude("c7", "It only says who sent a customer."), REMOVE)

    assert actions(session) == [REFERRAL, DUPLICATES]
    assert set(found(session).values()) == {"both"}
    referral, duplicates = session["proposals"]
    assert referral["reason"] == "It only says who sent a customer." and referral["reason_source"] == "llm"
    assert referral["evidence"]["tool"] == "training_plan"
    assert "look like identifiers" in referral["evidence"]["review_reason"]
    assert "5 of 125 rows" in duplicates["reason"] and duplicates["reason_source"] == "rules"
    assert session["refused_suggestions"] == []


def test_same_change_with_a_bad_reason_gets_the_reason_of_the_rules(client, llm):
    session = investigate(client, llm, exclude("c7", "It has 40 values."))

    (referral,) = [item for item in session["proposals"] if item["column"] == "referral"]
    assert referral["found_by"] == "both" and referral["reason_source"] == "rules"
    assert "identifiers" in referral["reason"] and "40" not in json.dumps(referral["reason"])


def test_unusual_hyphens_and_spaces_in_a_reason_are_replaced(client, llm):
    session = investigate(client, llm, exclude("c2", "A high\u2011risk\u202fcolumn."))

    assert session["proposals"][0]["reason"] == "A high-risk column."
    assert session["proposals"][0]["reason_source"] == "llm"


def test_only_the_proposal_of_the_rules_is_shown_if_they_disagree(client, llm):
    session = investigate(client, llm, exclude("c7", action="include_column"))

    assert sorted(actions(session), key=str) == sorted([DUPLICATES, REFERRAL], key=str)
    assert found(session)[REFERRAL] == "rules"
    ((action, column, reason),) = refused(session)
    assert (action, column) == ("include_column", "referral") and "rules" in reason.lower()


def test_rules_still_propose_if_the_llm_proposes_nothing(client, llm):
    session = investigate(client, llm)

    assert session["method"] == "llm" and found(session) == {DUPLICATES: "rules", REFERRAL: "rules"}


def test_llm_can_add_to_what_the_rules_found(client, llm):
    session = investigate(client, llm, exclude("c3"))

    assert found(session) == {("exclude_column", "city"): "llm", DUPLICATES: "rules", REFERRAL: "rules"}


@pytest.mark.parametrize("answers", [
    [propose()],
    [propose(REMOVE)],
    [propose(exclude("c1"), exclude("c6"), exclude("c7", action="include_column"))],
    [tool_answer(call("training_plan", exclude=["c7"])), propose()],
    [tool_answer(call("training_plan", exclude=["c7"])), propose(exclude("c7"))],
    [tool_answer(call("training_plan", columns=["c1"])), propose()],
    [tool_answer(*[call("profile")] * 6), propose()],
    [timeout_error(), timeout_error()],
    [propose(*[exclude("c3")] * 30)],
])
@pytest.mark.parametrize("options", [{}, {"copies": 0}, {"extra": 70}])
def test_llm_session_never_shows_less_than_a_rules_session(client, llm, answers, options):
    contents = referral_csv(**options)
    by_rules = proposed(client, contents)
    last = "c7" if "extra" not in options else "c77"
    llm.answers = [
        answer.replace('"c7"', f'"{last}"').replace('\\"c7\\"', f'\\"{last}\\"')
        if isinstance(answer, str) else answer for answer in answers
    ]

    session = proposed(client, contents, use_llm=True)

    assert set(actions(by_rules)) <= set(actions(session)) and len(by_rules["proposals"]) >= 1
    keys = [item["column"] for item in session["proposals"]]
    assert len(keys) == len(set(keys))


# Tools that the server runs


def test_server_runs_the_plan_first_and_gives_it_to_the_llm(client, llm):
    llm.answers = [propose()]

    session = proposed(client, referral_csv(), use_llm=True)

    assert steps(session, "tool_call")[0] == "training_plan"
    system, user = json.loads(llm.bodies[0])["messages"]
    message = json.loads(user["content"])
    plan = {column["id"]: column for column in message["training_plan"]["columns"]}
    assert plan["c7"]["needs_review"] and not plan["c6"]["used"]
    assert message["already_left_out"] == ["c1", "c6"]  # the target is not "left out"
    assert message["columns"][0] == {"id": "c1", "name": "customer_id"}
    assert "already_left_out" in system["content"] and "several tools" in system["content"]


def test_server_runs_a_needed_tool_that_the_llm_did_not_call(client, llm):
    llm.answers = [propose()]

    session = proposed(client, referral_csv(), use_llm=True)

    assert chosen_by(session, "rules") == ["training_plan", "duplicate_check"]
    assert chosen_by(session, "llm") == [] and session["method"] == "llm"
    assert DUPLICATES in actions(session) and len(llm.bodies) == 1


def test_server_does_not_repeat_what_the_llm_called(client, llm):
    session = investigate(client, llm, REMOVE)

    assert chosen_by(session, "rules") == ["training_plan"] and chosen_by(session, "llm") == ["duplicate_check"]


def test_server_runs_a_needed_tool_again_if_the_call_of_the_llm_was_refused(client, llm):
    llm.answers = [tool_answer(call("duplicate_check", path="x")), propose()]

    session = proposed(client, referral_csv(), use_llm=True)

    assert chosen_by(session, "rules") == ["training_plan", "duplicate_check"]
    assert DUPLICATES in actions(session)


@pytest.mark.parametrize("at_once", [1, 2, 6, 10])
def test_tools_of_the_server_do_not_count_towards_the_limit(client, llm, at_once):
    """Also shows that several calls in one answer and single calls both work."""
    def answer(body):
        may_investigate = len(body["tools"]) > 1
        return tool_answer(*[call("profile")] * at_once) if may_investigate else propose(REMOVE)

    llm.always = answer

    session = proposed(client, referral_csv(), use_llm=True)

    assert len(chosen_by(session, "llm")) == MAX_TOOL_CALLS == 6
    assert chosen_by(session, "rules") == ["training_plan", "duplicate_check"]
    assert session["method"] == "llm" and len(llm.bodies) == -(-6 // at_once) + 1


def test_trying_out_a_plan_does_not_change_what_the_rules_see(client, llm):
    llm.answers = [tool_answer(call("training_plan", exclude=["c7"])), propose()]

    session = proposed(client, referral_csv(), use_llm=True)

    (referral,) = [item for item in session["proposals"] if item["column"] == "referral"]
    assert referral["evidence"]["used"] is True and referral["evidence"]["role"] != "user_excluded"


# Wide files


def test_llm_gets_sixty_columns_and_the_rules_use_all(client, llm):
    llm.answers = [propose(exclude("c70"))]

    session = proposed(client, referral_csv(extra=70), use_llm=True)

    message = json.loads(json.loads(llm.bodies[0])["messages"][1]["content"])
    assert len(message["training_plan"]["columns"]) == MAX_COLUMNS_SENT == 60
    assert message["training_plan"]["columns_not_shown"] == 17
    assert message["already_left_out"] == ["c1"]  # country is c76
    for text in ("c61", "c76", "c77", "referral"):
        assert text not in llm.bodies[0]
    assert found(session) == {DUPLICATES: "rules", REFERRAL: "rules"}
    # The LLM was never told anything about this column, so nothing supports its suggestion.
    assert [item[:2] for item in refused(session)] == [("exclude_column", "extra64")]


def test_tool_that_the_llm_calls_itself_is_still_cut_off(client, llm):
    session = investigate(client, llm, contents=referral_csv(extra=70), tools=("training_plan", "profile"))

    plan, *own = [step["result"] for step in session["steps"] if step["kind"] == "tool_call"][:3]
    assert len(plan["columns"]) == 77 and [len(result["columns"]) for result in own] == [60, 60]
    assert "c61" not in "".join(llm.bodies)


# An LLM that fails


@pytest.mark.parametrize("answers", [
    [LLMError("The LLM answered with status 401.", can_retry=False)],
    [timeout_error(), timeout_error()],
    [tool_answer(call("profile"), call("target_analysis")), timeout_error(), timeout_error()],
    [tool_answer(call("duplicate_check")), timeout_error(), timeout_error()],
    [tool_answer(call("training_plan", exclude=["c7"])), timeout_error(), timeout_error()],
    [tool_answer(call("duplicate_check", path="x")), timeout_error(), timeout_error()],
])
@pytest.mark.parametrize("extra", [0, 70])
def test_all_proposals_of_the_rules_are_there_if_the_llm_fails(client, llm, answers, extra):
    llm.answers = [
        answer.replace("c7", f"c{7 + extra}") if isinstance(answer, str) else answer for answer in answers
    ]

    session = proposed(client, referral_csv(extra=extra), use_llm=True)

    assert session["method"] == "rules" and session["method_reason"]
    assert actions(session) == [DUPLICATES, REFERRAL] and set(found(session).values()) == {"rules"}
    assert chosen_by(session, "rules").count("training_plan") == 1
    assert set(steps(session, "tool_call")) >= {
        "profile", "quality_check", "duplicate_check", "target_analysis", "training_plan",
    }


# Restarts


def run_until_crash(monkeypatch, llm, owner, name, time):
    """Start a session, and end the server right after a function did its work for the nth time."""
    original, count = getattr(owner, name), []

    @functools.wraps(original)
    def crash(*args, **options):
        result = original(*args, **options)
        count.append(1)
        if len(count) == time:
            raise agent_graph.AgentStopped
        return result

    with monkeypatch.context() as patch:
        patch.setattr(owner, name, crash)
        with app() as first:
            session_id = start(first, referral_csv(), use_llm=True)
            wait_until(lambda: not first.app.state.agent_worker.is_running)
    return session_id


@pytest.mark.parametrize("owner, name, time", [
    *[(agent_graph.AgentGraph, "choose_tool", time) for time in (1, 2, 3, 4)],
    *[(agent_graph.AgentGraph, "run_tool", time) for time in (1, 2, 3)],
    (agent_graph.AgentGraph, "propose", 1), (agent_store, "add_llm_proposals", 1),
])
def test_restart_repeats_no_tool_and_no_proposal(llm, monkeypatch, owner, name, time):
    llm.answers = [tool_answer(call("profile")), propose(exclude("c3"), exclude("c1"), REMOVE)]
    ran, original = [], agent_graph.run_tool
    monkeypatch.setattr(
        agent_graph, "run_tool", lambda tool, *args, **options: (ran.append(tool), original(tool, *args, **options))[1]
    )
    session_id = run_until_crash(monkeypatch, llm, owner, name, time)

    with app() as second:
        session = reach(second, session_id, "waiting_for_approval")

    assert ran == steps(session, "tool_call") == ["training_plan", "profile", "duplicate_check"]
    assert found(session) == {("exclude_column", "city"): "llm", DUPLICATES: "both", REFERRAL: "rules"}
    assert len(session["proposals"]) == 3 and len(session["refused_suggestions"]) == 1
    assert session["method"] == "llm" and len(llm.bodies) == 2


def test_restart_after_the_change_to_rules_still_runs_the_missing_tools(llm, monkeypatch):
    llm.answers = [timeout_error(), timeout_error()]
    session_id = run_until_crash(monkeypatch, llm, agent_store, "use_rules", 1)

    with app() as second:
        session = reach(second, session_id, "waiting_for_approval")

    assert actions(session) == [DUPLICATES, REFERRAL]
    assert len(steps(session, "tool_call")) == len(set(steps(session, "tool_call"))) == 5


# Refused suggestions


def test_refused_suggestions_have_clear_reasons(client, llm):
    session = investigate(
        client, llm, exclude("c1"), exclude("c6"), exclude("c6", action="include_column"),
        exclude("c5"), exclude("c2", action="include_column"), exclude("c3", evidence_from="profile"),
    )

    assert refused(session) == [
        ("exclude_column", "customer_id", "This column is already left out."),
        ("exclude_column", "country", "This column is already left out."),
        ("include_column", "country", "This column cannot be used. Empty or has only one value."),
        ("exclude_column", "churn", "This is the column to predict."),
        ("include_column", "age", "This column is already used."),
        ("exclude_column", "city", "The tool that the LLM named found nothing about this column."),
    ]
    assert session["method"] == "llm"  # the rules have added their proposals, so nothing is missing
    assert actions(session) == [DUPLICATES, REFERRAL]


def test_removal_is_refused_if_there_are_no_duplicates(client, llm):
    session = investigate(client, llm, REMOVE, contents=referral_csv(copies=0))

    assert refused(session) == [("remove_duplicates", None, "There are no duplicate rows.")]
    assert actions(session) == [REFERRAL]


def test_text_of_the_llm_is_never_shown_as_a_refused_suggestion(client, llm):
    session = investigate(
        client, llm, exclude("c1", "EVIL reason"), exclude("c99", "EVIL"), exclude("EVIL"), "EVIL",
        {"action": "EVIL", "column": "c2"}, {"action": "exclude_column", "column": "c1", "evidence_from": "EVIL"},
        {"action": "include_column", "evidence_from": "training_plan"}, None, 7,
    )

    assert "EVIL" not in json.dumps([session["refused_suggestions"], session["proposals"]])
    assert refused(session) == [
        ("exclude_column", "customer_id", "This column is already left out."),
        ("exclude_column", None, "The LLM did not name a column of this file."),
        (None, None, "The app does not know this action, or could not read the suggestion."),
        ("include_column", None, "The LLM did not name a column of this file."),
    ]
    (step,) = [item for item in session["steps"] if item["name"] == "proposed"]
    assert step["details"]["refused"] == session["refused_suggestions"]


def test_suggestion_that_is_shown_is_not_also_refused(client, llm):
    session = investigate(client, llm, exclude("c3", evidence_from="profile"), exclude("c3"), exclude("c3"))

    assert found(session)[("exclude_column", "city")] == "llm" and session["refused_suggestions"] == []


def test_suggestions_above_the_limit_are_refused_together(client, llm):
    session = investigate(client, llm, *[exclude("c3")] * 20, exclude("c2"), exclude("c4"))

    assert refused(session) == [(None, None, "The app checks only the first 20 suggestions.")]
    assert ("exclude_column", "age") not in actions(session)


def test_tool_call_cannot_pose_as_the_step_with_refused_suggestions(client, llm):
    llm.answers = [tool_answer(call("proposed", refused=["EVIL"])), propose()]

    assert proposed(client, referral_csv(), use_llm=True)["refused_suggestions"] == []


# The explanation


def explain(client, llm, *answers):
    llm.answers = [propose(), *answers]
    session = proposed(client, make_copies(), use_llm=True)
    assert decide(client, session, "remove_duplicates").status_code == 200
    return reach(client, session["session_id"], "succeeded")


def test_unusual_hyphen_is_accepted_and_the_original_answer_is_kept(client, llm):
    text = "In cross\u2011validation it reached\u00a0{cv_score}."

    session = explain(client, llm, text_answer(text))

    assert session["explanation_source"] == "llm" and session["explanation_note"] is None
    assert session["explanation"].startswith("In cross-validation it reached ")
    received = json.loads(session["llm_requests"][-1]["received"])
    assert received["choices"][0]["message"]["content"] == text


@pytest.mark.parametrize("text, word", [
    ("The score is 0.9.", "number"), ("It is twice as good.", "number"), ("It reached \u00bd.", "number"),
    ("It reached {test_score}%.", "placeholder"), ("It reached {made_up}.", "placeholder"),
    ("See https://evil.example.", "link"), ("It is good \U0001f600.", "character"), ("word " * 400, "long"),
])
def test_user_learns_why_an_explanation_was_refused(client, llm, text, word):
    session = explain(client, llm, text_answer(text))

    assert session["explanation_source"] == "rules" and word in session["explanation_note"]
    assert text not in session["explanation_note"] and text not in session["explanation"]


def test_user_learns_why_there_is_no_explanation_of_the_llm(client, llm):
    session = explain(client, llm, timeout_error(), timeout_error())

    assert session["explanation_source"] == "rules" and "in time" in session["explanation_note"]


def test_good_explanation_needs_no_note(client, llm):
    assert explain(client, llm, text_answer(GOOD_TEXT))["explanation_note"] is None


def test_rules_session_needs_no_note(client):
    session = proposed(client)
    decide(client, session)

    assert reach(client, session["session_id"], "succeeded")["explanation_note"] is None


def test_data_of_these_tests_is_read_as_intended():
    df = pd.read_csv(io.BytesIO(referral_csv(extra=70)))

    assert list(df.columns)[75:] == ["country", "referral"] and len(df) == 125
