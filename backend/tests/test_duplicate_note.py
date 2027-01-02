"""An explanation must not promise more than the test rows can show."""

import pytest

from services.agent_explainer import add_duplicate_note, explain_by_rules
from services.model_trainer import DUPLICATES_KEPT_WARNING
from tests.agent_helpers import (  # noqa: F401
    client, decide, llm, make_copies, no_real_llm, proposed, reach, text_answer,
)
from tests.test_agent_explainer import RUN
from tests.test_agent_sessions import GOOD_TEXT, INVESTIGATE

KEPT = {**RUN, "warnings": [*RUN["warnings"], DUPLICATES_KEPT_WARNING]}
NOTE = "Duplicate rows were kept, so the score may look better than it really is."


def test_rules_do_not_claim_that_the_test_rows_were_new():
    text = explain_by_rules(RUN, removed_rows=0)

    assert "24 held-out test rows" in text and "seen" not in text


def test_note_is_only_added_if_duplicates_were_kept():
    assert add_duplicate_note("It works.", KEPT) == f"It works. {NOTE}"
    assert add_duplicate_note("It works.", RUN) == "It works."
    assert add_duplicate_note("It works.", {**RUN, "warnings": None}) == "It works."


def test_failed_run_has_no_score_to_doubt():
    assert add_duplicate_note("No model.", {**KEPT, "status": "failed"}) == "No model."


@pytest.mark.parametrize("source", ["rules", "llm"])
def test_app_adds_the_note_after_every_explanation(client, llm, source):
    llm.answers = [*INVESTIGATE, text_answer(GOOD_TEXT if source == "llm" else "It is 99.")]
    session = proposed(client, use_llm=True)

    decide(client, session)
    session = reach(client, session["session_id"], "succeeded")

    assert session["explanation_source"] == source
    assert session["explanation"].endswith(f" {NOTE}") and session["explanation"].count(NOTE) == 1


def test_no_note_after_the_duplicates_were_removed(client):
    session = proposed(client)

    decide(client, session, "remove_duplicates")

    assert NOTE not in reach(client, session["session_id"], "succeeded")["explanation"]
