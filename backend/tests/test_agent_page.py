"""The agent and the cleaning tools on the web page.

These tests read the page's source. How it behaves was checked in Chrome.
"""

import re

import pytest
from fastapi.testclient import TestClient

from main import app


@pytest.fixture(scope="module")
def page():
    return TestClient(app).get("/app").text


def test_texts_are_never_treated_as_html(page):
    for dangerous in (
        "innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "createContextualFragment",
        "DOMParser", "srcdoc", "setHTML", "eval(", "new Function", "javascript:",
    ):
        assert dangerous not in page


def test_every_id_exists_once_and_every_used_id_exists(page):
    ids = re.findall(r'\bid="([^"]+)"', page)
    used = set(re.findall(r'\$\("([^"]+)"\)', page)) | set(re.findall(r'say\("([^"]+)"', page))
    referenced = {
        name for names in re.findall(r'(?:for|aria-labelledby|aria-describedby)="([^"]+)"', page)
        for name in names.split()
    }

    assert len(ids) == len(set(ids))
    assert used | referenced <= set(ids)


def test_consent_is_unchecked_and_disabled_until_an_llm_is_known(page):
    (box,) = re.findall(r'<input[^>]*id="useLlm"[^>]*>', page)

    assert "disabled" in box and "checked" not in box
    assert 'call("/agent/llm"' in page
    for word in ("column names", "never sends rows", "cell values", "header row"):
        assert word in page
    assert "llm_server" in page and "llm_model" in page


def test_page_says_that_rejecting_everything_still_trains(page):
    assert "Rejecting everything still trains" in page
    assert re.search(r'<button id="applyAgent" disabled>Apply and train</button>', page)
    assert re.search(r'<button[^>]*id="cancelAgent" disabled>Cancel', page)


def test_what_was_sent_is_closed_until_it_is_opened(page):
    assert re.search(r'<details id="sentDetails">\s*<summary>What was sent to the LLM</summary>', page)


def test_page_offers_cleaning_and_warns_about_filled_blanks(page):
    for path in ("find-duplicates", "remove-duplicates", "recommend-cleaning", "apply-cleaning"):
        assert f'"{path}"' in page
    assert "Do not train with a file whose blanks were filled" in page
    assert "(cleaned" in page


def test_page_does_not_claim_that_the_test_rows_were_new(page):
    assert "unseen" not in page and "held-out test rows" in page


def test_status_messages_are_announced(page):
    for name in ("agentConnection", "startMsg", "sessionMsg", "decisionMsg", "decisionHint", "duplicateMsg", "blankMsg"):
        (tag,) = re.findall(rf'<[^>]*id="{name}"[^>]*>', page)
        assert 'role="status"' in tag


def test_decisions_come_before_the_list_of_steps(page):
    order = ["proposals", "decisionHint", "rejectNote", "applyAgent", "cancelAgent", "stepsDetails", "agentSteps"]
    places = [page.index(f'id="{name}"') for name in order]

    assert places == sorted(places)
    assert re.search(r'<details id="stepsDetails" open>\s*<summary>What the agent did</summary>', page)


def test_page_has_its_own_words_if_nothing_was_suggested(page):
    assert '"No changes suggested."' in page
    assert '? "Train" : "Apply and train"' in page


def test_only_the_main_buttons_are_filled(page):
    for name in ("applyAgent", "startAgent", "predict"):
        (tag,) = re.findall(rf'<button id="{name}"[^>]*>', page)
        assert "class" not in tag
    (cancel,) = re.findall(r'<button[^>]*id="cancelAgent"[^>]*>', page)
    assert 'class="outlined"' in cancel
    assert '"outlined danger"' in page


def test_open_session_is_named_in_plain_text(page):
    assert 'button(s.session_id === opened?.id ? "Shown"' not in page
    assert 's.session_id === opened?.id ? "Shown" : button("Open"' in page


def test_page_says_who_found_a_proposal(page):
    for text in ("Found by the LLM", "Found by rules", "Found by both"):
        assert text in page


def test_refused_suggestions_are_a_closed_list_under_the_proposals(page):
    assert re.search(
        r'<details id="refusedDetails" hidden><summary>Suggestions the app refused</summary><ul id="refused">', page
    )
    assert page.index('id="proposals"') < page.index('id="refusedDetails"') < page.index('id="applyAgent"')


def test_page_says_why_rules_wrote_the_explanation(page):
    assert "explanation_note" in page and "Rules in this app wrote this explanation." in page


def test_one_suggested_change_is_not_written_as_many(page):
    assert '"suggested change is"' in page and '"suggested changes are"' in page
