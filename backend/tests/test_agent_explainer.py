"""The LLM writes words only. Every number in an explanation is filled in by the server."""

import pytest

from services.agent_explainer import (
    PLACEHOLDERS, check_reason, explain_by_rules, fill_explanation, use_plain_characters,
)

RUN = {
    "status": "succeeded", "error": None, "target_column": "churn", "best_model": "random_forest",
    "score_name": "balanced_accuracy", "score": 0.9123,
    "metrics": {"accuracy": 0.95, "balanced_accuracy": 0.9123},
    "simple_guess_metrics": {"accuracy": 0.6, "balanced_accuracy": 0.5},
    "leaderboard": [
        {"model": "random_forest", "mean_score": 0.9, "score_spread": 0.01},
        {"model": "simple_guess", "mean_score": 0.5, "score_spread": 0.0},
    ],
    "settings": {"train_rows": 96, "test_rows": 24, "random_seed": 42},
    "features_used": ["age", "city"], "excluded_columns": [{"column_name": "customer_id"}],
    "warnings": ["Fewer than 30 test rows, so scores may change a lot."],
}


def test_placeholders_are_filled_with_stored_results():
    text = (
        "The best model, {best_model}, reached a {score_name} of {test_score}, while guessing "
        "reached {guess_score}. It learned from {train_rows} rows ({test_rows} were held back)."
    )

    assert fill_explanation(text, RUN, removed_rows=5) == (
        "The best model, random forest, reached a balanced accuracy of 0.9123, while guessing "
        "reached 0.5. It learned from 96 rows (24 were held back)."
    )


def test_every_placeholder_can_be_filled():
    text = "Results: " + " ".join(f"{{{name}}}" for name in PLACEHOLDERS)

    assert "{" not in fill_explanation(text, RUN, removed_rows=5)


@pytest.mark.parametrize("text", [
    "It was right in 99 of the cases.",
    "The score is 0.9123.",  # even a correct number must come from the server
    "It reached ninety-nine percent.", "It reached ninetynine.", "It is twice as good.",
    "About half of the rows.", "One model won.", "The first model won.", "A dozen rows.",
    "The score is XCIX.", "A couple of rows.", "Nearly a hundred rows.", "Three-quarters of the rows.",
    "It reached ９９.", "It reached ½.", "It reached ²​.", "It reached Ⅷ.", "It reached 五.", "It reached ٩.",
    "It was sеven times better.",  # with a Cyrillic letter
    "It was se\u200bven times better.",
    "The score is {made_up}.", "The score is {Test_Score}.", "The score is { test_score }.",
    "The score is {test_score", "The score is test_score}.", "{{test_score}}", "{}", "{test_score:x}",
    "The score is {test_score}%.", "The score is {test_score} percent.", "The score is -{test_score}.",
    "The score is {test_score}{guess_score}.", "The score is {test_score}k.", "The score is x{test_score}.",
    "See https://evil.example.", "See www.evil.example.", "See evil.example now.", "See evil.com/x.",
    "[click](here)", "<b>good</b>", "Write to me@evil.",
    "", "   ", "word " * 400,
    "It reached 90%.", "It reached \uff19\uff19.", "It reached \u00bd.", "It reached x\u20112.",
    "The score is \u2011{test_score}.", "The score is {test_score}\u00a0%.", "The score is {test_score}\u2011fold.",
    # Other unusual hyphens and invisible characters stay refused.
    "It is well\u2212known.", "It is well\u00adknown.", "It is well\u2012known.", "It is well\u2060known.",
])
def test_text_that_breaks_a_rule_is_refused(text):
    assert fill_explanation(text, RUN, removed_rows=0) is None


@pytest.mark.parametrize("text", [
    "Someone should often check this; none of it is done.",
    "The model\u2019s score \u2013 {test_score} \u2013 is good.",
    "Is {test_score} better than {guess_score}? Yes!",
    "Good news.\n\nThe model works.",
])
def test_ordinary_text_is_accepted(text):
    assert fill_explanation(text, RUN, removed_rows=0)


def test_placeholder_without_a_result_is_refused():
    run = {**RUN, "simple_guess_metrics": {"balanced_accuracy": None}}

    assert fill_explanation("Guessing reached {guess_score}.", run, removed_rows=0) is None
    assert fill_explanation("The score is {test_score}.", run, removed_rows=0)


def test_rules_explain_a_success_with_stored_numbers():
    text = explain_by_rules(RUN, removed_rows=5)

    for part in ("random forest", "balanced accuracy", "0.9123", "0.5", "96", "24", "churn", "5 duplicate"):
        assert part in text
    assert "1 warning" in text


def test_rules_explain_a_failure():
    text = explain_by_rules({**RUN, "status": "failed", "error": "The dataset was deleted."}, removed_rows=0)

    assert "The dataset was deleted." in text and "0.9123" not in text


def test_rules_explain_a_score_that_could_not_be_calculated():
    run = {**RUN, "score": None, "metrics": {}, "simple_guess_metrics": None}

    assert "None" not in explain_by_rules(run, removed_rows=0)


@pytest.mark.parametrize("text, accepted", [
    ("It looks like an identifier, so a model could memorize it.", True),
    ("Remove it, because 99 rows are wrong.", False), ("See evil.example.", False),
    ("It has {test_score}.", False), ("", False), ("word " * 100, False),
])
def test_reasons_follow_the_same_rules_without_placeholders(text, accepted):
    assert check_reason(text) is accepted


def test_real_answer_with_an_unusual_hyphen_is_accepted():
    """Groq's gpt-oss-120b wrote this, and it was refused because of one character."""
    text = (
        "The model that performed best is {best_model}. After removing {removed_rows} duplicate rows, it "
        "learned from {train_rows} rows using {columns_used} columns while {columns_left_out} columns were "
        "left out. When we checked its performance on the {test_rows} held-out rows, it achieved a "
        "{score_name} of {test_score} compared with {guess_score} for simple guessing, and during "
        "cross\u2011validation it averaged {cv_score}. There were {warning_count} warnings to review."
    )

    assert fill_explanation(text, RUN, removed_rows=15) == (
        "The model that performed best is random forest. After removing 15 duplicate rows, it "
        "learned from 96 rows using 2 columns while 1 columns were "
        "left out. When we checked its performance on the 24 held-out rows, it achieved a "
        "balanced accuracy of 0.9123 compared with 0.5 for simple guessing, and during "
        "cross-validation it averaged 0.9. There were 1 warnings to review."
    )


def test_only_four_characters_are_replaced():
    assert use_plain_characters("a\u2010b\u2011c\u00a0d\u202fe") == "a-b-c d e"
    others = "\u2012\u2212\u00ad\u2009\u3000\u200b\uff19\u00bd\u2460\u2019"
    assert use_plain_characters(others) == others
