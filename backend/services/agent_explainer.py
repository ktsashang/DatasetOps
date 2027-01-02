"""Explain a result. Only the server writes numbers, from the stored run.

An LLM may write the sentences, with placeholders where a number belongs. Its text is
refused as a whole if it breaks a rule, because repairing it could change its meaning.
"""

import re
from typing import Any

from services.model_trainer import DUPLICATES_KEPT_WARNING

PLACEHOLDERS = {
    "best_model": "the kind of model that won",
    "score_name": "the name of the score",
    "test_score": "the score of the model on the test rows",
    "guess_score": "the same score for simple guessing",
    "cv_score": "the average score of the model in cross-validation",
    "train_rows": "how many rows it learned from",
    "test_rows": "how many rows it was tested on",
    "columns_used": "how many columns it uses",
    "columns_left_out": "how many columns were left out",
    "removed_rows": "how many duplicate rows were removed before training",
    "warning_count": "how many warnings the result has",
}
DUPLICATE_NOTE = "Duplicate rows were kept, so the score may look better than it really is."
MAX_EXPLANATION_LENGTH = 1500
MAX_REASON_LENGTH = 300

# A placeholder must stand alone. In "-{x}", "{x}%" or "{x}k" the text would change the number.
PLACEHOLDER = re.compile(r"(?:(?<=[\s(])|^)\{([a-z_]+)\}(?=[\s.,;:!?)]|$)")
# Only these characters are allowed, which excludes digits of every script, fractions,
# invisible characters, letters that only look Latin, percent signs, HTML and Markdown links.
ALLOWED_TEXT = re.compile(r"[A-Za-z\s.,;:!?()'\"\u2018\u2019\u201c\u201d\u2013\u2014*-]*")
LINK = re.compile(r"\S\.[A-Za-z]|www\.|https?:", re.IGNORECASE)
NUMBER_WORD = re.compile(
    "(?:"
    "zero|ones?|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen"
    "|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy"
    "|eighty|ninety|hundred|thousand|million|billion|trillion|dozen"
    "|first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|twelfth"
    "|twentieth|hundredth|thousandth|half|halve|halved|halves|quarter|once|twice|thrice"
    "|double|doubled|triple|tripled|quadruple|percent|percentage|percentile|couple|pair|nil"
    ")+s?"
)
ROMAN_NUMBER = re.compile(r"\b[IVXLCDM]{2,}\b")
# Hyphens and spaces that forbid a line break. LLMs write them in ordinary words. Only these
# are replaced: normalizing the text (NFKC) would also turn "\u00bd" into digits.
PLAIN_CHARACTERS = str.maketrans({"\u2010": "-", "\u2011": "-", "\u00a0": " ", "\u202f": " "})


def use_plain_characters(text: str) -> str:
    """Replace unusual hyphens and spaces. Everything else the LLM wrote stays."""
    return text.translate(PLAIN_CHARACTERS)


def _find_problem(text: str, limit: int) -> str | None:
    """Return which rule a text breaks, or None. The answer never quotes the text."""
    words = re.findall(r"[a-z]+", text.lower())
    if not text.strip():
        return "it had no words"
    if len(text) > limit:
        return "it was too long"
    if "{" in text or "}" in text:
        return "it used a placeholder that is unknown, has no value or is in the wrong place"
    if LINK.search(text):
        return "it contained a link"
    if (
        any(character.isnumeric() for character in text)
        or ROMAN_NUMBER.search(text)
        or any(NUMBER_WORD.fullmatch(word) for word in words)
    ):
        return "it contained a number or a word for a number"
    if not ALLOWED_TEXT.fullmatch(text):
        return "it contained a character that is not allowed"
    return None


def check_reason(text: str) -> bool:
    """Return whether the LLM's reason for an action may be shown."""
    return _find_problem(text, MAX_REASON_LENGTH) is None


def _number(value: float | int | None) -> str | None:
    return None if value is None else f"{value:g}" if isinstance(value, float) else str(value)


def placeholder_values(run: dict[str, Any], removed_rows: int) -> dict[str, str | None]:
    """Return the text for every placeholder, or None if the run has no such result."""
    name, settings = run["score_name"], run["settings"] or {}
    cv_scores = {row["model"]: row["mean_score"] for row in run["leaderboard"] or []}
    return {
        "best_model": run["best_model"] and run["best_model"].replace("_", " "),
        "score_name": name and name.replace("_", " "),
        "test_score": _number(run["score"]),
        "guess_score": _number((run["simple_guess_metrics"] or {}).get(name)),
        "cv_score": _number(cv_scores.get(run["best_model"])),
        "train_rows": _number(settings.get("train_rows")),
        "test_rows": _number(settings.get("test_rows")),
        "columns_used": _number(len(run["features_used"] or [])),
        "columns_left_out": _number(len(run["excluded_columns"] or [])),
        "removed_rows": _number(removed_rows),
        "warning_count": _number(len(run["warnings"] or [])),
    }


def check_explanation(
    text: str, run: dict[str, Any], removed_rows: int
) -> tuple[str | None, str | None]:
    """Put the stored results into the LLM's text.

    Returns the finished text, or None and which rule it breaks.
    """
    text = use_plain_characters(text)
    values = placeholder_values(run, removed_rows)
    # A placeholder without a value keeps its braces, so it is refused like a broken one.
    rest = PLACEHOLDER.sub(lambda match: match[0] if values.get(match[1]) is None else "", text)
    if problem := _find_problem(rest + " ", MAX_EXPLANATION_LENGTH):
        return None, problem
    return PLACEHOLDER.sub(lambda match: values[match[1]], text).strip(), None


def fill_explanation(text: str, run: dict[str, Any], removed_rows: int) -> str | None:
    """Return the LLM's text with the stored results, or None if it breaks a rule."""
    return check_explanation(text, run, removed_rows)[0]


def _count(number: int, noun: str, verb: bool = False) -> str:
    """Return a number with its noun, and "was" or "were" on request."""
    counted = f"{number} {noun}{'' if number == 1 else 's'}"
    return f"{counted} {'was' if number == 1 else 'were'}" if verb else counted


def explain_by_rules(run: dict[str, Any], removed_rows: int) -> str:
    """Explain a finished run without an LLM."""
    target = run["target_column"]
    if run["status"] != "succeeded":
        return f"There is no model for {target}. {run['error']}"

    values = placeholder_values(run, removed_rows)
    score = values["test_score"] or "not available"
    guess = values["guess_score"] or "not available"
    sentences = [
        f"The best model for {target} is a {values['best_model']}.",
        f"On {values['test_rows']} held-out test rows, its {values['score_name']} is "
        f"{score}. For simple guessing it is {guess}.",
        f"It learned from {values['train_rows']} rows and uses "
        f"{_count(len(run['features_used'] or []), 'column')}. "
        f"{_count(len(run['excluded_columns'] or []), 'column', verb=True)} left out.",
    ]
    if removed_rows:
        sentences.append(f"{_count(removed_rows, 'duplicate row', verb=True)} removed before training.")
    if run["warnings"]:
        sentences.append(f"Read the {_count(len(run['warnings']), 'warning')} before you rely on it.")
    return " ".join(sentences)


def add_duplicate_note(text: str, run: dict[str, Any]) -> str:
    """Say that the score may look too good, if copies can be in both training and test rows.

    The app adds this itself, because an LLM could leave it out.
    """
    was_kept = DUPLICATES_KEPT_WARNING in (run["warnings"] or [])
    return f"{text} {DUPLICATE_NOTE}" if was_kept and run["status"] == "succeeded" else text
