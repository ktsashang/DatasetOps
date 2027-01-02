"""The three actions an agent may propose, and the rules they must follow.

What an LLM proposes is only a wish. The server checks it against the same plan that
training uses, and takes the evidence from stored tool results. Then the rules add what the
LLM left out, so an LLM session never shows less than a session without one.
"""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from services.agent_explainer import check_reason, use_plain_characters
from services.agent_tools import (
    DUPLICATE_NOTE,
    MAX_COLUMNS_SENT,
    ColumnId,
    column_ids,
    cut_plan,
)
from services.csv_service import parse_csv_contents
from services.database import AgentProposal, AgentSession, AgentStep
from services.dataset_store import read_dataset_file
from services.duplicate_remover import remove_duplicate_lines
from services.errors import UserInputError
from services.model_trainer import prepare_training_data
from services.training_planner import plan_training

REMOVE, INCLUDE, EXCLUDE = "remove_duplicates", "include_column", "exclude_column"
MAX_PROPOSALS = 20  # that are read from an LLM
PLAN, DUPLICATE_CHECK = "training_plan", "duplicate_check"
# The rules take their proposals from the results of these tools.
TOOLS_FOR_RULES = (PLAN, DUPLICATE_CHECK)

NOT_READABLE = "The app does not know this action, or could not read the suggestion."
TOO_MANY = f"The app checks only the first {MAX_PROPOSALS} suggestions."


class WantedAction(BaseModel):
    """One action as an LLM writes it."""

    model_config = ConfigDict(extra="ignore")

    action: Literal["remove_duplicates", "include_column", "exclude_column"]
    column: ColumnId | None = None
    reason: str = ""
    evidence_from: str = ""


def _latest_results(calls: list[AgentStep], chosen_by: str) -> dict[str, dict[str, Any]]:
    """Return the newest successful result of every tool that "llm" or "rules" chose."""
    return {
        call.name: call.result for call in calls
        if call.result is not None and call.details["chosen_by"] == chosen_by
    }


def server_plan(calls: list[AgentStep]) -> dict[str, Any] | None:
    """Return the plan that the server asked for. It has every column, and no changes."""
    return _latest_results(calls, "rules").get(PLAN)


def missing_tools(calls: list[AgentStep], needed: tuple[str, ...]) -> list[str]:
    """Return the needed tools that the server must still run.

    A successful call of the LLM is enough, except for the plan: the LLM can try out
    changes in it, and gets only the first columns. The server runs no tool twice.
    """
    done = {call.name for call in calls if call.details["chosen_by"] == "rules"}
    done |= _latest_results(calls, "llm").keys() - {PLAN}
    return [name for name in needed if name not in done]


def _find_evidence(result: dict[str, Any], column_id: str) -> dict[str, Any] | None:
    """Return what a tool result says about a column, or None if it says nothing."""
    found = {}
    for name, rows in result.items():
        for row in rows if isinstance(rows, list) else []:
            if row == column_id:
                found[name] = True
            elif isinstance(row, dict) and row.get("id") == column_id:
                facts = {key: value for key, value in row.items() if key != "id"}
                found.update(facts if name == "columns" else {name: facts or True})
    return found or None


# What the rules find


def _find_removal_problem(contents: bytes, counts: dict[str, Any] | None) -> str | None:
    """Return why duplicates cannot be removed, or None if they can."""
    if counts is None:
        return "The app could not check for duplicate rows."
    if not counts["duplicate_count"]:
        return "There are no duplicate rows."
    try:
        remove_duplicate_lines(contents)
    except UserInputError:
        return "The duplicate rows cannot be removed without changing something else in the file."
    return None


def _propose_removal(counts: dict[str, Any]) -> dict[str, Any]:
    removed, total = counts["duplicate_count"], counts["total_rows"]
    return {
        "action": REMOVE,
        "column_name": None,
        # Always written by the app, because the user must know exactly what will go.
        "reason": (
            f"{removed} of {total} rows are exact copies of an earlier row and will be removed "
            f"in a new dataset. The first of them stays. {DUPLICATE_NOTE}"
        ),
        "reason_source": "rules",
        "evidence": {"tool": DUPLICATE_CHECK, **counts},
        "found_by": "rules",
    }


def _default_reason(action: str, column: dict[str, Any]) -> str:
    if action == INCLUDE:
        return (
            f"The plan leaves this column out: {column['reason']} "
            "Include it only if it is a real measurement."
        )
    return column["review_reason"] or "The agent suggests training without this column."


def _propose_column(
    action: str, column: dict[str, Any], tool: str, evidence: dict[str, Any], found_by: str
) -> dict[str, Any]:
    return {
        "action": action,
        "column_name": column["column_name"],
        "reason": _default_reason(action, column),
        "reason_source": "rules",
        "evidence": {"tool": tool, "plan_reason": column["reason"], **evidence},
        "found_by": found_by,
    }


# What the LLM suggests


def _use_reason(proposal: dict[str, Any], reason: str) -> dict[str, Any]:
    """Return the proposal with the LLM's reason, if that follows the rules for texts."""
    reason = use_plain_characters(reason).strip()
    if proposal["action"] == REMOVE or not check_reason(reason):
        return proposal
    return {**proposal, "reason": reason, "reason_source": "llm"}


def _find_column_problem(
    action: str, column: dict[str, Any] | None, evidence: dict[str, Any] | None,
    rules_disagree: bool,
) -> str | None:
    """Return why a column must not be included or excluded, or None if it may."""
    if column is None:
        return "The LLM did not name a column of this file."
    if column["role"] == "target":
        return "This is the column to predict."
    if rules_disagree:
        return "The rules in this app suggest the opposite for this column."
    if action == EXCLUDE and not column["used"]:
        return "This column is already left out."
    if action == INCLUDE and column["used"]:
        return "This column is already used."
    if action == INCLUDE and not column["can_change"]:
        return f"This column cannot be used. {column['blocked_reason']}"
    if evidence is None:
        return "The tool that the LLM named found nothing about this column."
    return None


def _read_wish(action: Any) -> WantedAction | None:
    try:
        return WantedAction.model_validate(action)
    except ValidationError:
        return None


def build_proposals(
    session: AgentSession, calls: list[AgentStep], llm_actions: list[Any] | None
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return the proposals, each at most once, and the suggestions that were refused.

    The rules propose to remove duplicates and to leave out every column that the plan uses
    but wants a person to check. ``llm_actions`` can add to that, but never replace it.
    A refused suggestion never repeats a text of the LLM.
    """
    contents, filename = read_dataset_file(session.dataset_id)
    df = parse_csv_contents(contents, filename).dataframe
    plan = plan_training(df, session.target_column, session.requested_task_type)
    columns = dict(zip(column_ids(df.columns), plan["columns"]))
    by_server, by_llm = _latest_results(calls, "rules"), _latest_results(calls, "llm")
    full_plan = by_server.get(PLAN, {})

    # Every proposal is stored under its column, or under REMOVE.
    by_rules = {}
    counts = by_server.get(DUPLICATE_CHECK) or by_llm.get(DUPLICATE_CHECK)
    removal_problem = _find_removal_problem(contents, counts)
    if removal_problem is None:
        by_rules[REMOVE] = _propose_removal(counts)
    for column_id, column in columns.items():
        if column["used"] and column["needs_review"]:
            evidence = _find_evidence(full_plan, column_id) or {}
            by_rules[column_id] = _propose_column(EXCLUDE, column, PLAN, evidence, "rules")

    # Only what the LLM was told can support what it suggests.
    told = {PLAN: cut_plan(full_plan, MAX_COLUMNS_SENT) if full_plan else {}, **by_llm}
    proposals, refused = {}, []

    def refuse(action: str | None, column: dict[str, Any] | None, reason: str) -> None:
        item = {"action": action, "column": column and column["column_name"], "reason": reason}
        if item not in refused:
            refused.append(item)

    wanted = llm_actions or []
    for wish in map(_read_wish, wanted[:MAX_PROPOSALS]):
        if wish is None:
            refuse(None, None, NOT_READABLE)
            continue
        key = REMOVE if wish.action == REMOVE else wish.column
        same = by_rules.get(key)
        if same and same["action"] == wish.action:
            proposals.setdefault(key, _use_reason({**same, "found_by": "both"}, wish.reason))
            continue
        if wish.action == REMOVE:
            refuse(REMOVE, None, removal_problem)
            continue
        column, tool = columns.get(key), wish.evidence_from
        evidence = _find_evidence(told.get(tool, {}), key)
        if problem := _find_column_problem(wish.action, column, evidence, same is not None):
            refuse(wish.action, column, problem)
            continue
        proposals.setdefault(
            key, _use_reason(_propose_column(wish.action, column, tool, evidence, "llm"), wish.reason)
        )
    if len(wanted) > MAX_PROPOSALS:
        refuse(None, None, TOO_MANY)

    missed = [item for key, item in by_rules.items() if key not in proposals]
    shown = [*proposals.values(), *missed]
    # The LLM may have named the wrong tool first, and the right one later.
    done = {(item["action"], item["column_name"]) for item in shown}
    return shown, [item for item in refused if (item["action"], item["column"]) not in done]


def approved_columns(proposals: list[AgentProposal], action: str) -> list[str]:
    """Return the columns for which the user approved an action."""
    return [
        item.column_name for item in proposals
        if item.action == action and item.decision == "approve"
    ]


def check_training(
    session: AgentSession, proposals: list[AgentProposal], decisions: dict[str, str]
) -> None:
    """Try the decisions on the data, without saving anything.

    Raises ValueError with an explanation if the approved actions do not work together.
    """
    approved = [item for item in proposals if decisions[item.id] == "approve"]
    contents, filename = read_dataset_file(session.dataset_id)
    if any(item.action == REMOVE for item in approved):
        contents, _ = remove_duplicate_lines(contents)
    prepare_training_data(
        parse_csv_contents(contents, filename).dataframe,
        session.target_column,
        session.requested_task_type,
        [item.column_name for item in approved if item.action == INCLUDE],
        [item.column_name for item in approved if item.action == EXCLUDE],
    )
