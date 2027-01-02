"""The three actions an agent may propose, and the rules they must follow.

What an LLM proposes is only a wish. The server checks it against the same plan that
training uses, and takes the evidence from stored tool results.
"""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from services.agent_explainer import check_reason
from services.agent_tools import DUPLICATE_NOTE, TOOLS, ColumnId, column_ids
from services.csv_service import parse_csv_contents
from services.database import AgentProposal, AgentSession, AgentStep
from services.dataset_store import read_dataset_file
from services.duplicate_remover import remove_duplicate_lines
from services.errors import UserInputError
from services.model_trainer import prepare_training_data
from services.training_planner import plan_training

REMOVE, INCLUDE, EXCLUDE = "remove_duplicates", "include_column", "exclude_column"
MAX_PROPOSALS = 20


class WantedAction(BaseModel):
    """One action as an LLM writes it."""

    model_config = ConfigDict(extra="ignore")

    action: Literal["remove_duplicates", "include_column", "exclude_column"]
    column: ColumnId | None = None
    reason: str = ""
    evidence_from: Literal[tuple(TOOLS)]


def _latest_results(calls: list[AgentStep]) -> dict[str, dict[str, Any]]:
    """Return the newest successful result of every tool."""
    return {call.name: call.result for call in calls if call.result is not None}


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


def _propose_removal(contents: bytes, results: dict[str, dict]) -> dict[str, Any] | None:
    """Return the proposal to remove duplicates, if there are any that can be removed."""
    counts = results.get("duplicate_check")
    if not counts or not counts["duplicate_count"]:
        return None
    try:
        remove_duplicate_lines(contents)
    except UserInputError:
        return None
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
        "evidence": {"tool": "duplicate_check", **counts},
    }


def _default_reason(action: str, column: dict[str, Any]) -> str:
    if action == INCLUDE:
        return (
            f"The plan leaves this column out: {column['reason']} "
            "Include it only if it is a real measurement."
        )
    return column["review_reason"] or "The agent suggests training without this column."


def _propose_column(
    action: str, column_id: str | None, tool: str, reason: str,
    columns: dict[str, dict], results: dict[str, dict],
) -> dict[str, Any] | None:
    """Return the proposal to include or exclude a column, or None if a rule forbids it."""
    column = columns.get(column_id)
    evidence = _find_evidence(results.get(tool, {}), column_id)
    if column is None or evidence is None:
        return None
    allowed = column["used"] if action == EXCLUDE else not column["used"] and column["can_change"]
    if not allowed:
        return None
    accepted = check_reason(reason)
    return {
        "action": action,
        "column_name": column["column_name"],
        "reason": reason.strip() if accepted else _default_reason(action, column),
        "reason_source": "llm" if accepted else "rules",
        "evidence": {"tool": tool, "plan_reason": column["reason"], **evidence},
    }


def _read_wishes(actions: list[Any]) -> list[WantedAction]:
    wishes = []
    for action in actions[:MAX_PROPOSALS]:
        try:
            wishes.append(WantedAction.model_validate(action))
        except ValidationError:
            continue
    return wishes


def build_proposals(
    session: AgentSession, calls: list[AgentStep], llm_actions: list[Any] | None
) -> list[dict[str, Any]]:
    """Return the proposals that follow every rule, each at most once.

    Without ``llm_actions``, rules propose to remove duplicates and to leave out every
    column that the plan uses but wants a person to check.
    """
    contents, filename = read_dataset_file(session.dataset_id)
    df = parse_csv_contents(contents, filename).dataframe
    plan = plan_training(df, session.target_column, session.requested_task_type)
    columns = dict(zip(column_ids(df.columns), plan["columns"]))
    results = _latest_results(calls)
    if llm_actions is None:
        wishes = [WantedAction(action=REMOVE, evidence_from="duplicate_check")] + [
            WantedAction(action=EXCLUDE, column=column_id, evidence_from="training_plan")
            for column_id, column in columns.items() if column["used"] and column["needs_review"]
        ]
    else:
        wishes = _read_wishes(llm_actions)

    proposals, seen = [], set()
    for wish in wishes:
        # A column can only be included or excluded, never both.
        key = wish.column if wish.action != REMOVE else REMOVE
        if key in seen:
            continue
        if wish.action != REMOVE:
            proposal = _propose_column(
                wish.action, wish.column, wish.evidence_from, wish.reason, columns, results
            )
        elif wish.evidence_from == "duplicate_check":
            proposal = _propose_removal(contents, results)
        else:
            proposal = None
        if proposal:
            seen.add(key)
            proposals.append(proposal)
    return proposals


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
