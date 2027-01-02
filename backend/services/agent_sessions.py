"""What users can do with agent sessions: start one, decide about it, or cancel it."""

from threading import Lock

from sqlalchemy.orm import Session

from services import agent_store as store
from services.agent_actions import check_training
from services.agent_graph import DATASET_GONE
from services.agent_llm import choose_method
from services.agent_store import SessionConflictError
from services.database import AgentSession
from services.dataset_store import DatasetNotFoundError, read_dataset
from services.errors import UserInputError
from services.model_trainer import prepare_training_data

MAX_NEW_SESSIONS = 10

# Counting the new sessions and adding one must not be split by another request.
_start_lock = Lock()


class TooManySessionsError(RuntimeError):
    """Raised when the agent already has too much to investigate."""


def _check_count(session: Session) -> None:
    if store.count_status(session, "investigating") >= MAX_NEW_SESSIONS:
        raise TooManySessionsError(
            f"The agent is already investigating {MAX_NEW_SESSIONS} sessions. Please try again later."
        )


def start_session(
    dataset_id: str, target_column: str, task_type: str | None, use_llm: bool,
    shown_llm: tuple[str | None, str | None] = (None, None),
) -> str:
    """Store a new session for the agent and return its ID.

    ``shown_llm`` is the server and model that the user saw when agreeing. Raises
    LLMChangedError if they are not the current ones, and ValueError if the dataset
    could not be trained anyway.
    """
    method, agreed_llm = choose_method(use_llm, shown_llm)
    csv_file = read_dataset(dataset_id)
    prepare_training_data(csv_file.dataframe, target_column, task_type)
    with _start_lock:
        return store.create(
            _check_count,
            agreed_llm,
            dataset_id=dataset_id,
            dataset_name=csv_file.filename,
            target_column=target_column,
            requested_task_type=task_type,
            use_llm=use_llm,
            **method,
        )


def _check_same_decision(session: AgentSession, decisions: dict[str, str]) -> None:
    """Accept a repeated request. Raise SessionConflictError for anything else."""
    if session.decided_at is None:
        raise SessionConflictError("This session has already ended.")
    if {item.id: item.decision for item in store.proposals(session.id)} != decisions:
        raise SessionConflictError("You have already decided about this session.")


def decide(session_id: str, decisions: list[tuple[str, str]]) -> None:
    """Store the decision about every proposal, exactly once.

    The approved actions are tried first. If they cannot be trained together, ValueError
    is raised and the session keeps waiting.
    """
    session, chosen = store.load(session_id), dict(decisions)
    if session.status == "investigating":
        raise SessionConflictError("The agent is still investigating. Please wait for its proposals.")
    if session.status != "waiting_for_approval":
        return _check_same_decision(session, chosen)

    proposals = store.proposals(session_id)
    if len(decisions) != len(chosen) or chosen.keys() != {item.id for item in proposals}:
        raise UserInputError("Please decide about every proposal of this session exactly once.")
    try:
        check_training(session, proposals, chosen)
    except DatasetNotFoundError:
        store.fail(session_id, DATASET_GONE)
        raise SessionConflictError(DATASET_GONE) from None
    if not store.save_decisions(session_id, chosen):
        # Another request was faster. It may have been the same one.
        _check_same_decision(store.load(session_id), chosen)
    return None
