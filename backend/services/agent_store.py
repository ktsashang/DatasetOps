"""Store agent sessions. Every change of status is one conditional update.

    investigating -> waiting_for_approval -> applying -> training -> explaining -> succeeded
                                              |     ^                          \\-> failed
                                              v     |
                                          waiting_for_queue

A session can be cancelled until its training is queued, and can fail at any time.
"""

import uuid
from collections.abc import Callable
from typing import Any

from sqlalchemy import func, select, update
from sqlalchemy.orm import Session

from services.database import (
    AgentLLMRequest,
    AgentProposal,
    AgentSession,
    AgentStep,
    DatasetParent,
    read_session,
    utc_now,
    write_session,
)
from services.predictor import MODEL_ID_PATTERN

ENDED = ("succeeded", "failed", "cancelled")
BEFORE_TRAINING = ("investigating", "waiting_for_approval", "applying", "waiting_for_queue")
# The agent thread works on these. In the other ones it waits for a person or a run.
WORKING = ("investigating", "applying", "waiting_for_queue", "training", "explaining")
LLM_PROPOSALS = "llm_proposed"
CREATED = "created"
PROPOSED, EXPLAINED = "proposed", "explained"


class SessionNotFoundError(LookupError):
    """Raised when there is no agent session with the given ID."""


class SessionConflictError(RuntimeError):
    """Raised when a request does not fit the status of a session."""


class SessionEndedError(RuntimeError):
    """Raised inside the agent when a session was cancelled or has ended meanwhile."""


def _find(session: Session, session_id: str) -> AgentSession:
    valid = MODEL_ID_PATTERN.fullmatch(session_id)
    found = session.get(AgentSession, session_id) if valid else None
    if found is None:
        raise SessionNotFoundError("No agent session has that ID.")
    return found


def load(session_id: str) -> AgentSession:
    """Return the session's own row. Changing it has no effect."""
    with read_session() as session:
        found = _find(session, session_id)
        session.expunge(found)
        return found


def change(session: Session, session_id: str, expected: tuple[str, ...], **values: Any) -> bool:
    """Change a session only if it still has an expected status. Return whether it had.

    One statement checks and changes the row, so of two requests only one succeeds.
    Without values, the row is only checked, and locked until the transaction ends.
    """
    values = values or {"status": AgentSession.status}
    return session.execute(
        update(AgentSession)
        .where(AgentSession.id == session_id, AgentSession.status.in_(expected))
        .values(**values)
        .execution_options(synchronize_session=False)
    ).rowcount == 1


def must_change(session: Session, session_id: str, expected: tuple[str, ...], **values: Any) -> None:
    """Change a session, or raise SessionEndedError, which undoes the transaction."""
    if not change(session, session_id, expected, **values):
        raise SessionEndedError("The session is no longer at this step.")


def add_step(
    session: Session, session_id: str, name: str, details: dict[str, Any] | None = None,
    error: str | None = None,
) -> None:
    """Record a step of the workflow."""
    now = utc_now()
    session.add(AgentStep(
        session_id=session_id, kind="step", name=name, details=details, error=error,
        created_at=now, finished_at=now,
    ))


def create(
    check: Callable[[Session], None], agreed_llm: dict[str, str] | None = None, **values: Any
) -> str:
    """Store a new session and return its ID. ``check`` may refuse it with an error.

    ``agreed_llm`` is the server and model that data may be sent to.
    """
    session_id = uuid.uuid4().hex
    with write_session() as session:
        check(session)
        session.add(AgentSession(
            id=session_id, status="investigating", created_at=utc_now(), **values
        ))
        session.flush()
        add_step(session, session_id, CREATED, agreed_llm)
    return session_id


def _agreed_llm(session: Session, session_id: str) -> tuple[str, str] | None:
    details = session.scalar(
        select(AgentStep.details)
        .where(
            AgentStep.session_id == session_id,
            AgentStep.kind == "step",  # an LLM can call a tool with any name
            AgentStep.name == CREATED,
        )
        .order_by(AgentStep.id)
        .limit(1)
    ) or {}
    server, model = details.get("llm_server"), details.get("llm_model")
    return (server, model) if server and model else None


def agreed_llm(session_id: str) -> tuple[str, str] | None:
    """Return the server and model that the user agreed to, or None if that is unknown."""
    with read_session() as session:
        return _agreed_llm(session, session_id)


def count_status(session: Session, status: str) -> int:
    """Return how many sessions have a status."""
    return session.scalar(
        select(func.count()).select_from(AgentSession).where(AgentSession.status == status)
    )


def list_unfinished(statuses: tuple[str, ...]) -> list[AgentSession]:
    """Return the sessions with these statuses, oldest first."""
    with read_session() as session:
        found = session.scalars(
            select(AgentSession)
            .where(AgentSession.status.in_(statuses))
            .order_by(AgentSession.created_at, AgentSession.id)
        ).all()
        session.expunge_all()
        return list(found)


def use_rules(session_id: str, reason: str) -> None:
    """Continue without an LLM from here on, and remember why."""
    with write_session() as session:
        must_change(
            session, session_id, ("investigating", "explaining"),
            method="rules", method_reason=reason,
        )
        add_step(session, session_id, "switched_to_rules", {"reason": reason})


def fail(session_id: str, message: str) -> bool:
    """End a session with an error. Return False if it had already ended."""
    with write_session() as session:
        unfinished = tuple({*BEFORE_TRAINING, *WORKING})
        if not change(
            session, session_id, unfinished, status="failed", error=message, finished_at=utc_now()
        ):
            return False
        add_step(session, session_id, "failed", error=message)
        return True


# Tool calls


def add_tool_calls(session_id: str, calls: list[dict[str, Any]], chosen_by: str) -> None:
    """Store tool calls before they run. They count from here on."""
    with write_session() as session:
        must_change(session, session_id, ("investigating",))
        for call in calls:
            session.add(AgentStep(
                session_id=session_id, kind="tool_call", name=call["name"],
                details={"arguments": call["arguments"], "chosen_by": chosen_by},
                created_at=utc_now(),
            ))


def finish_tool_call(step_id: int, result: dict[str, Any] | None, error: str | None) -> None:
    """Store what a tool call returned."""
    with write_session() as session:
        session.execute(
            update(AgentStep)
            .where(AgentStep.id == step_id)
            .values(result=result, error=error, finished_at=utc_now())
            .execution_options(synchronize_session=False)
        )


def tool_calls(session_id: str) -> list[AgentStep]:
    """Return all tool calls of a session in order."""
    with read_session() as session:
        found = session.scalars(
            select(AgentStep)
            .where(AgentStep.session_id == session_id, AgentStep.kind == "tool_call")
            .order_by(AgentStep.id)
        ).all()
        session.expunge_all()
        return list(found)


def add_llm_proposals(session_id: str, actions: list[Any]) -> None:
    """Store what the LLM proposed, before it is checked."""
    with write_session() as session:
        must_change(session, session_id, ("investigating",))
        add_step(session, session_id, LLM_PROPOSALS, {"actions": actions})


def llm_proposals(session_id: str) -> list[Any] | None:
    """Return what the LLM proposed, or None if it has not proposed anything yet."""
    with read_session() as session:
        details = session.scalar(
            select(AgentStep.details)
            .where(
                AgentStep.session_id == session_id,
                AgentStep.kind == "step",  # an LLM can call a tool with any name
                AgentStep.name == LLM_PROPOSALS,
            )
            .order_by(AgentStep.id.desc())
            .limit(1)
        )
        return details["actions"] if details else None


# Requests to an LLM


def add_llm_request(session_id: str, **values: Any) -> int:
    """Store a request before it is sent, unless the session was cancelled."""
    with write_session() as session:
        must_change(session, session_id, ("investigating", "explaining"))
        request = AgentLLMRequest(
            session_id=session_id, status="sent", created_at=utc_now(), **values
        )
        session.add(request)
        session.flush()
        return request.id


def finish_llm_request(request_id: int, **values: Any) -> None:
    """Store how a request ended."""
    with write_session() as session:
        session.execute(
            update(AgentLLMRequest)
            .where(AgentLLMRequest.id == request_id)
            .values(**values)
            .execution_options(synchronize_session=False)
        )


def llm_requests(session_id: str) -> list[AgentLLMRequest]:
    """Return all requests of a session in order."""
    with read_session() as session:
        found = session.scalars(
            select(AgentLLMRequest)
            .where(AgentLLMRequest.session_id == session_id)
            .order_by(AgentLLMRequest.id)
        ).all()
        session.expunge_all()
        return list(found)


# Proposals and decisions


def save_proposals(
    session_id: str, proposals: list[dict[str, Any]], refused: list[dict[str, Any]]
) -> None:
    """Store the proposals and wait for the user, in one transaction.

    ``refused`` says which suggestions of the LLM are not among them, and why.
    """
    with write_session() as session:
        must_change(session, session_id, ("investigating",), status="waiting_for_approval")
        for position, proposal in enumerate(proposals):
            session.add(AgentProposal(
                id=uuid.uuid4().hex, session_id=session_id, position=position, **proposal
            ))
        add_step(session, session_id, PROPOSED, {"proposals": len(proposals), "refused": refused})


def _proposals(session: Session, session_id: str) -> list[AgentProposal]:
    return list(session.scalars(
        select(AgentProposal)
        .where(AgentProposal.session_id == session_id)
        .order_by(AgentProposal.position)
    ))


def proposals(session_id: str) -> list[AgentProposal]:
    """Return the proposals of a session in order."""
    with read_session() as session:
        found = _proposals(session, session_id)
        session.expunge_all()
        return found


def save_decisions(session_id: str, decisions: dict[str, str]) -> bool:
    """Store the user's decisions. Return False if the session no longer waits for them."""
    with write_session() as session:
        now = utc_now()
        if not change(
            session, session_id, ("waiting_for_approval",), status="applying", decided_at=now
        ):
            return False
        for proposal in _proposals(session, session_id):
            proposal.decision, proposal.decided_at = decisions[proposal.id], now
        approved = sum(decision == "approve" for decision in decisions.values())
        add_step(session, session_id, "decided", {
            "approved": approved, "rejected": len(decisions) - approved,
        })
        return True


def cancel(session_id: str) -> None:
    """End a session before its training is queued. Cancelling again changes nothing."""
    with write_session() as session:
        found = _find(session, session_id)
        if change(
            session, session_id, BEFORE_TRAINING, status="cancelled", finished_at=utc_now()
        ):
            add_step(session, session_id, "cancelled")
            return
        session.refresh(found)
        if found.status == "cancelled":
            return
        if found.status in ENDED:
            raise SessionConflictError("This session has already ended.")
        raise SessionConflictError(
            "This session cannot be cancelled, because its training is already queued or running."
        )


# Applying, training and explaining


def removed_rows(dataset_id: str | None) -> int:
    """Return how many duplicate rows were removed to make a dataset."""
    with read_session() as session:
        origin = session.get(DatasetParent, dataset_id) if dataset_id else None
        return origin.removed_rows if origin else 0


def save_training_dataset(
    session: Session, session_id: str, dataset_id: str, removed: int
) -> None:
    """Remember which dataset will be trained."""
    must_change(session, session_id, ("applying",), training_dataset_id=dataset_id)
    add_step(session, session_id, "applied", {"dataset_id": dataset_id, "removed_rows": removed})


def save_run(session: Session, session_id: str, run_id: str) -> None:
    """Remember the queued run. From here on the session cannot be cancelled."""
    must_change(
        session, session_id, ("applying", "waiting_for_queue"), status="training", run_id=run_id
    )
    add_step(session, session_id, "training_queued", {"run_id": run_id})


def wait_for_queue(session_id: str) -> None:
    """Remember that the queue was full. Only the first time is recorded as a step."""
    with write_session() as session:
        if change(session, session_id, ("applying",), status="waiting_for_queue"):
            add_step(session, session_id, "queue_was_full")
        else:
            must_change(session, session_id, ("waiting_for_queue",))


def start_step(session_id: str, expected: str, status: str | None, name: str, **values: Any) -> None:
    """Move a session on and record that as a step."""
    with write_session() as session:
        if status:
            values["status"] = status
        must_change(session, session_id, (expected,), **values)
        add_step(session, session_id, name)


def save_explanation(
    session_id: str, text: str, source: str, error: str | None, note: str | None
) -> None:
    """Store the explanation and end the session. ``note`` says why the LLM's is not used."""
    with write_session() as session:
        must_change(
            session, session_id, ("explaining",), explanation=text, explanation_source=source,
            status="failed" if error else "succeeded", error=error, finished_at=utc_now(),
        )
        details = {"source": source}
        if note:
            details["reason"] = note
        add_step(session, session_id, EXPLAINED, details)


# Views


def _time(moment: Any) -> str | None:
    return moment.isoformat() if moment else None


def _describe_briefly(found: AgentSession) -> dict[str, Any]:
    return {
        "session_id": found.id,
        **{
            name: getattr(found, name)
            for name in (
                "dataset_id", "dataset_name", "target_column", "requested_task_type", "status",
                "use_llm", "method", "method_reason", "llm_model", "training_dataset_id",
                "run_id", "error",
            )
        },
        **{name: _time(getattr(found, name)) for name in ("created_at", "decided_at", "finished_at")},
    }


def list_all() -> list[dict[str, Any]]:
    """Return a short description of every session, newest first."""
    with read_session() as session:
        query = select(AgentSession).order_by(AgentSession.created_at.desc(), AgentSession.id)
        return [_describe_briefly(found) for found in session.scalars(query)]


def _describe_proposal(proposal: AgentProposal) -> dict[str, Any]:
    return {
        "proposal_id": proposal.id,
        "action": proposal.action,
        "column": proposal.column_name,
        "rows_to_remove": proposal.evidence.get("duplicate_count"),
        "reason": proposal.reason,
        "reason_source": proposal.reason_source,
        "found_by": proposal.found_by,
        "evidence": proposal.evidence,
        "decision": proposal.decision,
        "decided_at": _time(proposal.decided_at),
    }


def _details(steps: list[AgentStep], name: str) -> dict[str, Any]:
    """Return the details of a step of the workflow. A tool call can have the same name."""
    found = (step.details for step in steps if step.kind == "step" and step.name == name)
    return next(found, None) or {}


def view(session_id: str) -> dict[str, Any]:
    """Return everything that is known about one session."""
    with read_session() as session:
        found = _find(session, session_id)
        steps = session.scalars(
            select(AgentStep).where(AgentStep.session_id == session_id).order_by(AgentStep.id)
        ).all()
        requests = session.scalars(
            select(AgentLLMRequest)
            .where(AgentLLMRequest.session_id == session_id)
            .order_by(AgentLLMRequest.id)
        )
        agreed = _agreed_llm(session, session_id)
        return {
            **_describe_briefly(found),
            "llm_server": agreed[0] if agreed else None,
            "explanation": found.explanation,
            "explanation_source": found.explanation_source,
            "explanation_note": _details(steps, EXPLAINED).get("reason"),
            "proposals": [_describe_proposal(item) for item in _proposals(session, session_id)],
            "refused_suggestions": _details(steps, PROPOSED).get("refused", []),
            "steps": [
                {
                    "kind": step.kind, "name": step.name, "details": step.details,
                    "result": step.result, "error": step.error,
                    "created_at": _time(step.created_at), "finished_at": _time(step.finished_at),
                }
                for step in steps
            ],
            "llm_requests": [
                {
                    "purpose": request.purpose, "model": request.model, "sent_to": request.sent_to,
                    "sent": request.body, "status": request.status, "received": request.response,
                    "error": request.error, "duration_ms": request.duration_ms,
                    "created_at": _time(request.created_at),
                }
                for request in requests
            ],
        }
