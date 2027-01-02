"""The endpoints of the agent. They only pass requests on to services/agent_sessions.py."""

from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field, StrictBool, StringConstraints

from services import agent_sessions, agent_store
from services.agent_llm import describe_llm

router = APIRouter(prefix="/agent", tags=["Agent"])


class NewSession(BaseModel):
    """A dataset and the target that the user has chosen."""

    dataset_id: str
    target_column: Annotated[str, StringConstraints(min_length=1)]
    task_type: Literal["classification", "regression"] | None = None
    # Data only leaves this computer if this is true.
    use_llm: StrictBool = False
    # What the user saw when agreeing. The session is refused if it is no longer true.
    llm_server: str | None = None
    llm_model: str | None = None


class Decision(BaseModel):
    """The answer to one proposal."""

    proposal_id: str
    decision: Literal["approve", "reject"]


class Decisions(BaseModel):
    """The answers to all proposals of a session."""

    decisions: Annotated[list[Decision], Field(max_length=1000)]


@router.get("/llm")
async def get_llm():
    """Show which LLM would be used, so that a user can agree to it. Never shows the key."""
    return describe_llm()


@router.post("/sessions", status_code=202)
async def start_session(request: Request, new: NewSession):
    """Let the agent investigate in the background. It changes and trains nothing yet."""
    try:
        session_id = await run_in_threadpool(
            agent_sessions.start_session,
            new.dataset_id, new.target_column, new.task_type, new.use_llm,
            (new.llm_server, new.llm_model),
        )
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    request.app.state.agent_worker.wake()
    return {"message": "The agent started.", "session_id": session_id, "status": "investigating"}


@router.get("/sessions")
async def get_sessions():
    return {"sessions": await run_in_threadpool(agent_store.list_all)}


@router.get("/sessions/{session_id}")
async def get_session(session_id: str):
    """Show every step, tool call, proposal and decision, and exactly what an LLM was sent."""
    return {"session": await run_in_threadpool(agent_store.view, session_id)}


@router.post("/sessions/{session_id}/decisions")
async def send_decisions(request: Request, session_id: str, body: Decisions):
    """Approve or reject every proposal. Then the agent applies them and trains."""
    decisions = [(item.proposal_id, item.decision) for item in body.decisions]
    try:
        await run_in_threadpool(agent_sessions.decide, session_id, decisions)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    finally:
        request.app.state.agent_worker.wake()
    return {"message": "Your decisions were saved.", "session_id": session_id}


@router.post("/sessions/{session_id}/cancel")
async def cancel_session(request: Request, session_id: str):
    """End a session without training. This is possible until its training is queued."""
    await run_in_threadpool(agent_store.cancel, session_id)
    request.app.state.agent_worker.wake()
    return {"message": "The session was cancelled.", "session_id": session_id}
