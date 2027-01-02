"""Move agent sessions on, in one background thread.

The database says what there is to do, so nothing is lost when the server stops. While a
person decides or a model trains, a session only exists as rows and a checkpoint.
"""

import logging
from collections.abc import Callable
from threading import Event, Thread
from typing import Any

from langgraph.types import Command, StateSnapshot
from langsmith import tracing_context

from services import agent_store as store
from services.agent_graph import (
    UNEXPECTED_ERROR,
    AgentGraph,
    AgentStopped,
    SessionProblem,
    StorageProblem,
)
from services.agent_store import ENDED, WORKING, SessionEndedError
from services.checkpoints import Checkpoints, CheckpointsUnavailableError
from services.database import AgentSession, SQLAlchemyError
from services.errors import describe_error
from services.run_store import UNFINISHED, has_free_place, view_run

logger = logging.getLogger(__name__)

# How long the worker waits before it uses a failing storage again.
RETRY_SECONDS = 3
STATE_LOST = (
    "The saved state of this session is missing or damaged, so it cannot continue. "
    "Please start a new session."
)
STORAGE_ERRORS = (SQLAlchemyError, CheckpointsUnavailableError, StorageProblem)


class AgentWorker:
    """One thread that runs the agent. Create a new one for every start of the app."""

    def __init__(self, on_queued: Callable[[], None] = lambda: None) -> None:
        self._thread = Thread(target=self._work, name="agent worker", daemon=True)
        self._wake = Event()
        self._stopping = Event()
        self._checkpoints = Checkpoints()
        self._graph = AgentGraph(self._stopping.is_set, on_queued)
        # Sessions that may still have a checkpoint to delete.
        self._paused: set[str] = set()

    @property
    def is_running(self) -> bool:
        """Return whether the thread is alive."""
        return self._thread.is_alive()

    def start(self) -> None:
        """Continue all unfinished sessions."""
        self._thread.start()

    def wake(self) -> None:
        """Say that a session, a run or the queue has changed."""
        self._wake.set()

    def request_stop(self) -> None:
        """Tell the thread to stop. A request to an LLM is abandoned at once."""
        self._stopping.set()
        self._wake.set()

    def join(self, seconds: float) -> bool:
        """Wait for the thread. Return whether it has ended."""
        self._thread.join(seconds)
        return not self._thread.is_alive()

    def _work(self) -> None:
        """Advance sessions until the server stops. No other error may end this loop."""
        was_checked = has_problem = False
        try:
            while not self._stopping.is_set():
                self._wake.clear()
                try:
                    if not was_checked:
                        self._check_waiting_sessions()
                        was_checked = True
                    progressed = self._advance_all()
                    self._forget_ended_sessions()
                    has_problem = False
                except AgentStopped:
                    return
                except Exception as error:
                    if not has_problem:  # log a long outage only once
                        cause = error if isinstance(error, StorageProblem) else describe_error(error)
                        logger.error("The agent will try again: %s", cause)
                    has_problem = True
                    self._stopping.wait(RETRY_SECONDS)
                    continue
                if not progressed:
                    self._wake.wait()
        finally:
            self._checkpoints.close()

    def _check_waiting_sessions(self) -> None:
        """Fail sessions that could not continue, before a user decides for nothing."""
        for session in store.list_unfinished(("waiting_for_approval",)):
            self._paused.add(session.id)
            if self._read_state(session) is None:
                store.fail(session.id, STATE_LOST)

    def _is_ready(self, session: AgentSession) -> bool:
        """Return whether there is something to do for a session."""
        if session.status == "waiting_for_queue":
            return has_free_place()
        if session.status == "training":
            return view_run(session.run_id)["status"] not in UNFINISHED
        return True

    def _advance_all(self) -> bool:
        """Move every session as far as possible. Return whether anything was done.

        A session whose storage fails does not keep the others waiting.
        """
        progressed, problem = False, None
        for session in store.list_unfinished(WORKING):
            try:
                if self._is_ready(session):
                    self._advance(session)
                    progressed = True
            except STORAGE_ERRORS as error:
                problem = error
        if problem:
            raise problem
        return progressed

    @staticmethod
    def _config(session_id: str) -> dict[str, Any]:
        return {"configurable": {"thread_id": session_id}, "recursion_limit": 100}

    def _read_state(self, session: AgentSession) -> StateSnapshot | None:
        """Return where the graph stopped, or None if that is missing or damaged."""
        try:
            snapshot = self._checkpoints.use(
                lambda saver: self._graph.compile(saver).get_state(self._config(session.id))
            )
        except CheckpointsUnavailableError:
            raise
        except Exception as error:
            logger.error("A checkpoint cannot be used: %s", describe_error(error))
            return None
        is_usable = snapshot.values.get("session_id") == session.id and snapshot.next
        return snapshot if is_usable else None

    def _advance(self, session: AgentSession) -> None:
        """Run the graph until it pauses or ends."""
        snapshot = self._read_state(session)
        if snapshot is not None:
            # Without an interrupt, the server stopped before this step was complete.
            value = Command(resume=True) if snapshot.interrupts else None
        elif session.started_at is None:
            value = {"session_id": session.id}
        else:
            store.fail(session.id, STATE_LOST)
            self._paused.add(session.id)
            return

        self._paused.add(session.id)
        try:
            # Otherwise LangGraph would send the state to LangSmith if that is set up.
            with tracing_context(enabled=False):
                self._checkpoints.use(lambda saver: self._graph.compile(saver).invoke(
                    value, self._config(session.id), durability="sync"
                ))
        except (AgentStopped, *STORAGE_ERRORS):
            raise
        except SessionProblem as problem:
            store.fail(session.id, str(problem))
        except SessionEndedError:
            # Normal after cancelling. Otherwise the session would come back forever.
            if store.load(session.id).status not in ENDED:
                store.fail(session.id, UNEXPECTED_ERROR)
        except Exception as error:
            logger.error("An agent session failed: %s", describe_error(error))
            store.fail(session.id, UNEXPECTED_ERROR)

    def _forget_ended_sessions(self) -> None:
        """Delete the checkpoints of ended sessions. The record is in the database."""
        for session_id in list(self._paused):
            if store.load(session_id).status in ENDED:
                self._checkpoints.use(lambda saver: saver.delete_thread(session_id))
                self._paused.discard(session_id)
