"""The workflow of an agent session as a LangGraph graph.

The graph only remembers the session's ID and the next step. Everything else is read from
the database, where each node stores its work in the same transaction as the new status.
A node that runs again after a crash therefore finds its work and does not repeat it.
"""

import logging
import uuid
from collections.abc import Callable
from pathlib import PurePath
from typing import Any, TypedDict

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.errors import GraphBubbleUp
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import interrupt
from pydantic import ValidationError
from sqlalchemy.orm import Session

from services import agent_llm
from services import agent_store as store
from services.agent_actions import (
    EXCLUDE,
    INCLUDE,
    PLAN,
    REMOVE,
    TOOLS_FOR_RULES,
    approved_columns,
    build_proposals,
    missing_tools,
)
from services.agent_explainer import add_duplicate_note, check_explanation, explain_by_rules
from services.agent_llm import AgentStopped, RulesNeeded
from services.agent_store import ENDED, SessionEndedError
from services.agent_tools import MAX_COLUMNS_SENT, TOOLS, ToolInputError, run_tool
from services.database import (
    AgentSession,
    AgentStep,
    SQLAlchemyError,
    utc_now,
    write_session,
)
from services.dataset_store import (
    DatasetNotFoundError,
    read_dataset_file,
    record_parent,
    save_dataset,
)
from services.duplicate_remover import remove_duplicate_lines
from services.errors import UserInputError, describe_error
from services.run_store import QueueFullError, queue_run, view_run

logger = logging.getLogger(__name__)

DATASET_GONE = "The dataset was deleted, or its file is missing, so this session ended."
UNEXPECTED_ERROR = "The session ended because of an unexpected error."


class SessionProblem(Exception):
    """Ends a session. The message is written by this app, so it can be stored."""


class StorageProblem(Exception):
    """Raised when the database or disk failed, so the step must be tried again."""


class State(TypedDict, total=False):
    """What a checkpoint holds."""

    session_id: str
    next: str


def _without_details(error: Exception) -> Exception:
    """Return an error that LangGraph may store. The original could quote cell values."""
    if isinstance(error, DatasetNotFoundError):
        return SessionProblem(DATASET_GONE)
    if isinstance(error, SQLAlchemyError | OSError):
        return StorageProblem(describe_error(error))  # only its type and place
    logger.error("An agent session failed: %s", describe_error(error))
    return SessionProblem(UNEXPECTED_ERROR)


def _name_without_duplicates(filename: str) -> str:
    return f"{PurePath(filename).stem} (without duplicates).csv"


class AgentGraph:
    """The nodes of the graph, and how they are connected."""

    def __init__(self, is_stopping: Callable[[], bool], on_queued: Callable[[], None]) -> None:
        self._is_stopping = is_stopping
        self._on_queued = on_queued
        graph = StateGraph(State)
        for node in (
            self.choose_tool, self.run_tool, self.propose, self.approve, self.apply,
            self.queue_training, self.wait_for_place, self.wait_for_training, self.explain,
        ):
            graph.add_node(node.__name__, self._guard(node))
        for name, targets in {
            "choose_tool": ["run_tool", "propose"],
            "queue_training": ["wait_for_place", "wait_for_training"],
        }.items():
            graph.add_conditional_edges(name, lambda state: state["next"], targets)
        graph.add_edge(START, "choose_tool")
        graph.add_edge("run_tool", "choose_tool")
        graph.add_edge("propose", "approve")
        graph.add_edge("approve", "apply")
        graph.add_edge("apply", "queue_training")
        graph.add_edge("wait_for_place", "queue_training")
        graph.add_edge("wait_for_training", "explain")
        graph.add_edge("explain", END)
        self._graph = graph

    def compile(self, saver: BaseCheckpointSaver) -> CompiledStateGraph:
        """Return the graph with the place where its checkpoints are stored."""
        return self._graph.compile(checkpointer=saver)

    def _guard(self, node: Callable[[State], State]) -> Callable[[State], State]:
        """Replace errors before LangGraph stores their text in a checkpoint."""
        def guarded(state: State) -> State:
            if self._is_stopping():
                raise AgentStopped
            try:
                return node(state)
            except (
                GraphBubbleUp, AgentStopped, SessionEndedError, SessionProblem, StorageProblem
            ):
                raise
            except Exception as error:
                raise _without_details(error) from None
        return guarded

    def _load(self, state: State) -> AgentSession:
        """Return the session, or leave the graph if it was cancelled."""
        session = store.load(state["session_id"])
        if session.status in ENDED:
            raise SessionEndedError("The session has ended.")
        return session

    # Investigate and propose

    def choose_tool(self, state: State) -> State:
        """Store the next tool calls, or go on to the proposals.

        Whoever investigates, the server runs every tool that the rules need and that is
        still missing. So an LLM that fails or stops early cannot hide a problem.
        """
        session = self._load(state)
        if session.status != "investigating":
            return {"next": "propose"}
        if session.started_at is None:
            store.start_step(
                session.id, "investigating", None, "investigation_started", started_at=utc_now()
            )
        calls = store.tool_calls(session.id)
        if any(call.finished_at is None for call in calls):
            return {"next": "run_tool"}
        needed = tuple(TOOLS)  # without an LLM, the rules look at everything
        if session.method == "llm":
            if missing_tools(calls, (PLAN,)):
                return self._run_by_rules(session, [PLAN])
            needed = TOOLS_FOR_RULES
            if store.llm_proposals(session.id) is None:
                try:
                    wanted, actions = agent_llm.choose_next(session, calls, self._is_stopping)
                except RulesNeeded as problem:
                    store.use_rules(session.id, str(problem))
                    needed = tuple(TOOLS)
                else:
                    if actions is None:
                        store.add_tool_calls(session.id, wanted, "llm")
                        return {"next": "run_tool"}
                    store.add_llm_proposals(session.id, actions)
        missing = missing_tools(calls, needed)
        return self._run_by_rules(session, missing) if missing else {"next": "propose"}

    @staticmethod
    def _run_by_rules(session: AgentSession, names: list[str]) -> State:
        """Store tool calls that the server makes by itself."""
        store.add_tool_calls(
            session.id, [{"name": name, "arguments": {}} for name in names], "rules"
        )
        return {"next": "run_tool"}

    def run_tool(self, state: State) -> State:
        """Run the tool calls that are stored but not finished."""
        session = self._load(state)
        for call in store.tool_calls(session.id):
            if call.finished_at is None:
                if self._is_stopping():
                    raise AgentStopped
                result, error = self._call_tool(session, call)
                store.finish_tool_call(call.id, result, error)
        return {}

    def _call_tool(
        self, session: AgentSession, call: AgentStep
    ) -> tuple[dict[str, Any] | None, str | None]:
        """Return a result, or an error message that is safe to send to the LLM."""
        if call.name not in TOOLS:
            return None, "There is no such tool."
        by_llm = call.details["chosen_by"] == "llm"
        try:
            return run_tool(
                call.name, call.details["arguments"], session.dataset_id, session.target_column,
                session.requested_task_type, max_columns=MAX_COLUMNS_SENT if by_llm else None,
            ), None
        except ValidationError:
            return None, "The arguments of this tool call are not valid."
        except ToolInputError as error:
            return None, str(error)
        except UserInputError:
            # The original message can name columns, which an uploaded file controls.
            return None, "The data cannot be trained like this."

    def propose(self, state: State) -> State:
        """Store the proposals that follow the rules, and wait for a person."""
        session = self._load(state)
        if session.status != "investigating":
            return {}
        actions = store.llm_proposals(session.id) if session.method == "llm" else None
        proposals, refused = build_proposals(session, store.tool_calls(session.id), actions)
        store.save_proposals(session.id, proposals, refused)
        return {}

    def approve(self, state: State) -> State:
        """Pause until the user's decisions are in the database."""
        interrupt("waiting for approval")
        return {}

    # Apply and train

    def apply(self, state: State) -> State:
        """Make the dataset to train. The original is never changed."""
        session = self._load(state)
        if session.training_dataset_id:
            return {}
        contents, filename = read_dataset_file(session.dataset_id)
        decided = store.proposals(session.id)
        if not any(item.action == REMOVE and item.decision == "approve" for item in decided):
            with write_session() as database_session:
                store.save_training_dataset(database_session, session.id, session.dataset_id, 0)
            return {}
        try:
            contents, removed = remove_duplicate_lines(contents)
        except UserInputError as error:
            raise SessionProblem(str(error)) from None

        def store_link(database_session: Session, dataset_id: str) -> None:
            record_parent(database_session, dataset_id, session.dataset_id, removed)
            store.save_training_dataset(database_session, session.id, dataset_id, removed)

        # Always the same ID, so a file that a killed server left behind is replaced.
        dataset_id = uuid.uuid5(uuid.UUID(session.id), "without duplicates").hex
        save_dataset(contents, _name_without_duplicates(filename), dataset_id, store_link)
        return {}

    def queue_training(self, state: State) -> State:
        """Add a run to the queue, or wait until there is a place in it."""
        session = self._load(state)
        if session.run_id:
            return {"next": "wait_for_training"}
        decided = store.proposals(session.id)
        was_copied = session.training_dataset_id != session.dataset_id
        name = session.dataset_name
        try:
            queue_run(
                session.target_column,
                session.requested_task_type,
                approved_columns(decided, INCLUDE),
                approved_columns(decided, EXCLUDE),
                dataset_id=session.training_dataset_id,
                dataset_name=_name_without_duplicates(name) if was_copied else name,
                store_with_it=lambda database_session, run_id: store.save_run(
                    database_session, session.id, run_id
                ),
            )
        except QueueFullError:
            store.wait_for_queue(session.id)
            return {"next": "wait_for_place"}
        self._on_queued()
        return {"next": "wait_for_training"}

    def wait_for_place(self, state: State) -> State:
        """Pause until another run has started."""
        interrupt("waiting for a place in the queue")
        return {}

    def wait_for_training(self, state: State) -> State:
        """Pause until the run has ended. No thread waits meanwhile."""
        interrupt("waiting for the training")
        return {}

    # Explain

    def explain(self, state: State) -> State:
        """Explain the stored result, and end the session."""
        session = self._load(state)
        if session.status == "training":
            store.start_step(session.id, "training", "explaining", "training_ended")
        run = view_run(session.run_id)
        was_copied = session.training_dataset_id != session.dataset_id
        removed = store.removed_rows(session.training_dataset_id) if was_copied else 0
        text = note = None
        if run["status"] == "succeeded" and session.method == "llm":
            try:
                draft = agent_llm.write_explanation(session, run, removed, self._is_stopping)
                text, problem = check_explanation(draft, run, removed)
                if problem:
                    note = (
                        f"The app refused the text of the LLM, because {problem}, so rules wrote "
                        "the explanation."
                    )
            except RulesNeeded as problem:
                note = str(problem)
                store.use_rules(session.id, note)
        store.save_explanation(
            session.id,
            add_duplicate_note(text or explain_by_rules(run, removed), run),
            "llm" if text else "rules",
            run["error"] if run["status"] == "failed" else None,
            note=note,
        )
        return {}
