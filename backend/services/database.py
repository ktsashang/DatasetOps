"""The database: its tables, connections and migrations.

It holds descriptions only. The CSV and model files stay on disk.
"""

import math
import os
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock
from typing import Any

from alembic import command
from alembic.config import Config
from sqlalchemy import (
    JSON,
    BigInteger,
    DateTime,
    Double,
    Engine,
    ForeignKey,
    MetaData,
    String,
    Text,
    TypeDecorator,
    create_engine,
    event,
    text,
)
from sqlalchemy.engine import URL, make_url
from sqlalchemy.exc import ArgumentError, IntegrityError, OperationalError, SQLAlchemyError
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship

__all__ = [
    "AgentLLMRequest", "AgentProposal", "AgentSession", "AgentStep", "Dataset", "DatasetParent",
    "IntegrityError", "MigrationError", "OperationalError", "SavedModel", "SQLAlchemyError",
    "TrainingRun", "read_session", "run_migrations", "write_session",
]

BACKEND_DIR = Path(__file__).resolve().parent.parent
# How long a SQLite request waits while another one is writing.
BUSY_TIMEOUT_MS = 10_000
# Any fixed number works. It lets one server process migrate while others wait.
MIGRATION_LOCK = 4_598_001

_engine: Engine | None = None
_engine_lock = Lock()


class MigrationError(RuntimeError):
    """Raised when the database cannot be prepared, so the app must not start."""


def utc_now() -> datetime:
    """Return the current time with its time zone."""
    return datetime.now(UTC)


def without_nan(value: Any) -> Any:
    """Replace NaN and infinite numbers by None, also inside lists and dicts.

    They are not valid JSON, and PostgreSQL refuses them.
    """
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: without_nan(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [without_nan(item) for item in value]
    return value


class SafeJSON(TypeDecorator):
    """JSON without NaN. None is stored as a real NULL."""

    impl = JSON(none_as_null=True)
    cache_ok = True

    def process_bind_param(self, value: Any, dialect: Any) -> Any:
        return without_nan(value)


class UTCDateTime(TypeDecorator):
    """A time that is always read back in UTC. SQLite forgets the time zone."""

    impl = DateTime(timezone=True)
    cache_ok = True

    def process_bind_param(self, value: datetime | None, dialect: Any) -> datetime | None:
        return value.astimezone(UTC) if value else None

    def process_result_value(self, value: datetime | None, dialect: Any) -> datetime | None:
        if value is None:
            return None
        return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


class Base(DeclarativeBase):
    """Base of all tables. Named constraints can be changed by later migrations."""

    metadata = MetaData(naming_convention={
        "ix": "ix_%(column_0_label)s",
        "uq": "uq_%(table_name)s_%(column_0_name)s",
        "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
        "pk": "pk_%(table_name)s",
    })
    type_annotation_map = {
        datetime: UTCDateTime(),
        dict[str, Any]: SafeJSON(),
        list[Any]: SafeJSON(),
        str: Text(),
    }


class Dataset(Base):
    """An uploaded CSV. Deleting it removes the file, but keeps this row for its runs."""

    __tablename__ = "datasets"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    original_filename: Mapped[str]
    file_path: Mapped[str]  # a generated name inside the datasets folder
    file_size_bytes: Mapped[int] = mapped_column(BigInteger)
    row_count: Mapped[int]
    column_count: Mapped[int]
    created_at: Mapped[datetime]
    deleted_at: Mapped[datetime | None]

    origin: Mapped["DatasetParent | None"] = relationship(foreign_keys="DatasetParent.dataset_id")


class DatasetParent(Base):
    """Which dataset another one was made from. Uploaded datasets have no such row."""

    __tablename__ = "dataset_parents"

    dataset_id: Mapped[str] = mapped_column(ForeignKey("datasets.id"), primary_key=True)
    parent_id: Mapped[str] = mapped_column(ForeignKey("datasets.id"), index=True)
    removed_rows: Mapped[int]


class TrainingRun(Base):
    """One request to train, with everything needed to explain it later."""

    __tablename__ = "training_runs"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    # Empty when the file was uploaded only for this run.
    dataset_id: Mapped[str | None] = mapped_column(ForeignKey("datasets.id"), index=True)
    dataset_name: Mapped[str]
    kind: Mapped[str] = mapped_column(String(20))  # baseline, compare or save
    status: Mapped[str] = mapped_column(String(20))  # queued, running, succeeded or failed
    target_column: Mapped[str]
    requested_task_type: Mapped[str | None] = mapped_column(String(20))
    task_type: Mapped[str | None] = mapped_column(String(20))
    include_columns: Mapped[list[Any] | None]
    exclude_columns: Mapped[list[Any] | None]
    features_used: Mapped[list[Any] | None]
    date_formats: Mapped[dict[str, Any] | None]
    excluded_columns: Mapped[list[Any] | None]
    settings: Mapped[dict[str, Any] | None]
    leaderboard: Mapped[list[Any] | None]
    best_model: Mapped[str | None] = mapped_column(String(50))
    metrics: Mapped[dict[str, Any] | None]
    simple_guess_metrics: Mapped[dict[str, Any] | None]
    warnings: Mapped[list[Any] | None]
    error: Mapped[str | None]
    current_step: Mapped[str | None]  # only background runs have steps
    created_at: Mapped[datetime]
    started_at: Mapped[datetime | None]
    finished_at: Mapped[datetime | None]

    dataset: Mapped[Dataset | None] = relationship()
    model: Mapped["SavedModel | None"] = relationship(back_populates="run")


class SavedModel(Base):
    """A model file. What it predicts is stored with its run, not twice."""

    __tablename__ = "models"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    run_id: Mapped[str] = mapped_column(ForeignKey("training_runs.id"), unique=True)
    model_type: Mapped[str] = mapped_column(String(50))
    score_name: Mapped[str] = mapped_column(String(50))
    score: Mapped[float | None] = mapped_column(Double)
    file_path: Mapped[str]  # a generated name inside the models folder
    file_size_bytes: Mapped[int] = mapped_column(BigInteger)
    created_at: Mapped[datetime]
    deleted_at: Mapped[datetime | None]

    run: Mapped[TrainingRun] = relationship(back_populates="model")


class AgentSession(Base):
    """One conversation with the agent about a dataset and a target.

    This row and the ones below are the record of what happened. The checkpoints only
    remember where a paused session continues.
    """

    __tablename__ = "agent_sessions"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    dataset_id: Mapped[str] = mapped_column(ForeignKey("datasets.id"), index=True)
    dataset_name: Mapped[str]
    target_column: Mapped[str]
    requested_task_type: Mapped[str | None] = mapped_column(String(20))
    status: Mapped[str] = mapped_column(String(30), index=True)  # see agent_store.py
    use_llm: Mapped[bool]  # whether the user allowed data to leave this computer
    method: Mapped[str] = mapped_column(String(10))  # llm or rules
    method_reason: Mapped[str | None]  # why rules are used
    llm_model: Mapped[str | None]
    training_dataset_id: Mapped[str | None] = mapped_column(ForeignKey("datasets.id"))
    run_id: Mapped[str | None] = mapped_column(ForeignKey("training_runs.id"))
    explanation: Mapped[str | None]
    explanation_source: Mapped[str | None] = mapped_column(String(10))
    error: Mapped[str | None]
    created_at: Mapped[datetime]
    started_at: Mapped[datetime | None]  # from here on there must be a checkpoint
    decided_at: Mapped[datetime | None]
    finished_at: Mapped[datetime | None]


class AgentStep(Base):
    """Something that happened in a session: a step of the workflow or a tool call."""

    __tablename__ = "agent_steps"

    id: Mapped[int] = mapped_column(primary_key=True)
    session_id: Mapped[str] = mapped_column(ForeignKey("agent_sessions.id"), index=True)
    kind: Mapped[str] = mapped_column(String(20))  # step or tool_call
    name: Mapped[str]
    details: Mapped[dict[str, Any] | None]
    result: Mapped[dict[str, Any] | None]
    error: Mapped[str | None]
    created_at: Mapped[datetime]
    finished_at: Mapped[datetime | None]  # empty while a tool call waits


class AgentProposal(Base):
    """An action that the agent suggests, and what the user decided."""

    __tablename__ = "agent_proposals"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    session_id: Mapped[str] = mapped_column(ForeignKey("agent_sessions.id"), index=True)
    position: Mapped[int]
    action: Mapped[str] = mapped_column(String(30))
    column_name: Mapped[str | None]
    reason: Mapped[str]
    reason_source: Mapped[str] = mapped_column(String(10))  # llm or rules
    # llm, rules or both. Empty in sessions from before this was recorded.
    found_by: Mapped[str | None] = mapped_column(String(10))
    evidence: Mapped[dict[str, Any]]
    decision: Mapped[str | None] = mapped_column(String(10))  # approve or reject
    decided_at: Mapped[datetime | None]


class AgentLLMRequest(Base):
    """One request to an LLM, stored before it is sent."""

    __tablename__ = "agent_llm_requests"

    id: Mapped[int] = mapped_column(primary_key=True)
    session_id: Mapped[str] = mapped_column(ForeignKey("agent_sessions.id"), index=True)
    purpose: Mapped[str] = mapped_column(String(20))  # investigate or explain
    model: Mapped[str]
    sent_to: Mapped[str]
    body: Mapped[str]  # exactly the text that was sent
    status: Mapped[str] = mapped_column(String(20))  # sent, answered, failed or interrupted
    response: Mapped[str | None]
    error: Mapped[str | None]
    duration_ms: Mapped[int | None]
    created_at: Mapped[datetime]


def database_url() -> URL:
    """Read DATABASE_URL, or use a SQLite file in the backend folder.

    The errors never repeat the address, because it can contain a password.
    """
    address = os.environ.get("DATABASE_URL") or f"sqlite:///{BACKEND_DIR / 'datasetops.db'}"
    try:
        url = make_url(address)
    except ArgumentError:
        raise ValueError("DATABASE_URL is not a valid database address.") from None
    backend = url.drivername.split("+")[0]
    if backend in ("postgres", "postgresql"):
        return url.set(drivername="postgresql+psycopg")
    if backend == "sqlite":
        return url
    raise ValueError("DATABASE_URL must be a SQLite or PostgreSQL address.")


def _prepare_sqlite(engine: Engine) -> None:
    """Set up every SQLite connection, and start its transactions ourselves.

    Python would start one only before the first change. Creating tables would then
    not be undone after a failed migration. A writing transaction takes the lock at
    once: one that first reads and then writes can fail without waiting.
    """
    @event.listens_for(engine, "connect")
    def connect(connection, _):
        connection.isolation_level = None
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute(f"PRAGMA busy_timeout = {BUSY_TIMEOUT_MS}")

    @event.listens_for(engine, "begin")
    def begin(connection):
        writes = connection.get_execution_options().get("writes")
        connection.exec_driver_sql("BEGIN IMMEDIATE" if writes else "BEGIN")


def get_engine() -> Engine:
    """Return the shared engine for the current address. It is created on first use."""
    global _engine
    url = database_url()
    with _engine_lock:
        if _engine is None or _engine.url != url:
            if _engine is not None:
                _engine.dispose()
            # Hidden parameters keep stored values out of error messages and logs.
            _engine = create_engine(url, hide_parameters=True, pool_pre_ping=True)
            if url.get_backend_name() == "sqlite":
                _prepare_sqlite(_engine)
        return _engine


def close_engine() -> None:
    """Close all connections. The next use opens new ones."""
    global _engine
    with _engine_lock:
        if _engine is not None:
            _engine.dispose()
        _engine = None


@contextmanager
def read_session() -> Iterator[Session]:
    """Open a session for reading. Nothing is saved."""
    with Session(get_engine()) as session:
        yield session


@contextmanager
def write_session() -> Iterator[Session]:
    """Open a session that saves everything at the end, or nothing after an error."""
    with Session(get_engine().execution_options(writes=True)) as session, session.begin():
        yield session


def migration_config() -> Config:
    """Return the Alembic settings, which do not depend on the current folder."""
    return Config(BACKEND_DIR / "alembic.ini")


def run_migrations() -> None:
    """Bring the database up to date, or leave it exactly as it was.

    All steps share one transaction. SQLite creates its file when it is first
    opened, so a new file is removed again after an error.
    """
    new_file = None
    try:
        url = database_url()
        if url.get_backend_name() == "sqlite" and url.database:
            path = Path(url.database)
            new_file = None if path.exists() else path
        with get_engine().execution_options(writes=True).begin() as connection:
            if connection.dialect.name == "postgresql":
                connection.execute(text(f"SELECT pg_advisory_xact_lock({MIGRATION_LOCK})"))
            config = migration_config()
            config.attributes["connection"] = connection
            command.upgrade(config, "head")
    except Exception as error:
        close_engine()
        if new_file:
            new_file.unlink(missing_ok=True)
        # The database's own message, without the SQL that SQLAlchemy adds to it.
        cause = getattr(error, "orig", None) or error
        raise MigrationError(
            "DatasetOps did not start, because its database could not be prepared. "
            "The database, datasets and models were not changed. "
            f"Cause: {cause}"
        ) from error
