"""Where LangGraph remembers at which step a paused session continues.

The checkpoints hold only IDs and the next step. They are kept apart from the app's own
tables: in a second file next to a SQLite database, or in a PostgreSQL schema.
"""

import logging
import os
import sqlite3
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver

from services.database import BUSY_TIMEOUT_MS, database_url

logger = logging.getLogger(__name__)

POSTGRES_SCHEMA = "agent_checkpoints"
CONNECT_SECONDS = 5


class CheckpointsUnavailableError(RuntimeError):
    """Raised when the checkpoints cannot be used right now, but perhaps later."""


def make_serializer() -> JsonPlusSerializer:
    """Return a serializer that only loads plain data, never pickled or other objects."""
    return JsonPlusSerializer(
        pickle_fallback=False, allowed_json_modules=None, allowed_msgpack_modules=None
    )


def checkpoint_path() -> Path:
    """Return the checkpoint file that belongs to the SQLite database."""
    path = Path(database_url().database)
    return path.with_name(f"{path.stem}.checkpoints.db")


def _set_aside(path: Path) -> None:
    """Rename a damaged file and its helpers, so a new one can take its place."""
    ending = f".damaged-{int(time.time())}"
    for name in (path.name, f"{path.name}-wal", f"{path.name}-shm"):
        part = path.with_name(name)
        if part.exists():
            os.replace(part, path.with_name(f"{name}{ending}"))
    logger.error("The checkpoint file was damaged. It was renamed, and a new one was created.")


def _connect_sqlite(path: Path) -> sqlite3.Connection:
    """Open the file, or raise sqlite3.DatabaseError if it is damaged."""
    connection = sqlite3.connect(path, check_same_thread=False, timeout=BUSY_TIMEOUT_MS / 1000)
    try:
        (answer,) = connection.execute("PRAGMA quick_check(1)").fetchone()
        if answer != "ok":
            raise sqlite3.DatabaseError("damaged")
    except BaseException:
        connection.close()
        raise
    return connection


def _open_sqlite() -> tuple[BaseCheckpointSaver, Callable[[], None]]:
    path = checkpoint_path()
    try:
        connection = _connect_sqlite(path)
    except sqlite3.OperationalError:
        raise  # locked or not readable, which does not mean damaged
    except sqlite3.DatabaseError:
        _set_aside(path)
        connection = _connect_sqlite(path)
    saver = SqliteSaver(connection, serde=make_serializer())
    saver.setup()
    return saver, connection.close


def _open_postgres() -> tuple[BaseCheckpointSaver, Callable[[], None]]:
    """Use a schema of its own. Alembic only looks at the default one."""
    import psycopg
    from langgraph.checkpoint.postgres import PostgresSaver
    from psycopg.rows import dict_row
    from psycopg_pool import ConnectionPool

    address = database_url().set(drivername="postgresql").render_as_string(hide_password=False)
    with psycopg.connect(address, autocommit=True, connect_timeout=CONNECT_SECONDS) as connection:
        connection.execute(f"CREATE SCHEMA IF NOT EXISTS {POSTGRES_SCHEMA}")
    pool = ConnectionPool(
        address, min_size=1, max_size=2, timeout=CONNECT_SECONDS, open=True,
        kwargs={
            "autocommit": True, "prepare_threshold": 0, "row_factory": dict_row,
            "options": f"-c search_path={POSTGRES_SCHEMA}", "connect_timeout": CONNECT_SECONDS,
        },
    )
    try:
        saver = PostgresSaver(pool, serde=make_serializer())
        saver.setup()
    except BaseException:
        pool.close()
        raise
    return saver, pool.close


def _is_outage(error: Exception) -> bool:
    """Return whether trying again later can help."""
    if isinstance(error, sqlite3.OperationalError | OSError):
        return True
    # Only look at PostgreSQL errors by name, because SQLite users never load its driver.
    return any(
        (kind.__module__.split(".")[0], kind.__name__)
        in {("psycopg", "OperationalError"), ("psycopg_pool", "PoolTimeout")}
        for kind in type(error).__mro__
    )


class Checkpoints:
    """Opens the storage when it is first needed, and again after a problem."""

    def __init__(self) -> None:
        self._saver: BaseCheckpointSaver | None = None
        self._close: Callable[[], None] = lambda: None

    def use(self, action: Callable[[BaseCheckpointSaver], Any]) -> Any:
        """Call a function with the saver. Any error closes the storage.

        Raises CheckpointsUnavailableError if it may work later. Every other error of
        the storage means that what it holds cannot be used.
        """
        try:
            if self._saver is None:
                open_storage = (
                    _open_sqlite if database_url().get_backend_name() == "sqlite"
                    else _open_postgres
                )
                self._saver, self._close = open_storage()
            return action(self._saver)
        except Exception as error:
            if _is_outage(error):
                self.close()
                raise CheckpointsUnavailableError("The checkpoints cannot be used.") from None
            if isinstance(error, sqlite3.Error):
                self.close()
            raise

    def close(self) -> None:
        """Close the storage. The next use opens it again."""
        close, self._saver, self._close = self._close, None, lambda: None
        try:
            close()
        except Exception:
            logger.error("The checkpoints could not be closed properly.")
