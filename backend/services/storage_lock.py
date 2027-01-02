"""Let only one copy of the app use the storage folder.

A second copy would otherwise mark the first one's runs as failed when it starts.
"""

import logging
import os
from pathlib import Path

try:
    import fcntl
except ImportError:  # Windows does not have it
    fcntl = None

logger = logging.getLogger(__name__)


class AlreadyRunningError(RuntimeError):
    """Raised when another copy of the app uses the same storage folder."""


class StorageLock:
    """A lock on the folder itself, so there is no lock file that could be left behind.

    The operating system releases it when the process ends, however it ends.
    """

    def __init__(self, folder: Path) -> None:
        self._descriptor = os.open(folder, os.O_RDONLY)
        try:
            fcntl.flock(self._descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(self._descriptor)
            raise AlreadyRunningError(
                "DatasetOps is already running. Stop the other copy first. Nothing was changed."
            ) from None
        except BaseException:
            os.close(self._descriptor)
            raise

    def release(self) -> None:
        """Let another copy start."""
        os.close(self._descriptor)


class NoLock:
    """Used where folders cannot be locked, so a second copy is not noticed."""

    def release(self) -> None:
        """Do nothing, because nothing was locked."""


def hold_storage(folder: Path) -> StorageLock | NoLock:
    """Lock a folder, or raise AlreadyRunningError at once."""
    if fcntl is None:
        logger.warning(
            "This system cannot detect a second copy of the app. Do not start DatasetOps "
            "twice: the second copy would mark the training runs of the first one as failed."
        )
        return NoLock()
    return StorageLock(folder)
