"""Errors whose text may be stored, and a way to log all others without user data."""

import traceback
from pathlib import Path


class UserInputError(ValueError):
    """A problem that the app explains in its own words.

    The message may name columns, but never contains cell values, so it can be
    stored with a training run. Errors from Pandas or scikit-learn can quote cells.
    """


def describe_error(error: BaseException) -> str:
    """Return the type and place of an error for the log, without its message."""
    frames = traceback.extract_tb(error.__traceback__)
    places = " < ".join(f"{Path(frame.filename).name}:{frame.lineno}" for frame in reversed(frames))
    return f"{type(error).__name__} at {places or 'unknown place'}"
